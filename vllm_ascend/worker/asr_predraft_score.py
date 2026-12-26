# SPDX-License-Identifier: Apache-2.0
"""Bridge variable-size ASR packets to the causal Predraft CPU scorer."""

import asyncio
import itertools
import json
import logging
import os
import struct
import sys
import time
from contextlib import suppress
from pathlib import Path

import numpy as np

from vllm_ascend import envs

logger = logging.getLogger(__name__)

# async_worker.py wire format. The high bit selects loop_head.Forecast.
_HEADER = struct.Struct("<QQI?IIII")
_LOOP_STREAM = 1 << 40
_TICK = 1600
_MAX_SAMPLES = 80 * _TICK  # The learned timing tables cover 80 ticks.
_BACKLOG = 2048
_pools = {}


class _Stream:
    def __init__(self, pool, key, callback):
        self.pool = pool
        self.key = key
        self.callback = callback
        self.samples = 0
        self.partial = b""

    def feed(self, x: np.ndarray, pending: bool, load: int, recent: tuple[int, int, int]):
        if self.callback is None or self.samples >= _MAX_SAMPLES or self.pool.closed:
            return
        # Invert the service's PCM16 -> float32 conversion. Never pad a final
        # incomplete frame or pass endpoint/packet-length hints to the model.
        pcm = np.rint(x[: _MAX_SAMPLES - self.samples] * 32768.0)
        data = self.partial + pcm.clip(-32768, 32767).astype("<i2").tobytes()
        offset = 0
        while len(data) - offset >= 2 * _TICK:
            if self.pool.pending >= _BACKLOG:
                # Skipping a tick would invalidate the GRU history. Drop only
                # this segment's predictions and leave formal ASR untouched.
                self.close()
                return
            self.samples += _TICK
            header = _HEADER.pack(self.key, time.monotonic_ns(), self.samples, pending, load, *recent)
            self.pool.send(self.key, header + data[offset : offset + 2 * _TICK])
            offset += 2 * _TICK
        self.partial = data[offset:]

    def close(self):
        self.callback = None
        self.partial = b""
        tracked = self.pool.streams.pop(self.key, None)
        if tracked is not None and self.samples and self.pool.writer and not self.pool.closed:
            self.pool.writer.write(_HEADER.pack(self.key, 0, 0, False, 0, 0, 0, 0))


class _Pool:
    def __init__(self, loop):
        root = Path(envs.VLLM_ASCEND_ASR_PREDRAFT_MODEL_DIR).resolve()
        self.loop = loop
        self.ids = itertools.count(1)
        self.streams = {}
        self.pending = 0
        self.buffer = []
        self.writer = None
        self.closed = False
        self.started = asyncio.Event()
        self.task = loop.create_task(self._run(root))

    async def ready(self):
        await self.started.wait()
        if self.closed:
            raise RuntimeError("Predraft CPU scorer unavailable")

    def open(self, callback):
        key = _LOOP_STREAM | next(self.ids)
        stream = _Stream(self, key, callback)
        if not self.closed:
            self.streams[key] = stream
        return stream

    def send(self, key, packet):
        self.pending += 1
        if self.writer is None:
            self.buffer.append((key, packet))
        else:
            self.writer.write(packet)

    async def _run(self, root):
        proc = None
        try:
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-u",
                "-B",
                str(root / "async_worker.py"),
                str(root),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                limit=1 << 20,
                env=env,
            )
            header = json.loads(await asyncio.wait_for(proc.stdout.readline(), 30))
            if self.closed:
                return
            if header["mode"] != "online" or header["scores"]:
                raise ValueError("Unexpected Predraft scorer header")
            logger.info("ASR Predraft loop scorer loaded, model SHA256 %s", header["model_sha256"])
            self.writer = proc.stdin
            for key, packet in self.buffer:
                if key in self.streams:
                    self.writer.write(packet)
                else:
                    self.pending -= 1
            self.buffer.clear()
            self.started.set()
            while line := await proc.stdout.readline():
                delivered = time.monotonic_ns()
                for row in json.loads(line):
                    self.pending -= 1
                    stream = self.streams.get(row["async_id"])
                    if stream is None or self.closed:
                        continue
                    row["delivered_ns"] = delivered
                    row["latency_ms"] = (delivered - row["snap_ns"]) / 1e6
                    try:
                        stream.callback(row)
                    except Exception:
                        stream.close()
                        logger.exception("Predraft callback failed, disabling this segment")
            if not self.closed:
                raise RuntimeError("Predraft worker exited")
        except asyncio.CancelledError:
            if _pools.get(self.loop) is self:
                del _pools[self.loop]
            raise
        except Exception:
            logger.exception("Predraft scoring stopped, continuing with formal ASR")
        finally:
            self.closed = True
            self.writer = None
            self.streams.clear()
            self.buffer.clear()
            self.started.set()
            if proc is not None and proc.returncode is None:
                proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), 1)
                except asyncio.TimeoutError:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()

    async def stop(self):
        self.closed = True
        if _pools.get(self.loop) is self:
            del _pools[self.loop]
        if self.writer:
            self.writer.close()
        try:
            await asyncio.wait_for(self.task, 5)
        except asyncio.TimeoutError:
            logger.warning("Predraft scorer did not shut down in time")


def get_pool():
    """Start one scorer per serving event loop, without waiting for startup."""
    loop = asyncio.get_running_loop()
    if loop not in _pools:
        _pools[loop] = _Pool(loop)
    return _pools[loop]
