# SPDX-License-Identifier: Apache-2.0
"""Causal shadow generation for the Qwen3-ASR streaming service."""

import asyncio
import itertools
import logging
from collections import deque
from time import monotonic_ns

import numpy as np
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_ascend import envs
from vllm_ascend.worker.asr_predraft_score import get_pool

logger = logging.getLogger("qwen_asr.predraft")
_CHUNK = 32000
_MAX_AUDIO = 128000
_LIMIT = 12


class Predraft:
    """One scorer and one admission budget per service event loop."""

    def __init__(self, asr):
        self.asr = asr
        self.mode = envs.VLLM_ASCEND_ASR_PREDRAFT_MODE
        if self.mode not in ("loop", "rollback", "hybrid"):
            raise ValueError("VLLM_ASCEND_ASR_PREDRAFT_MODE must be loop, rollback or hybrid")
        self.pool = None if self.mode == "rollback" else get_pool()
        logger.info("ASR Predraft mode=%s", self.mode)
        self.jobs = set()
        self.starts = deque(maxlen=4096)
        self.finals = 0
        self.tail_active = False
        self.sequence = itertools.count()
        self.special = frozenset(asr.processor.tokenizer.all_special_ids)

    def segment(self, state, connection):
        if state.chunk_size_samples != _CHUNK or state.force_language not in ("Chinese", "Arabic", None, ""):
            return None
        return _Segment(self, state, connection)

    def recent(self):
        now = monotonic_ns()
        while self.starts and self.starts[0] <= now - 100_000_000:
            self.starts.popleft()
        return (sum(t > now - 10_000_000 for t in self.starts),
                sum(t > now - 30_000_000 for t in self.starts), len(self.starts))

    async def stop(self):
        for task in self.jobs:
            task.cancel()
        await asyncio.gather(*self.jobs, return_exceptions=True)
        if self.pool:
            await self.pool.stop()


class _Segment:
    def __init__(self, owner, state, connection):
        self.owner = owner
        self.state = state
        self.connection = connection
        self.stream = owner.pool.open(self.score) if owner.pool else None
        self.audio = np.empty(_MAX_AUDIO, dtype=np.float32) if self.stream else None
        self.samples = self.edge = 0
        self.sealed = self.closed = False
        self.task = None
        self.target = None
        self.ids = []
        self.cut = self.window = 0
        self.prompt = None
        self.published = 0

    def feed(self, pcm):
        if not self.stream or self.sealed or self.closed or self.samples >= _MAX_AUDIO:
            return
        end = min(_MAX_AUDIO, self.samples + len(pcm))
        if self.target is None:
            self.audio[self.samples:end] = pcm[: end - self.samples]
        self.samples = end
        self.stream.feed(pcm, self.samples // _CHUNK > self.state.chunk_id,
                         self.owner.finals, self.owner.recent())

    def score(self, prediction):
        n = prediction["samples"]
        window = n // _CHUNK
        if self.closed or self.sealed or self.samples // _CHUNK != window or self.state.chunk_id != window:
            return
        if prediction.get("urgent"):
            # This is a separate signal. It never triggers a second shadow.
            self.edge = (window + 1) * _CHUNK
        target = prediction["action"]
        if self.target or target not in ("chunk", "commit"):
            return
        self.target = target
        self.window = window
        self.cut = n
        # A slow scorer cannot move the original 300 ms forecast forward.
        slack = 300 - prediction["latency_ms"] - (self.samples - n) / 16
        owner = self.owner
        tail = target == "chunk"
        capacity = 4 if owner.finals else 8
        if slack < 150 or len(owner.jobs) >= capacity - int(tail) or (tail and owner.tail_active):
            logger.debug("Predraft denied target=%s samples=%d", target, n)
            return
        if tail:
            owner.tail_active = True
        self.task = asyncio.create_task(self.generate())
        owner.jobs.add(self.task)
        self.task.add_done_callback(self.finished)

    def finished(self, task):
        self.owner.jobs.discard(task)
        if self.target == "chunk":
            self.owner.tail_active = False
        if not task.cancelled() and (error := task.exception()) is not None:
            self.ids.clear()
            logger.warning("Predraft failed, retaining MTP5 verification only: %s", error)

    def rollback(self, prefix):
        # The service already rolls back its unstable suffix. The complete
        # suffix starts at token zero because prefill can verify that row too.
        raw = self.state._raw_decoded
        if self.owner.mode == "loop" or not raw or not raw.startswith(prefix):
            return []
        ids = self.owner.asr.processor.tokenizer.encode(raw[len(prefix):])[:_LIMIT]
        while ids and ids[-1] in self.owner.special:
            ids.pop()
        return ids

    async def generate(self):
        st = self.state
        if self.closed or self.sealed or self.window != st.chunk_id or self.samples // _CHUNK != self.window:
            return
        asr = self.owner.asr
        tokenizer = asr.processor.tokenizer
        prefix = ""
        if st.chunk_id >= st.unfixed_chunk_num:
            ids = tokenizer.encode(st._raw_decoded)
            end = max(0, len(ids) - int(st.unfixed_token_num))
            prefix = tokenizer.decode(ids[:end])
            if self.target == "chunk":
                while end and "\ufffd" in prefix:
                    end -= 1
                    prefix = tokenizer.decode(ids[:end])
        self.prompt = tokenizer.encode(st.prompt_raw + prefix)
        inp = {"prompt_token_ids": list(self.prompt), "multi_modal_data": {"audio": [self.audio[:self.cut].copy()]}}
        self.audio = None
        rid = f"shadow_{next(self.owner.sequence)}"
        seed = self.rollback(prefix)
        params = SamplingParams(temperature=0.0, max_tokens=_LIMIT, detokenize=False,
                                extra_args={"asr_predraft_ids": seed} if seed else None,
                                output_kind=RequestOutputKind.DELTA, skip_clone=True)
        logger.debug("Predraft start sid=%s seg=%d rid=%s target=%s samples=%d",
                     self.connection, st.segment_id, rid, self.target, self.cut)
        async for result in asr.model.generate(inp, params, request_id=rid, priority=10):
            if self.closed or self.sealed or st.chunk_id != self.window:
                return
            for output in result.outputs:
                self.ids.extend(output.token_ids)
            self.published = monotonic_ns()

    def cancel(self):
        if self.task is not None and not self.task.done():
            self.task.cancel()

    def seal(self):
        if self.closed or self.sealed:
            return
        self.sealed = True
        self.owner.finals += 1
        if self.stream:
            self.stream.close()
        self.cancel()

    def formal(self, target, prompt, size, prefix):
        """Snapshot published IDs without waiting. Never transfer text, KV or mutable state."""
        if self.stream:
            self.owner.starts.append(monotonic_ns())
        urgent = target == "chunk" and self.edge == size
        priority = -1 if target == "commit" or urgent else 0
        if urgent:
            logger.debug("Predraft edge sid=%s seg=%d size=%d", self.connection, self.state.segment_id, size)
            self.edge = 0
        valid = (self.target == target and self.window == self.state.chunk_id
                 and self.cut <= size and self.prompt == prompt)
        if self.window == self.state.chunk_id:
            self.cancel()
        ids = self.ids[:_LIMIT] if valid else []
        while ids and ids[-1] in self.owner.special:
            ids.pop()
        if not ids:
            seed = self.rollback(prefix)
            if seed:
                logger.debug("Predraft rollback sid=%s seg=%d target=%s width=%d",
                             self.connection, self.state.segment_id, target, len(seed))
                return {"asr_predraft_ids": seed}, priority
            return {}, priority
        self.ids.clear()
        logger.debug("Predraft use sid=%s seg=%d target=%s cut=%d size=%d width=%d age_us=%d",
                     self.connection, self.state.segment_id, target, self.cut, size, len(ids),
                     (monotonic_ns() - self.published) // 1000)
        return {"asr_predraft_ids": ids}, priority

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.sealed:
            self.owner.finals -= 1
        self.cancel()
        if self.stream:
            self.stream.close()
        self.audio = None
        self.ids.clear()
        self.state = None
