"""Dedicated CPU process for causal, cross-stream scoring microbatches.

The parent retains no model state. A session key never crosses a segment
boundary. Only live callbacks can offer work. No worker can commit KV or delay finalization.
"""
import asyncio
from itertools import count
import json
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import sys
from threading import Thread
from time import monotonic_ns as clock

TICK = 1600
LOOP_STREAM = 1 << 40
HEADER = struct.Struct('<QQI?IIII')  # segment, snapshot, samples, pending, load, recent[3]
LIMIT = 16
GATHER_NS = 2_500_000
BACKLOG = 2048


def read_frames(q):
    """Single blocking reader; a close marker has no audio."""
    try:
        while True:
            header = sys.stdin.buffer.read(HEADER.size)
            if not header:
                break
            info = HEADER.unpack(header)
            pcm = sys.stdin.buffer.read(2*TICK) if info[2] else b''
            if info[2] and len(pcm) != 2*TICK:
                raise EOFError('truncated score tick')
            q.put((*info,pcm))
    except Exception as exc:
        q.put(exc)
    finally:
        q.put(None)


def batches(q):
    carry = None
    while True:
        item = q.get() if carry is None else carry
        carry = None
        if item is None:
            return
        if isinstance(item,Exception):
            raise item
        if item[2] == 0:
            yield item[0], []
            continue
        batch,seen = [item],{item[0]}
        deadline = item[1]+GATHER_NS
        while len(batch) < LIMIT:
            try:
                nxt = q.get(timeout=max(0,deadline-clock())/1e9)
            except Empty:
                break
            if nxt is None:
                yield None,batch
                return
            if isinstance(nxt,Exception):
                raise nxt
            if nxt[2] == 0 or nxt[0] in seen:
                carry = nxt
                break
            batch.append(nxt)
            seen.add(nxt[0])
        yield None,batch


def worker(root):
    from span_head import Model, Forecast
    from async_vector import advance
    m = Model(root)
    def stream(key=0):
        factory=Forecast
        if key & LOOP_STREAM:
            from loop_head import Forecast as factory
        return factory(m,'online',variant='score')
    # Allocate FFT and BLAS buffers outside all client waves.
    advance([(stream(),bytes(2*TICK),False,0,(0,0,0)) for _ in range(LIMIT)],clock)
    print(json.dumps(stream().stats),flush=True)
    q = Queue(maxsize=BACKLOG)
    reader = Thread(target=read_frames,args=(q,),daemon=True)
    reader.start()
    streams = {}
    serial = count(1)
    for close, rows in batches(q):
        if close is not None:
            if close == 0:
                if streams:
                    raise ValueError('open segment at drain')
                print('[]',flush=True)
            else:
                streams.pop(close,None)
            continue
        start = clock()
        work = []
        for key,snap,n,pending,load,x,y,z,pcm in rows:
            if key not in streams:
                streams[key] = stream(key)
            f = streams[key]
            if f.n+TICK != n:
                raise RuntimeError('out-of-order audio prefix')
            work.append((f,pcm,pending,load,(x,y,z)))
        preds = advance(work,clock)
        end = clock()
        if len(preds) != len(rows):
            raise ValueError('partial batch')
        idx = next(serial)
        for row,pred in zip(rows,preds):
            if pred['samples'] != row[2]:
                raise ValueError('bad scoring tick')
            pred.update(async_id=row[0],snap_ns=row[1],batch_ns=start,complete_ns=end,
                        batch_id=idx,batch_size=len(rows))
        print(json.dumps(preds,allow_nan=False,separators=(',',':')),flush=True)
    reader.join()


class RemoteStream:
    def __init__(self,owner,key):
        self.owner,self.key = owner,key
        self.stats = dict(owner.header,async_id=key,scores=[])
        self.partial = b''
        self.submitted = 0
        self.sealed = False
        self.closed = False
        self.callback = None

    def step(self,pcm,now,pending,*,load,recent):
        if self.closed or self.sealed:
            raise RuntimeError('score after final')
        pcm = self.partial+pcm
        if len(pcm)<2*TICK:
            self.partial = pcm
            return
        if len(pcm)!=2*TICK:
            raise ValueError('skipped score tick')
        self.partial = b''
        self.owner.check()
        if self.owner.pending >= BACKLOG:
            raise RuntimeError('scoring fell behind')
        snap = now()
        self.submitted += 1
        self.owner.pending += 1
        self.owner.pipe.write(HEADER.pack(self.key,snap,self.submitted*TICK,pending,load,*recent)+pcm)

    def receipt(self):
        self.sealed = True
        return dict(self.stats,submitted=self.submitted)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.callback = None
        self.owner.pipe.write(HEADER.pack(self.key,0,0,False,0,0,0,0))
        if len(self.stats['scores']) == self.submitted:
            self.owner.streams.pop(self.key)


class ScorePool:
    def __init__(self,log):
        self.ids = count(1)
        self.streams = {}
        self.late = []
        self.pending = 0
        self.log = Path(log)
        self.log.touch()
        self.barrier = asyncio.Event()

    async def start(self,root):
        env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,'-u','-B',str(Path(__file__).resolve()),str(root),
            stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,limit=1024*1024,env=env)
        self.pipe = self.proc.stdin
        try:
            self.header = json.loads(await asyncio.wait_for(self.proc.stdout.readline(),30))
            if self.header['mode']!='online' or self.header['scores']:
                raise ValueError('invalid worker header')
        except BaseException:
            if self.proc.returncode is None:
                self.proc.kill()
            await self.proc.wait()
            raise
        self.reader = asyncio.create_task(self.receive())

    def check(self):
        if self.reader.done():
            self.reader.result()
            raise RuntimeError('score worker exited')

    def open(self,*,loop=False):
        self.check()
        key = next(self.ids)
        if key>=LOOP_STREAM:
            raise OverflowError('worker stream id space exhausted')
        if loop:
            key |= LOOP_STREAM
        s = self.streams[key] = RemoteStream(self,key)
        return s

    async def receive(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                return
            rows = json.loads(line)
            now = clock()
            if not rows:
                self.barrier.set()
            for r in rows:
                s = self.streams[r['async_id']]
                if r['samples'] != (len(s.stats['scores'])+1)*TICK:
                    raise RuntimeError('score delivery out of order')
                r.update(delivered_ns=now,latency_ms=(now-r['snap_ns'])/1e6)
                if s.sealed or s.closed:
                    self.late.append(r)
                s.stats['scores'].append(r)
                self.pending -= 1
                if s.callback is not None and not (s.sealed or s.closed):
                    s.callback(r)
                if s.closed and len(s.stats['scores']) == s.submitted:
                    self.streams.pop(s.key)

    async def drain(self):
        # Only after all clients have received their final text and disconnected.
        self.check()
        self.barrier.clear()
        self.pipe.write(HEADER.pack(0,0,0,False,0,0,0,0))
        await asyncio.wait_for(self.barrier.wait(),15)
        self.check()
        if self.pending or self.streams:
            raise RuntimeError('incomplete score coverage')
        if self.late:
            with self.log.open('a',encoding='utf-8') as fp:
                for r in self.late:
                    print(json.dumps(r,allow_nan=False,separators=(',',':')),file=fp)
            self.late.clear()

    async def stop(self):
        self.pipe.close()
        try:
            await asyncio.wait_for(self.reader,10)
            if await asyncio.wait_for(self.proc.wait(),5):
                raise RuntimeError('scorer failed')
        finally:
            if self.proc.returncode is None:
                self.proc.kill()
                await self.proc.wait()


if __name__ == '__main__':
    worker(Path(sys.argv[1]))
