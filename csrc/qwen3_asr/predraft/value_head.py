"""A12-compatible causal forecast. Only the learned forecast changes."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from first_head import Model as Encoder, Forecast as Stream, F, C, acoustic

BASE = "57bcc22ec7563019b9236558d002eb7a9f91a54b3a4edcd1af03a9c5b49f1fd8"


def phases(t):
    pos = t % 20
    return np.stack([pos/10-1, np.sqrt(pos/20), (t-1)//20*.5,
                     (t<=20)*1., (t<=4)*1.], axis=-1).astype(np.float32)


CLOCK = phases(np.arange(1,81))


def logistic(x):
    return 1./(1.+math.exp(-max(-40.,min(40.,float(x)))))


class Model(Encoder):
    def __init__(self, root):
        super().__init__(root)
        raw = (Path(root)/"value.json").read_bytes()
        cfg = json.loads(raw)
        if cfg["encoder"] != self.sha256 or self.sha256 != BASE or cfg["version"] != 1:
            raise ValueError("incompatible value head")
        self.sha256 = self.signature = hashlib.sha256(raw).hexdigest()
        self.threshold = cfg["threshold"]
        self.penalty = cfg["penalty"]
        self.v = {k:np.ascontiguousarray(x,dtype=np.float32) for k,x in cfg["head"].items()}

    def predict(self, h, p, gate, t):
        w = self.v
        x = np.empty(83, np.float32)
        x[:64], x[64:77], x[77], x[78:] = h, p, gate, CLOCK[t-1]
        y = np.tanh(w["hidden.weight"] @ x + w["hidden.bias"])
        a,b,g,end = w["output.weight"] @ y + w["output.bias"]
        # A12 routes phase 17 to a chunk. A chunk draft cannot be a direct
        # final draft. Ineligible phases have no direct return either.
        if 0 < t%20 <= 16:
            prob = logistic(a)*logistic(b)
            gain = prob*float(g)
            score = logistic(gain-self.penalty*(1-prob))
        else:
            prob = gain = score = 0.
        return prob, gain, logistic(end), score


class Forecast(Stream):
    def step(self, pcm, now):
        start = now()
        self.buf.extend(pcm)
        if len(self.buf) < 2*F:
            return None
        if len(self.buf) != 2*F:
            raise ValueError("skipped causal tick")
        self.audio[:240] = self.audio[-240:]
        self.audio[240:] = np.frombuffer(self.buf, '<i2') * (1./32768)
        self.buf.clear()
        self.n += F
        phase = self.n % C // F
        m = self.model
        self.h, p, gate = m.advance(acoustic(self.audio)[0],self.h)
        prob, gain, ep, score = m.predict(self.h,p,gate,self.n//F)
        action = "none"
        if not self.issued and 0 < phase <= 17 and score >= m.threshold:
            action = "chunk" if phase==17 else "commit"
            self.issued = True
        # Preserve the predecessor's next-tick reservation and the A12 clock.
        upcoming = not self.issued and phase<16 and float(p[3:9].sum())>=m.reserve
        out = dict(samples=self.n,score=score,predicted_end=self.n+3*F,action=action,
                   reuse_prob=prob,expected_rounds=gain,endpoint_prob=ep,
                   upcoming=upcoming,latency_ms=(now()-start)/1e6)
        self.stats["scores"].append(out)
        return out
