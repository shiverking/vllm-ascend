"""Old endpoint GRU with causal A12 start and final-round forecasts."""
import hashlib
import json
from pathlib import Path

import numpy as np
from first_head import Forecast as Stream, F, C, acoustic, mass_mask
from block_head import BASE, Model as Block, TIME
from value_head import logistic

TAIL_SHA = "c0cd98e1afc703fb9def601c0d6e06283c6cf0b4b3c526270af146a03372fd9c"


def timing(t, pending):
    """Observable features at a completed tick, never the final duration."""
    p = t % 20
    return (float(t < 20), float(t < 40), float(pending),
            float(p == 1), float(p == 2), float(p == 3), float(p == 4),
            float(pending and p == 1), float(pending and p == 2),
            float(pending and p >= 4), min(5,p)/5.)


CLOCK = np.array([[timing(i,flag) for i in range(1,81)] for flag in (False,True)],np.float32)


def preference(old, prior, start, reuse, gain, c):
    # Keep short-lived evidence from a still-pending chunk. Only the current
    # prefix can be proposed. An unissued score holds no resource.
    rank = np.maximum(old,c["carry"]*prior)
    value = c["gain"]*np.clip(gain-1.5,-2.,3.) + c["reuse"]*(reuse-.55)
    return rank + start*value - c["penalty"]*(1.-start)


class Model(Block):
    def __init__(self,root):
        super().__init__(root)
        raw=(Path(root)/"ready.json").read_bytes()
        cfg=json.loads(raw)
        if (cfg["encoder"]!=BASE or cfg["tail"]!=self.sha256 or
                self.sha256!=TAIL_SHA or cfg["version"]!=1):
            raise ValueError("wrong forecast weights")
        self.sha256=self.signature=hashlib.sha256(raw).hexdigest()
        self.operating=cfg["operating"]
        self.admit=np.asarray(cfg["start"],np.float32)
        self.coef=np.asarray(cfg["utility"],np.float32)
        if self.admit.shape!=(12,) or self.coef.shape!=(2,98):
            raise ValueError("wrong forecast dimensions")
        if not np.isfinite(self.admit).all() or not np.isfinite(self.coef).all():
            raise ValueError("nonfinite weights")

    def direct(self,h,p,gate,t,pending):
        return self.evidence(h,p,gate,t,pending)[:3]

    def evidence(self,h,p,gate,t,pending):
        clock=CLOCK[int(pending),t-1]
        start=logistic(self.admit[:-1]@clock+self.admit[-1])
        z=np.empty(98,np.float32)
        z[:64],z[64:77],z[77],z[78:86],z[86:97],z[-1]=h,p,gate,TIME[t-1],clock,1.
        b,g=self.coef@z
        same_logit=self.w2[0]@z[:86]+self.bias[0]
        same=logistic(same_logit)
        prob=same*logistic(b)
        return start,prob,prob*float(g),float(same_logit)


class Forecast(Stream):
    passive={}

    def rank(self,p,gate,t,pending,old,prior,total):
        m=self.model
        start,prob,gain=m.direct(self.h,p,gate,t,pending)
        raw=preference(old,prior,start,prob,gain,m.operating)
        score=logistic((float(raw)-m.operating["cut"])/.1)
        return start,prob,gain,score,self.passive

    def __init__(self,model,mode):
        super().__init__(model,mode)
        self.history=(0.,0.)

    def step(self,pcm,now,pending=False):
        start_ns=now()
        if type(pending) is not bool:
            raise ValueError("invalid dependency")
        self.buf.extend(pcm)
        if len(self.buf)<2*F:
            return None
        if len(self.buf)!=2*F:
            raise ValueError("skipped causal tick")
        self.audio[:240]=self.audio[-240:]
        self.audio[240:]=np.frombuffer(self.buf,"<i2")*(1./32768)
        self.buf.clear()
        self.n+=F
        t=self.n//F
        phase=self.n%C//F
        m=self.model
        if getattr(self, '_batch_state', None) is None:
            self.h,p,gate=m.advance(acoustic(self.audio)[0],self.h)
        else:
            self.h,p,gate=self._batch_state
            self._batch_state=None
        lo,hi=mass_mask(phase)
        usable=float(p[lo+1:hi].sum())
        total=float(p[1:8].sum())
        old=usable*((1-m.mix)+m.mix*gate/max(1.e-7,total))
        score=start=prob=gain=risk=benefit=0.
        extra=self.passive
        if 0<phase<=16:
            prev,older=self.history
            prior=max(prev,.9*older)
            start,prob,gain,score,extra=self.rank(p,gate,t,pending,old,prior,total)
            self.history=(old if pending else 0.,prev)
        else:
            self.history=(0.,0.)
            if phase==17:
                # Log-only: no score, action, next-tick reservation or later credit.
                _,_,_,risk,benefit,_=m.predict(self.h,p,gate,t)
        action="none"
        if not self.issued and 0<phase<=16 and score>=m.threshold:
            action="commit"
            self.issued=True
        upcoming=not self.issued and phase<16 and float(p[3:9].sum())>=m.reserve
        out=dict(samples=self.n,score=score,predicted_end=self.n+3*F,action=action,
                 old_score=old,start_prob=start,pending=pending,reuse_prob=prob,
                 expected_rounds=gain,endpoint_prob=total,block_prob=risk,
                 block_gain_ms=benefit,upcoming=upcoming,latency_ms=(now()-start_ns)/1e6,**extra)
        self.stats["scores"].append(out)
        return out
