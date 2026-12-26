"""Causal dual-consumer model. The A12 clock and one-alert contract stay fixed."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from first_head import Model as Encoder, Forecast as Stream, acoustic, C, F
from value_head import BASE, logistic


def projection(t):
    """Clock-only design. The deadline here is a known periodic ASR boundary."""
    phase=t%20
    block=(t-1)//20
    return (float(block==0),float(block==1),float(block==2),float(block>=3),
            phase/10-1, (phase/10-1)**2, min(1.,phase/4), min(1.,t/10))


TIME=np.array([projection(i+1) for i in range(80)],dtype=np.float32)


def old_score(p,gate,phase):
    total=float(p[1:8].sum())
    if phase!=16:
        return .5*(total+gate)
    return .5*float(p[1:6].sum())*(1+gate/max(total,1e-7))


class Model(Encoder):
    def __init__(self,root):
        super().__init__(root)
        raw=(Path(root)/"block.json").read_bytes()
        cfg=json.loads(raw)
        if self.sha256!=cfg['encoder'] or self.sha256!=BASE or cfg["version"]!=1:
            raise ValueError("unexpected encoder or head")
        self.sha256=self.signature=hashlib.sha256(raw).hexdigest()
        self.no_wait=float(cfg["no_wait"])
        self.threshold=.5
        self.w2=np.ascontiguousarray(cfg["matrix"],np.float32)
        self.bias=np.asarray(cfg["bias"],np.float32)
        self.cal=cfg["calibration"]
        if self.w2.shape!=(6,86) or self.bias.shape!=(6,):
            raise ValueError("wrong head dimensions")

    def predict(self,h,p,gate,t):
        phase=t%20
        if not 0<phase<=17:
            return 0.,0.,0.,0.,0.,0.
        z=np.empty(86,np.float32)
        z[:64],z[64:77],z[77],z[78:]=h,p,gate,TIME[t-1]
        a,b,g,d,r,v=self.w2@z+self.bias
        c=self.cal
        end=logistic(d)
        if phase==17:
            # The known boundary is 300 ms away. Probability of waiting
            # times signed conditional reduction including zero credit for rejected requests.
            risk=logistic(r)
            benefit=risk*max(-100.,min(300.,float(v)))+(1-risk)*self.no_wait
            return 0.,0.,end,risk,benefit,logistic((benefit-c["tail"])/10.)
        same=logistic(a)
        reuse=same*logistic(b)
        gain=reuse*float(g)
        # The old end posterior ranks close calls within a window. Blend
        # with dense direct supervision to restore first-window opportunities.
        mass=old_score(p,gate,phase)
        raw=c["mix"]*mass+(1-c["mix"])*end+c["weight"]*reuse+c["gain"]*gain
        return reuse,gain,end,0.,0.,logistic((raw-c["direct"])/.15)


class Forecast(Stream):
    def step(self,pcm,now):
        start=now()
        self.buf.extend(pcm)
        if len(self.buf)<2*F:
            return None
        if len(self.buf)!=2*F:
            raise ValueError("skipped causal tick")
        self.audio[:240]=self.audio[-240:]
        self.audio[240:]=np.frombuffer(self.buf,'<i2')*(1./32768)
        self.buf.clear()
        self.n+=F
        phase=self.n%C//F
        m=self.model
        self.h,p,gate=m.advance(acoustic(self.audio)[0],self.h)
        reuse,gain,ep,risk,benefit,score=m.predict(self.h,p,gate,self.n//F)
        action="none"
        if not self.issued and 0<phase<=17 and score>=m.threshold:
            action="chunk" if phase==17 else "commit"
            self.issued=True
        upcoming=not self.issued and phase<16 and float(p[3:9].sum())>=m.reserve
        out=dict(samples=self.n,score=score,predicted_end=self.n+3*F,action=action,
                 reuse_prob=reuse,expected_rounds=gain,endpoint_prob=ep,
                 block_prob=risk,block_gain_ms=benefit,upcoming=upcoming,
                 latency_ms=(now()-start)/1e6)
        self.stats["scores"].append(out)
        return out
