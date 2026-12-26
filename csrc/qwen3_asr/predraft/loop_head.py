"""One-shot direct gate and an independent hint for the next formal chunk."""
import numpy as np
from span_head import Forecast as Prior

EDGE_CUT = .10
HORIZON_NS = 100_000_000


def allow(window, final, old, start, now, charge, round_ms,
          weight=.75, floor=.65, gain=.75, signal=.30):
    # Combined confidence is a ranking score, not a calibrated probability.
    confidence = weight*window + (1.-weight)*final
    return ((confidence >= floor) & (start >= .35) & (old >= signal)
            & (now >= np.maximum(gain, charge/round_ms)))


def confirm(window, final, old, start, now, charge, round_ms, high, previous):
    confidence=.75*window+.25*final
    persistent=(confidence>=.65)&(previous>=.50)&(now>=1.)&(old>=.30)&(start>=.35)
    valuable=((confidence>=.50)&(final>.45)&(old>=.45)&(start>=.5)
              &(now>=1.5)&(high>=.2))
    return (persistent|valuable)&(now>=charge/round_ms)


def edge_mass(p):
    # At B-100 ms, approximate the mass on [B,B+200 ms).
    # Only the final third of the <150 ms bin belongs to this interval.
    return p[...,0]/3. + p[...,1:4].sum(axis=-1)


class Forecast(Prior):
    def rank(self,p,gate,t,pending,old,prior,total):
        start,u,gain,score,f=super().rank(p,gate,t,pending,old,prior,total)
        # Consecutive evidence must come from this same formal window.
        previous=self.last_confidence if 1<t%20<=16 else 0.
        self.last_confidence=.75*f['window_prob']+.25*f['final_prob']
        take=bool(confirm(f['window_prob'],f['final_prob'],old,start,f['now_rounds'],
                          f['mix_ms'],self.model.mixed['round_ms'],f['high_prob'],previous))
        if take != (score>=.5):
            f.update(window_rescue=take,window_veto=not take)
            score=.5 if take else 0.
        return start,u,gain,score,f

    def step(self,pcm,now,pending=False,*,load,recent):
        r=super().step(pcm,now,pending,load=load,recent=recent)
        if r is None:
            return None
        # No new draft, no change to the one-shot latch, no true endpoint.
        prob=0.
        if r['samples']%32000==30400:
            v=self.model.w['out.weight']@self.h+self.model.w['out.bias']
            p=np.exp(v[:-1]-v[:-1].max())
            prob=float(edge_mass(p/p.sum()))
        r.update(urgent=bool(prob>=EDGE_CUT),edge_prob=prob)
        return r
