"""Causal net value of an A12 proposal. No state changes in the engine."""
import hashlib
import json
from pathlib import Path

import numpy as np

from block_head import TIME
from dual_head import Forecast as Direct, Model as Frozen
from joint_head import Forecast as Stream
from ready_head import logistic

PARENT='e5b4378ccacca850866bbbf99e711c82c66afeb7031dae096f377654ec2749eb'
VARIANTS=('rescue','net','priced')


def features(x,y,z):
    # Nested populations of formal starts over 10, 30 and 100 ms.
    return (x,y-x,z-y,x>0,y>0,z>0,x>1,y>1,z>5,x*x,y*y,z*z)


def rescue_extra(c,old,start,final,high):
    return (old>=c['signal']) & (start>=c['launch']) & (final>=c['min_use']) & (high>=c['high'])


def estimate_exposure(costs,pf,enc):
    # The audio event is contained in the formal prefill event.
    none,text,audio=costs
    return (1.-pf)*none+(pf-enc)*text+enc*audio


def veto(high_gate,benefit,continuation,charge):
    return (charge>0) & np.logical_not(high_gate) & (benefit-np.maximum(continuation,0.)<charge)


class Model(Frozen):
    def __init__(self,root):
        super().__init__(root)
        raw=(Path(root)/'net.json').read_bytes()
        cfg=json.loads(raw)
        if self.sha256!=PARENT or cfg['parent']!=PARENT or cfg['version']!=1:
            raise ValueError('wrong net dependency')
        self.high_rule=cfg['rescue']
        self.minimum_ms=cfg['tail_ms']
        self.conditional_ms=cfg['conditional_ms']
        self.costs=tuple(cfg['costs'])
        self.next_step=np.asarray(cfg['step'],np.float64)
        self.future=np.asarray(cfg['future'],np.float32)
        self.high=np.asarray(cfg['high'],np.float32)
        for a,shape in ((self.next_step,(2,13)),(self.future,(87,)),(self.high,(91,))):
            if a.shape!=shape or not np.isfinite(a).all():
                raise ValueError('invalid head')
        if not (0<self.minimum_ms<300 and 0<self.conditional_ms<1000 and len(self.costs)==3
                and all(0<v<100 for v in self.costs)
                and all(0<=self.high_rule[k]<=1 for k in ('signal','launch','min_use','high'))):
            raise ValueError('invalid gates')
        self.sha256=self.signature=hashlib.sha256(raw).hexdigest()


class Forecast(Direct):
    def __init__(self,model,mode,*,variant):
        if variant not in VARIANTS:
            raise ValueError('unknown net treatment')
        super().__init__(model,mode,variant='direct')
        self.tail_enabled=variant!='rescue'
        self.apply_price=variant=='priced'
        self.unit=0.
        self.passive=dict(self.passive,tail_enabled=self.tail_enabled)

    def rank(self,p,gate,t,pending,old,prior,total):
        # Keep the old direct gate intact and apply the new price only once.
        start,u,gain,score,f=super().rank(p,gate,t,pending,old,prior,total)
        phase=t%20
        cross=f['cross_prob']
        edge=float(phase==16)
        z=np.empty(91,np.float32)
        z[:12]=(old,cross,gain,u,start,start*gain,old*start,(1.-cross)*gain,
                phase/16.,edge,prior,start*edge)
        z[12:76],z[76:89],z[89],z[90]=self.h,p,gate,1.
        high=logistic(self.model.high@z)
        keep=bool(rescue_extra(self.model.high_rule,old,start,f['final_prob'],high))
        offer=score>=.5
        extra=keep and not offer
        exposure=start*self.unit*self.load
        charge=exposure if self.apply_price else 0.
        price=charge/self.model.mixed['round_ms']
        stop=offer and bool(veto(keep,f['now_rounds'],f['wait_rounds'],price))
        if extra:
            score=logistic(high-self.model.high_rule['high'])
        if stop:
            score=min(.499999,logistic(f['opportunity_cost']-price))
        f.update(high_prob=high,rescue_high=extra,cost_veto=stop,exposure_ms=exposure,
                 mix_ms=charge,net_rounds=f['now_rounds']-price,
                 protect_now=bool((f['protect_now'] and not stop) or extra),
                 defer_now=bool(stop or (f['defer_now'] and not extra)))
        return start,u,gain,score,f

    def step(self,pcm,now,pending=False,*,load,recent):
        snap=now()
        if (len(recent)!=3 or not all(type(a) is int for a in recent) or
                not 0<=recent[0]<=recent[1]<=recent[2]):
            raise ValueError('invalid recent formal counts')
        m=self.model
        logits=m.next_step@(*features(*recent),1.)
        pf,enc=map(logistic,logits)
        enc=min(enc,pf)
        self.unit=estimate_exposure(m.costs,pf,enc)
        # Skip Direct.step's old phase-17 action. Stream.step still runs the
        # same acoustic state, direct ranking, reservation and one-shot latch.
        r=Stream.step(self,pcm,now,pending,load=load)
        if r is None:
            return None
        r.update(snap_ns=snap,rec10=recent[0],rec30=recent[1],rec100=recent[2],
                 formal_prob=pf,audio_prob=enc,high_prob=r.get('high_prob',0.),
                 rescue_high=r.get('rescue_high',False),cost_veto=r.get('cost_veto',False),
                 tail_enabled=self.tail_enabled,priced=self.apply_price,next_loss_ms=0.,tail_net_ms=0.)
        if r['samples']%32000==27200:
            t=r['samples']//1600
            # Hidden state and the current distribution exist before the next window.
            x=np.empty(87,np.float32)
            logits=m.w['out.weight']@self.h+m.w['out.bias']
            probs=np.exp(logits[:-1]-logits[:-1].max())
            x[:64],x[64:77],x[77]=self.h,probs/probs.sum(),logistic(logits[-1])
            x[78:86],x[-1]=TIME[t-1],1.
            lost=logistic(m.future@x)*m.conditional_ms
            net=r['block_gain_ms']-lost
            exposure=load*self.unit
            charge=exposure if self.apply_price else 0.
            r.update(next_loss_ms=lost,tail_net_ms=net,exposure_ms=exposure,mix_ms=charge)
            if self.tail_enabled:
                r['cost_veto']=bool(m.minimum_ms<=net<charge)
                r['score']=logistic((net-max(m.minimum_ms,charge))/10.)
                if not self.issued and r['score']>=m.threshold:
                    self.issued=True
                    r['action']='chunk'
        r['latency_ms']=(now()-snap)/1e6
        return r
