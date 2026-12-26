"""Causal one-frame re-alert, launch and final-round predictions."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

from guard_head import Model as Parent, Forecast as Guard
from ready_head import logistic

PARENT="7f9ae498e71c4e5b52194827f11128f34195756fa2748c53fe2b161566273ea2"


def decide(c,phase,gate,rescue,start,old,gain,cross,again,now,later,mix_rounds):
    # Preserve a launchable legacy signal near a disappearing opportunity.
    # The start-conditioned estimate already accounts for reuse failures.
    cost=now-later
    high=rescue & (cost>=c['floor']) & (cross<=c['risk']) & (gain>=c['gain'])
    net=now-mix_rounds
    protect=(np.logical_not(gate))&high&(net>=0.)
    weak=(np.logical_not(rescue))&(old<c['signal'])&(again>=.15)
    delay=gate & (phase<16) & (np.logical_not(high)) & (weak | (net<c['margin']) |
                ((again>=.30) & (cost<c['margin']+.5*mix_rounds)))
    return protect,delay


class Model(Parent):
    def __init__(self,root):
        super().__init__(root)
        raw=(Path(root)/'joint.json').read_bytes()
        cfg=json.loads(raw)
        if self.sha256!=PARENT or cfg['parent']!=PARENT or cfg['version']!=1:
            raise ValueError("wrong joint forecast dependency")
        self.theta=np.asarray(cfg['heads'],np.float32)
        self.stop=cfg['stop']
        self.mixed=cfg['mix']
        if (self.theta.shape!=(4,91) or not np.isfinite(self.theta).all() or
                not all(math.isfinite(self.stop[k]) for k in ('risk','signal','margin','gain','floor')) or
                not all(0<self.mixed[k]<100 for k in ('draft_ms','round_ms'))):
            raise ValueError("invalid joint parameters")
        self.sha256=self.signature=hashlib.sha256(raw).hexdigest()


class Forecast(Guard):
    passive=dict(Guard.passive,again_prob=0.,next_start_prob=0.,next_gain=0.,now_rounds=0.,
                 wait_rounds=0.,opportunity_cost=0.,mix_ms=0.,net_rounds=0.,
                 protect_now=False,defer_now=False)

    def step(self,pcm,now,pending=False,*,load):
        if type(load) is not int or load<0:
            raise ValueError("invalid active final count")
        self.load=load
        result=super().step(pcm,now,pending)
        if result is not None:
            result['load']=load
        return result

    def rank(self,p,gate,t,pending,old,prior,total):
        m=self.model
        start,u,gain,score,f=super().rank(p,gate,t,pending,old,prior,total)
        cross=f['cross_prob']
        phase=t%20
        edge=float(phase==16)
        z=np.empty(91,np.float32)
        z[:12]=(old,cross,gain,u,start,start*gain,old*start,(1.-cross)*gain,
                phase/16.,edge,prior,start*edge)
        z[12:76],z[76:89],z[89],z[90]=self.h,p,gate,1.
        a,b,g,v=map(float,m.theta@z)
        again,ns,ng=(0.,0.,0.) if edge else (logistic(a),logistic(b),g)
        current=start*v
        later=again*ns*ng
        mix=start*m.mixed['draft_ms']*self.load
        price=mix/m.mixed['round_ms']
        passed=f['risk_pass'] and (f['rescue'] or f['value_pass'])
        protect,delay=decide(m.stop,phase,passed,f['rescue'],start,old,gain,cross,again,current,later,price)
        if protect:
            score=max(.5,logistic(current-later))
        elif delay:
            score=min(.499999,logistic(current-later-price))
        f.update(again_prob=again,next_start_prob=ns,next_gain=ng,now_rounds=current,wait_rounds=later,
                 opportunity_cost=current-later,mix_ms=mix,net_rounds=current-price,
                 protect_now=bool(protect),defer_now=bool(delay))
        return start,u,gain,score,f
