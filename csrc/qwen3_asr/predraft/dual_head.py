"""First direct use or blocking last chunk. Only charge mixed work in price."""
import hashlib
import json
from pathlib import Path

import numpy as np
from joint_head import Model as Joint, Forecast as Previous
from guard_head import Forecast as Guard
from ready_head import logistic

PARENT='95e832d806274d00c6bdc82b09e61d9572aaa4044fab10c7b90b2644b93a9dca'
MODES=('direct','dual','price')


def rule(c,old,prior,start,prob,now,later,price):
    # A legacy signal with credible start and final use stays protected.
    backup=(old>=.465)&(start>=.5)&(prob>=c['p0'])
    mass=np.maximum(old,.85*prior)
    direct=mass*(1-c['mix'])+prob*c['mix']
    candidate=(mass>=c['guard'])&(direct>=c['cut'])&(start>=.35)
    positive=(now-np.maximum(0.,later)>=price)
    # Protect legacy offers at low load, or where waiting loses real value.
    protect=backup & ((price==0.) | (now>=price) | (now-later>=.75))
    return protect | (candidate & positive),direct,backup


class Model(Joint):
    def __init__(self,root):
        super().__init__(root)
        raw=(Path(root)/'dual.json').read_bytes()
        cfg=json.loads(raw)
        if self.sha256!=PARENT or cfg['parent']!=PARENT or cfg['version']!=1:
            raise ValueError('wrong dual parent')
        self.final_use=np.asarray(cfg['weights'],np.float32)
        self.policy=cfg['policy']
        self.minimum_ms=cfg['tail_ms']
        if (self.final_use.shape!=(91,) or not np.isfinite(self.final_use).all() or
                not all(0<self.policy[k]<1 for k in ('cut','mix','p0','guard')) or
                not 0<self.minimum_ms<300):
            raise ValueError('invalid use model')
        self.sha256=self.signature=hashlib.sha256(raw).hexdigest()


class Forecast(Previous):
    def __init__(self,model,mode,*,variant):
        if variant not in MODES:
            raise ValueError('unknown dual treatment')
        super().__init__(model,mode)
        self.priced=variant=='price'
        self.tail_enabled=variant!='direct'
        self.passive=dict(Previous.passive,final_prob=0.,direct_value=0.,exposure_ms=0.,
                          priced=self.priced,tail_enabled=self.tail_enabled)

    def rank(self,p,gate,t,pending,old,prior,total):
        # The same design as the frozen joint predictor, evaluated once.
        start,u,gain,_,f=Guard.rank(self,p,gate,t,pending,old,prior,total)
        m=self.model
        cross=f['cross_prob']
        phase=t%20
        edge=float(phase==16)
        z=np.empty(91,np.float32)
        z[:12]=(old,cross,gain,u,start,start*gain,old*start,(1.-cross)*gain,
                phase/16.,edge,prior,start*edge)
        z[12:76],z[76:89],z[89],z[90]=self.h,p,gate,1.
        a,b,g,v=map(float,m.theta@z)
        again,ns,ng=(0.,0.,0.) if edge else (logistic(a),logistic(b),g)
        now,later=start*v,again*ns*ng
        prob=logistic(m.final_use@z)
        exposure=start*m.mixed['draft_ms']*self.load
        mix=exposure if self.priced else 0.
        price=mix/m.mixed['round_ms']
        yes,value,backup=rule(m.policy,old,prior,start,prob,now,later,price)
        # The binary proposal is final. Do not advance the parent alert twice.
        margin=abs(float(value)-m.policy['cut'])
        score=logistic(10*margin) if yes else min(.499999,logistic(-10*margin))
        f.update(again_prob=again,next_start_prob=ns,next_gain=ng,now_rounds=now,wait_rounds=later,
                 opportunity_cost=now-later,mix_ms=mix,net_rounds=now-price,
                 final_prob=prob,direct_value=float(value),exposure_ms=exposure,
                 protect_now=bool(backup and yes),defer_now=bool(not yes and
                   (backup or (value>=m.policy['cut'] and max(old,.85*prior)>=m.policy['guard'] and start>=.35))),
                 priced=self.priced,tail_enabled=self.tail_enabled)
        return start,u,gain,score,f

    def step(self,pcm,now,pending=False,*,load):
        before=now()
        r=super().step(pcm,now,pending,load=load)
        if r is None:
            return None
        if r['samples']%32000==27200:
            # A12's only last-chunk proposal point. Credit only predicted
            # reduction of final waiting. No additional future reservation.
            cost=load*self.model.mixed['draft_ms']
            r['exposure_ms']=cost
            r['mix_ms']=cost if self.priced else 0.
            if self.tail_enabled:
                needed=max(self.model.minimum_ms,r['mix_ms'])
                r['score']=logistic((r['block_gain_ms']-needed)/10.)
                if not self.issued and r['score']>=self.model.threshold:
                    r['action']='chunk'
                    self.issued=True
        r['latency_ms']=(now()-before)/1e6
        return r
