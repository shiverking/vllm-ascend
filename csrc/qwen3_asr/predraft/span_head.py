"""Causal residual speech duration and next-boundary waiting time."""
from pathlib import Path
from collections import deque
import hashlib
import json
import numpy as np

from net_head import Forecast as Priced, Model as Parent, TIME, logistic

PARENT='347e2895b12994c5fd10bd84204c52bc64562fb6aef1d5c3268dcb78b0659d59'
MODES=('score','cross','span')


def decide(c, original, same, old, start, final, high, advantage, price):
    # A high-value disappearance can justify bypassing a low direct-use
    # probability. Keep a separate minimum on the current window.
    strong=(old>=.465)&(start>=.35)&(high>=c['protect'])&(same>=c['floor'])
    extend=((same>=c['expand']) & (old>=c['signal']) & (start>=.50)
            & (final>=.25) & (advantage>=price))
    return (original & ((same>=c['min_same'])|(high>=c['guard']))) | strong | extend


def durations(raw,prob,old,coef):
    return np.clip(coef[0]*raw+coef[1]*prob+coef[2]*old+coef[3],0.,500.)


class Model(Parent):
    def __init__(self,root):
        super().__init__(root)
        raw=(Path(root)/'span.json').read_bytes()
        cfg=json.loads(raw)
        if self.sha256!=PARENT or cfg['parent']!=PARENT or cfg['version']!=1:
            raise ValueError('wrong span dependency')
        self.window_rule=cfg['gate']
        self.duration_coef=cfg['duration']
        self.recoverable=cfg['recoverable']
        if (len(self.duration_coef)!=4 or not np.isfinite(self.duration_coef).all()
                or not 0<self.recoverable<1):
            raise ValueError('invalid waiting time coefficients')
        self.cut_ms=cfg['tail_ms']
        if not 0<self.cut_ms<100 or not all(0<=self.window_rule[k]<=1 for k in
                ('min_same','expand','floor','signal','protect','guard')):
            raise ValueError('invalid span gate')
        self.layers=[]
        for k,shape in [('w',(48,214)),('b',(48,)),('a',(22,48)),('c',(22,)),('curve',(2,3,21))]:
            v=np.asarray(cfg[k],np.float32)
            if v.shape!=shape or not np.isfinite(v).all():
                raise ValueError('invalid span weights')
            self.layers.append(v)
        self.sha256=self.signature=hashlib.sha256(raw).hexdigest()


class Forecast(Priced):
    def __init__(self,model,mode,*,variant):
        if variant not in MODES:
            raise ValueError('unknown span variant')
        super().__init__(model,mode,variant='priced')
        self.route_tail=variant!='cross'
        self.history_h=deque([np.zeros(64,np.float32)]*4,maxlen=4)
        self.feat=np.empty(214,np.float32)

    def project(self,t,p,gate):
        x=self.feat
        x[:64],x[64:77],x[77]=self.h,p,gate
        x[78:86],x[86:150],x[150:]=TIME[t-1],self.history_h[-1],self.history_h[0]
        w,b,a,c,curve=self.model.layers
        v=a@np.tanh(w@x+b)+c
        pm=np.exp(v[:21]-v[:21].max())
        pm/=pm.sum()
        return pm,logistic(v[21])

    def rank(self,p,gate,t,pending,old,prior,total):
        start,u,gain,score,f=super().rank(p,gate,t,pending,old,prior,total)
        pm,direct=self.project(t,p,gate)
        same=.3*(float(pm[:20-t%20].sum())+direct)+.4*(1.-f['cross_prob'])
        yes=score>=.5
        allowed=bool(decide(self.model.window_rule,yes,same,old,start,f['final_prob'],f['high_prob'],
                      f['now_rounds']-max(0.,f['wait_rounds']),f['mix_ms']/self.model.mixed['round_ms']))
        f.update(window_prob=same,window_veto=yes and not allowed,window_rescue=allowed and not yes)
        if yes!=allowed:
            score=.5 if allowed else 0.
        return start,u,gain,score,f

    def step(self,pcm,now,pending=False,*,load,recent):
        spent=self.issued
        r=super().step(pcm,now,pending,load=load,recent=recent)
        if r is None:
            return None
        t=r['samples']//1600
        r.update(window_prob=r.get('window_prob',0.),window_veto=r.get('window_veto',False),
                 window_rescue=r.get('window_rescue',False),wait_prob=0.,wait_ms=0.,
                 wait_gain_ms=0.,span_net_ms=0.)
        if t%20==17:
            v=self.model.w['out.weight']@self.h+self.model.w['out.bias']
            p=np.exp(v[:-1]-v[:-1].max())
            pm,_=self.project(t,p/p.sum(),logistic(v[-1]))
            prob,duration,saved=map(float,self.model.layers[-1][int(t!=17)]@pm)
            duration=float(durations(duration,prob,r['block_prob'],self.model.duration_coef))
            saved=.6*duration*self.model.recoverable+.4*r['block_gain_ms']
            margin=saved-r['next_loss_ms']
            r.update(wait_prob=prob,wait_ms=duration,wait_gain_ms=saved,span_net_ms=margin)
            if self.route_tail:
                fee=r['mix_ms']
                threshold=self.model.cut_ms
                # Replace the old advisory decision before A12 sees it.
                take=not spent and margin>=max(threshold,fee)
                r.update(cost_veto=bool(threshold<=margin<fee),
                         score=logistic((margin-max(threshold,fee))/10.),
                         action='chunk' if take else 'none')
                self.issued=spent or take
        self.history_h.append(self.h)
        r['latency_ms']=(now()-r['snap_ns'])/1e6
        return r
