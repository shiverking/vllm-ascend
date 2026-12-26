"""Protect valuable legacy alerts while suppressing cross-window starts."""
import hashlib
import json
import math
from pathlib import Path

from ready_head import Forecast as Ready, Model as Frozen, preference, logistic

READY_SHA = '854859c254eeb74a2b8a3959f0e110e16f8e29edda1cba1928f72a3aea0e6c32'
LIMIT = 6.90675


class Model(Frozen):
    def __init__(self, root):
        super().__init__(root)
        raw = (Path(root) / 'guard.json').read_bytes()
        cfg = json.loads(raw)
        if cfg['version'] != 1 or cfg['parent'] != self.sha256 or self.sha256 != READY_SHA:
            raise ValueError("unexpected guard parent")
        self.weights = tuple(map(float, cfg['cross']))
        self.rule = cfg['rule']
        self.legacy = float(json.loads((Path(root)/'first.json').read_bytes())['threshold'])
        r = self.rule
        if (len(self.weights) != 6 or not all(map(math.isfinite, self.weights))
                or not 0 < r['normal'] <= r['relaxed'] <= 1
                or not 0 < r['high'] <= 10 or not 0 < r['low_cut'] <= self.operating['cut']):
            raise ValueError("invalid guard parameters")
        self.sha256 = self.signature = hashlib.sha256(raw).hexdigest()

    def risk(self, logit, old, p, total):
        a,b,c,d,e,f = self.weights
        return logistic(a*max(-LIMIT,min(LIMIT,-logit)) + b*old + c*float(p[0])
                        + d*float(p[12]) + e*total + f)


def decide(rule, old_margin, start, raw, cut, gain, cross):
    # A rescue still needs enough launch probability and a bounded cross risk.
    backup = min(old_margin, start-.5)
    rescue = backup >= 0.
    limit = rule['relaxed'] if rescue and gain >= rule['high'] else rule['normal']
    value = raw - (rule['low_cut'] if cross < .30 else cut)
    margin = min(limit-cross, max(backup, value))
    flags = dict(cross_prob=cross, rescue=bool(rescue), value_pass=bool(value>=0.),
                 risk_pass=bool(cross<=limit))
    return logistic(float(margin)*10.), flags


class Forecast(Ready):
    passive = dict(cross_prob=0., rescue=False, value_pass=False, risk_pass=False)

    def rank(self, p, gate, t, pending, old, prior, total):
        m = self.model
        start, prob, gain, same_logit = m.evidence(self.h,p,gate,t,pending)
        cross = m.risk(same_logit, old, p, total)
        raw = preference(old,prior,start,prob,gain,m.operating)
        score, extra = decide(m.rule,old-m.legacy,start,float(raw),m.operating['cut'],gain,cross)
        return start, prob, gain, score, extra
