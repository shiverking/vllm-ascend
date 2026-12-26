"""Streaming Mandarin time-to-end network for the existing A12 forecast interface.

The only observation is a complete 100 ms of PCM. The chunk phase aligns the
forecast distribution with a possible consumer. The scheduler is unchanged.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

F = 1600
C = 32000
# Upper bounds in milliseconds, exclusive except for the 500 ms limit.
LIMITS = (150, 200, 250, 300, 350, 400, 450, 501, 650, 850, 1200, 2000)
W = np.hanning(401)[:-1].astype(np.float32)
HZ = 700 * np.expm1(np.linspace(np.log1p(45/700), np.log1p(7800/700), 34))
G = np.fft.rfftfreq(512, 1 / 16000.)[:, None]
MEL = np.maximum(0, np.minimum((G-HZ[:-2]) / np.diff(HZ[:-1]),
                              (HZ[2:]-G) / np.diff(HZ[1:]))).astype(np.float32)


def acoustic(audio):
    """Vectorized form for one or more consecutive ticks, with 240 samples of history."""
    windows = np.lib.stride_tricks.sliding_window_view(audio, 400, axis=-1)[..., ::160, :] * W
    power = np.abs(np.fft.rfft(windows, n=512)) ** 2
    logmel = np.log(power @ MEL + 1e-6).reshape(-1, 10, 32)
    # Last half-frame, slope, temporal dispersion, spectral tilt and voicing.
    first = logmel[:, :5].mean(1)
    last = logmel[:, 5:].mean(1)
    p = power.reshape(-1, 2, 5, 257).sum(2).reshape(-1, 257)
    ac = np.fft.irfft(p, 512)
    lag = ac[:, 45:202].argmax(1) + 45
    v = ac[np.arange(len(p)), lag] / (ac[:, 0] + 1e-6)
    pitch = v * np.log(110 / lag)
    prosody = np.stack([v, pitch, np.log(p.sum(1)+1e-5),
                        np.log(p[:, 15:75].sum(1)+1e-5),
                        np.log(p[:, 75:].sum(1)+1e-5)], axis=1).reshape(-1, 10)
    return np.concatenate([last, last-first, logmel.std(1), prosody], axis=1).astype(np.float32)


def mass_mask(phase):
    """Mass associated with a usable 300 ms A12 forecast, by chunk phase."""
    # 1.7 s generates a chunk forecast. Other eligible ticks predict direct use.
    first = 3 if phase == 17 else 0
    # At 1.5 s keep the final 450-500 ms bin (exactly 500 ms is
    # indistinguishable within the bin). At 1.6 s exclude >=400 ms.
    end = 6 if phase == 16 else 8
    return first, end


class Model:
    def __init__(self, root):
        raw = (Path(root) / 'first.json').read_bytes()
        self.sha256 = self.signature = hashlib.sha256(raw).hexdigest()
        cfg = json.loads(raw)
        if cfg['feature'] != 'causal-mel32-100-v1' or tuple(cfg['limits']) != LIMITS:
            raise ValueError('incompatible endpoint model')
        self.threshold = cfg['threshold']
        self.reserve = cfg['reserve']
        self.mix = cfg['mix']
        self.w = {k: np.ascontiguousarray(x, dtype=np.float32) for k, x in cfg['state'].items()}

    def advance(self, x, h):
        w = self.w
        z = np.tanh(w['embed.weight'] @ x + w['embed.bias'])
        a = w['rnn.weight_ih_l0'] @ z + w['rnn.bias_ih_l0']
        b = w['rnn.weight_hh_l0'] @ h + w['rnn.bias_hh_l0']
        d = len(h)
        g = 1 / (1 + np.exp(np.clip(-(a[:2*d]+b[:2*d]), -40, 40)))
        cand = np.tanh(a[2*d:] + g[:d]*b[2*d:])
        h = cand + g[d:] * (h-cand)
        logits = w['out.weight'] @ h + w['out.bias']
        p = np.exp(logits[:-1] - logits[:-1].max())
        return h, p / p.sum(), 1. / (1. + math.exp(-float(logits[-1])))


class Forecast:
    def __init__(self, model, mode):
        if mode != 'online':
            raise ValueError('online model only')
        self.model = model
        self.h = np.zeros(model.w['rnn.weight_hh_l0'].shape[1], np.float32)
        self.audio = np.zeros(240 + F, np.float32)
        self.n = 0
        self.issued = False
        self.buf = bytearray()
        self.stats = dict(mode=mode, model_sha256=model.sha256, calibration_sha256=model.signature,
                          threshold=model.threshold, scores=[])

    def step(self, pcm, now):
        start = now()
        self.buf.extend(pcm)
        if len(self.buf) < 2*F:
            return None
        if len(self.buf) != 2*F:
            raise ValueError('skipped causal tick')
        self.audio[:240] = self.audio[-240:]
        self.audio[240:] = np.frombuffer(self.buf, '<i2') * (1./32768)
        self.buf.clear()
        self.n += F
        phase = self.n % C // F
        m = self.model
        self.h, p, gate = m.advance(acoustic(self.audio)[0], self.h)
        lo, hi = mass_mask(phase)
        usable = float(p[lo+1:hi].sum())
        total = float(p[1:8].sum())
        score = usable * ((1-m.mix) + m.mix * gate / max(1.e-7, total))
        action = 'none'
        if not self.issued and 0 < phase <= 17 and score >= m.threshold:
            action = 'chunk' if phase == 17 else 'commit'
            self.issued = True
        prior = float(p[3:9].sum())
        upcoming = not self.issued and phase < 16 and prior >= m.reserve
        out = dict(samples=self.n, score=score, predicted_end=self.n+3*F, action=action,
                   upcoming=upcoming, latency_ms=(now()-start)/1e6)
        self.stats['scores'].append(out)
        return out
