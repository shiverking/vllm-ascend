"""One complete causal tick per stream. The worker owns every forecast."""
from math import exp

import numpy as np

from first_head import F, acoustic


def encode(w, x, h):
    """Batch first_head.Model.advance over independent recurrent states.

    Retain one matrix-vector reduction per row for agreement with serial
    scores near the action and reservation thresholds.
    """
    def linear(name, bias, rows):
        return (w[name] @ rows[:, :, None])[:, :, 0] + w[bias]

    z = np.tanh(linear('embed.weight', 'embed.bias', x))
    a = linear('rnn.weight_ih_l0', 'rnn.bias_ih_l0', z)
    b = linear('rnn.weight_hh_l0', 'rnn.bias_hh_l0', h)
    d = h.shape[1]
    g = 1 / (1 + np.exp(np.clip(-(a[:, :2*d] + b[:, :2*d]), -40, 40)))
    cand = np.tanh(a[:, 2*d:] + g[:, :d] * b[:, 2*d:])
    h = cand + g[:, d:] * (h - cand)
    logits = linear('out.weight', 'out.bias', h)
    p = np.exp(logits[:, :-1] - logits[:, :-1].max(1, keepdims=True))
    return h, p / p.sum(1, keepdims=True), logits[:, -1]


def advance(items, now):
    """Batch the front end and GRU; reuse the serial policy on each row."""
    if not items:
        return []
    model = items[0][0].model
    if len({id(f) for f, *_ in items}) != len(items):
        raise ValueError('two ticks of one stream in the same batch')
    if any(f.model is not model or f.buf or len(pcm) != 2*F
           or getattr(f, '_batch_state', None) is not None for f, pcm, *_ in items):
        raise ValueError('need one model and complete, unprocessed ticks')
    if len(items) == 1:
        f, pcm, pending, load, recent = items[0]
        return [f.step(pcm, now, pending, load=load, recent=recent)]

    audio = np.empty((len(items), 240+F), np.float32)
    for i, (f, pcm, *_) in enumerate(items):
        audio[i, :240] = f.audio[-240:]
        audio[i, 240:] = np.frombuffer(pcm, '<i2')
    audio[:, 240:] *= 1./32768
    states = np.stack([f.h for f, *_ in items])
    h, p, gate = encode(model.w, acoustic(audio), states)
    outputs = []
    for i, (f, pcm, pending, load, recent) in enumerate(items):
        # Don't pin other connections' hidden states in this stream's history.
        f._batch_state = h[i].copy(), p[i], 1. / (1. + exp(-float(gate[i])))
        try:
            row = f.step(pcm, now, pending, load=load, recent=recent)
            if f._batch_state is not None or row is None:
                raise RuntimeError('unconsumed recurrent state')
            outputs.append(row)
        finally:
            f._batch_state = None
    return outputs
