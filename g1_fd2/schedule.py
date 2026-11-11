"""Cosine LR with a continuous phase anchor for batch-size migration."""
import math


def cosine_progress(step, total, anchor=None):
    if anchor is None:
        return (step - 1000) / max(total - 1001, 1)
    position = (step - anchor['step']) / max(total - 1 - anchor['step'], 1)
    return anchor['progress'] + (1 - anchor['progress']) * position


def learning_rate(step, total, peak, anchor=None):
    if step < 1000:
        return peak * min((step + 1) / 1000, 1.)
    phase = min(max(cosine_progress(step, total, anchor), 0.), 1.)
    return 1e-6 + .5 * (peak - 1e-6) * (1 + math.cos(math.pi * phase))
