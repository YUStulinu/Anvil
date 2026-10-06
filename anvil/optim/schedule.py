"""Learning-rate schedules."""

import math


def cosine_with_warmup(step, lr, min_lr, warmup_steps, max_steps):
    """Linear warmup to `lr`, then a cosine decay to `min_lr` at `max_steps`."""
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr - min_lr)
