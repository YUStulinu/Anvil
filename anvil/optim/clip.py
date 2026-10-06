"""Gradient norm and clipping for arbitrary parameter lists (the optimizer has a fused path)."""

from __future__ import annotations

from ..autograd import no_grad
from ..kernels import optim as k


def global_grad_norm(params):
    """sqrt(sum of squared gradients) over all parameters, as a 0-d device array (no host sync)."""
    grads = [p._grad for p in params if p._grad is not None]
    if not grads:
        return None
    total = k.sumsq(grads[0])
    for g in grads[1:]:
        total = total + k.sumsq(g)
    return total ** 0.5


def clip_grad_norm(params, max_norm):
    """Scales all gradients by min(1, max_norm / (norm + 1e-6)); returns the norm before clipping."""
    params = [p for p in params if p._grad is not None]
    norm = global_grad_norm(params)
    if norm is None:
        return None
    with no_grad():
        coef = (max_norm / (norm + 1e-6)).clip(None, 1.0)
        for p in params:
            p._grad *= coef.astype(p._grad.dtype)
    return norm
