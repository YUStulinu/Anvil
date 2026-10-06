"""
AdamW (Loshchilov & Hutter, 2019) over flat buffers.

For every parameter p with gradient g, at step t:
    g = g * coef                       coef = clipping coefficient / loss scale
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g^2
    p = p * (1 - lr * wd)              decoupled weight decay (matrices only by default)
    p = p - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

The constructor flattens the parameters - those with weight decay first - so
the update, the gradient norm, clipping and the fp16 overflow check are a few
kernels over the whole model, with no host synchronisation.
"""

from __future__ import annotations

import numpy as np

from ..backend import xp_of
from ..kernels import optim as k
from ..nn.flat import FlatParameters
from ..nn.module import Module


def _default_decay(name, p):
    return p.ndim >= 2


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, decay=_default_decay):
        """`params` is a Module (whose parameters get flattened) or an iterable of Parameters.
        `decay(name, p)` chooses which parameters get weight decay (default: matrices)."""
        if isinstance(params, Module):
            named = list(params.named_parameters())
            model = params
        else:
            named = [(str(i), p) for i, p in enumerate(params)]
            model = None
        decayed = [p for n, p in named if decay(n, p)]
        rest = [p for n, p in named if not decay(n, p)]
        order = decayed + rest
        self.flat = model.flatten_parameters(order) if model is not None else FlatParameters(order)
        self.n_decay = sum(p.numel() for p in decayed)
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        xp = order[0].xp
        self.m = xp.zeros(self.flat.numel, np.float32)
        self.v = xp.zeros(self.flat.numel, np.float32)
        self._t = xp.zeros((), np.float32)   # applied steps, on the device
        self.last_grad_norm = None   # 0-d device array, set by step()
        if self.flat.dtype != np.float32:
            raise TypeError("AdamW keeps fp32 master weights: create the model in float32")

    @property
    def params(self):
        return self.flat.params

    def zero_grad(self):
        self.flat.zero_grad()

    def step(self, max_grad_norm=None, scaler=None):
        """One update. Optionally clips the global gradient norm and handles a GradScaler.

        Returns the gradient norm (before clipping, unscaled) as a 0-d device array.
        """
        xp = xp_of(self.flat.data)
        inv_scale = scaler.inv_scale(xp) if scaler is not None else xp.asarray(1.0, dtype=np.float32)
        norm, coef, found_inf = k.step_coef(k.sumsq(self.flat.grad), inv_scale, max_grad_norm or 0.0)
        b1, b2 = self.betas
        k.adamw_(self.flat.data, self.flat.grad, self.m, self.v, self._t, coef, found_inf, self.lr, b1, b2,
                 self.eps, self.weight_decay, self.n_decay,
                 shadow=self.flat.shadow if self.flat.shadow_valid else None)
        if scaler is not None:
            scaler.found_inf = found_inf
        self.last_grad_norm = norm
        return norm

    @property
    def step_count(self):
        """Number of applied (not skipped) steps; reading it synchronises with the GPU."""
        return int(float(self._t))

    def state_dict(self):
        from ..backend import CPU, to_device

        return {"m": to_device(self.m, CPU), "v": to_device(self.v, CPU), "step": self.step_count,
                "lr": self.lr, "betas": self.betas, "eps": self.eps, "weight_decay": self.weight_decay}

    def load_state_dict(self, sd):
        from ..backend import to_device

        dev = self.params[0].device
        self.m[...] = to_device(np.asarray(sd["m"], np.float32), dev)
        self.v[...] = to_device(np.asarray(sd["v"], np.float32), dev)
        self._t[...] = float(sd["step"])
