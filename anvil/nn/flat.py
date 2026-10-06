"""
Flat parameter and gradient buffers.

    params  [ p0 | p1 | p2 | ... ]     one contiguous fp32 array
    grads   [ g0 | g1 | g2 | ... ]     same layout

Each Parameter's `.data` becomes a view into `params` and its gradient a view
into `grads`. The autograd engine accumulates leaf gradients in place, so the
backward pass writes directly into the flat buffer; zeroing all gradients is
one memset, the global gradient norm one reduction, and an AdamW step over the
whole model one kernel.

For mixed precision the buffer also keeps an fp16 "shadow" copy of the
weights, which the AdamW kernel rewrites in the same pass that updates the
fp32 masters. Autocast then hands out views of the shadow instead of casting
every weight at every step, and their fp16 gradients are added straight into
the fp32 gradient buffer.
"""

from __future__ import annotations

import numpy as np


class FlatParameters:
    def __init__(self, params):
        seen, uniq = set(), []
        for p in params:
            if id(p) not in seen:
                seen.add(id(p))
                uniq.append(p)
        if not uniq:
            raise ValueError("no parameters to flatten")
        dtypes = {p.dtype for p in uniq}
        devices = {p.device for p in uniq}
        if len(dtypes) != 1 or len(devices) != 1:
            raise ValueError(f"flat buffers need one dtype and one device, got {dtypes} / {devices}")
        self.params = uniq
        xp = uniq[0].xp
        self.dtype = uniq[0].dtype
        self.offsets = np.cumsum([0] + [p.numel() for p in uniq]).tolist()
        n = self.offsets[-1]
        self.data = xp.empty(n, dtype=self.dtype)
        self.grad = xp.zeros(n, dtype=self.dtype)
        for p, a, b in zip(uniq, self.offsets[:-1], self.offsets[1:]):
            view = self.data[a:b].reshape(p.shape)
            view[...] = p.data
            p.data = view
            p._grad = self.grad[a:b].reshape(p.shape)
            if hasattr(p, "_flat_range"):
                p._flat = self
                p._flat_range = (a, b)
        self.shadow = None          # fp16 copy of `data`, created on first use
        self.shadow_valid = False

    def invalidate_shadow(self):
        """Call after changing parameter values outside the optimizer."""
        self.shadow_valid = False

    def shadow_view(self, p):
        """p's values in fp16, as a view into the shadow buffer (refreshed if stale)."""
        if self.shadow is None:
            self.shadow = self.data.astype(np.float16)
            self.shadow_valid = True
        elif not self.shadow_valid:
            self.shadow[...] = self.data
            self.shadow_valid = True
        a, b = p._flat_range
        return self.shadow[a:b].reshape(p.shape)

    @property
    def numel(self):
        return self.offsets[-1]

    def offset_of(self, p):
        for q, a in zip(self.params, self.offsets):
            if q is p:
                return a
        raise KeyError("parameter not in this buffer")

    def zero_grad(self):
        self.grad.fill(0)
        # Re-attach in case something replaced a gradient (e.g. a user set p.grad = None).
        for p, a, b in zip(self.params, self.offsets[:-1], self.offsets[1:]):
            if p._grad is None or p._grad.base is None:
                p._grad = self.grad[a:b].reshape(p.shape)
