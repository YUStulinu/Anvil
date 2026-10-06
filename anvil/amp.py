"""
Mixed precision: autocast and loss scaling.

`autocast()` makes the matrix products (Linear, matmul, attention) run in fp16
on tensor cores, while everything numerically sensitive stays in fp32: the
parameters themselves (the "master weights"), the residual stream, layer-norm
statistics, softmax and cross-entropy (whose kernels read fp16 and accumulate
in fp32). Inside one autocast region a parameter is cast to fp16 once and the
cast is reused - a tied embedding used twice, for instance, is cast once.

fp16 has 5 exponent bits, so small gradients underflow to zero. `GradScaler`
multiplies the loss by a large factor S before the backward pass, so every
gradient is computed S times larger, and the optimizer step divides by S.
If the scaled gradients overflow (inf/NaN), the step is skipped and S halved;
after `growth_interval` clean steps S doubles. The scale, the overflow check
and the skip all live on the GPU: no host synchronisation per step.
"""

from __future__ import annotations

import contextlib
import threading

import numpy as np

from .autograd import Function, is_grad_enabled
from .backend import xp_of
from .tensor import Tensor

_state = threading.local()


def _get():
    if not hasattr(_state, "dtype"):
        _state.dtype = None
        _state.cache = {}
        _state.depth = 0
    return _state


def autocast_dtype():
    """The dtype matrix products run in, or None outside autocast."""
    return _get().dtype


@contextlib.contextmanager
def autocast(enabled=True, dtype=np.float16):
    s = _get()
    prev = s.dtype
    s.dtype = np.dtype(dtype) if enabled else None
    s.depth += 1
    try:
        yield
    finally:
        s.depth -= 1
        s.dtype = prev
        if s.depth == 0:
            s.cache.clear()


def cast(t, dtype=None):
    """`t` in the autocast dtype (or `dtype`), through the per-region cache for leaf tensors."""
    if t is None:
        return None
    s = _get()
    dtype = np.dtype(dtype or s.dtype)
    if t.dtype == dtype or not np.issubdtype(t.dtype, np.floating):
        return t
    flat = getattr(t, "_flat", None)
    if flat is not None and dtype == np.float16:
        # A flattened parameter: its fp16 shadow is kept current by the optimizer, no cast needed.
        return _Shadow.apply(t, shadow=flat.shadow_view(t))
    if t.is_leaf and t.requires_grad and s.depth and is_grad_enabled():
        key = (id(t), dtype.str)
        hit = s.cache.get(key)
        if hit is not None and hit[0] is t:
            return hit[1]
        out = t.astype(dtype)
        s.cache[key] = (t, out)
        return out
    return t.astype(dtype)


class _Shadow(Function):
    """The fp16 shadow of an fp32 parameter. The gradient passes through unchanged (fp16):
    accumulating it into the fp32 gradient buffer converts it on the fly."""

    @staticmethod
    def forward(ctx, p, shadow=None):
        return shadow

    @staticmethod
    def backward(ctx, g):
        return (g,)


def maybe_cast(*tensors):
    """Under autocast, every tensor in the autocast dtype; otherwise unchanged."""
    if _get().dtype is None:
        return tensors
    return tuple(cast(t) for t in tensors)


class GradScaler:
    """Dynamic loss scaling for fp16 training (the torch.amp.GradScaler algorithm).

        scaler = GradScaler()
        with autocast():
            loss = model(x, y)
        scaler.scale(loss).backward()
        optimizer.step(scaler=scaler)    # unscales, checks for inf, skips if needed
        scaler.update()
    """

    def __init__(self, init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000,
                 enabled=True):
        self.enabled = enabled
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self._init_scale = init_scale
        self._init_tracker = 0
        self._scale = None          # 0-d float32 array on the loss's device
        self._tracker = None        # clean steps since the last change
        self.found_inf = None       # set by the optimizer step

    def _ensure(self, xp):
        if self._scale is None or xp_of(self._scale) is not xp:
            self._scale = xp.asarray(self._init_scale, dtype=np.float32)
            self._tracker = xp.asarray(self._init_tracker, dtype=np.int32)

    def scale(self, loss: Tensor) -> Tensor:
        if not self.enabled:
            return loss
        self._ensure(loss.xp)
        return loss * self._scale.astype(loss.dtype)

    def inv_scale(self, xp):
        """1 / scale as a device array (1.0 when disabled)."""
        if not self.enabled:
            return xp.asarray(1.0, dtype=np.float32)
        self._ensure(xp)
        return (1.0 / self._scale).astype(np.float32)

    def update(self):
        """Adjusts the scale after a step, from the optimizer's on-device overflow flag."""
        if not self.enabled or self.found_inf is None:
            return
        xp = xp_of(self._scale)
        bad = self.found_inf > 0
        tracker = xp.where(bad, 0, self._tracker + 1).astype(np.int32)
        grow = tracker >= self.growth_interval
        self._scale = xp.where(bad, self._scale * self.backoff_factor,
                               xp.where(grow, self._scale * self.growth_factor, self._scale)).astype(np.float32)
        self._tracker = xp.where(grow, 0, tracker).astype(np.int32)
        self.found_inf = None

    def get_scale(self) -> float:
        return float(self._scale) if self.enabled and self._scale is not None else 1.0

    def state_dict(self):
        return {"scale": self.get_scale(), "tracker": int(self._tracker) if self._tracker is not None else 0}

    def load_state_dict(self, sd):
        self._init_scale = sd["scale"]
        self._init_tracker = sd.get("tracker", 0)
        self._scale = None
        self._tracker = None
