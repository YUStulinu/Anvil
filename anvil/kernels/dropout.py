"""
Dropout with a counter-based mask.

Element i is kept when uniform(key, i) >= p and then scaled by 1 / (1 - p).
uniform() is a 64-bit integer hash (the splitmix64 finaliser), so the mask is a
pure function of (key, i): the forward pass stores only the key, and the
backward pass regenerates the mask while it computes dx = g * mask / (1 - p).
The NumPy twin implements the same hash, giving bit-identical masks on the CPU.
"""

from __future__ import annotations

import numpy as np

from .. import random as arandom
from ..autograd import Function
from ..backend import cp, xp_of
from . import _cuda

_PRE = r"""
__device__ __forceinline__ unsigned int mix32(unsigned long long x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (unsigned int)x;
}
__device__ __forceinline__ float uniform01(unsigned long long seed, unsigned long long i) {
    return (mix32(seed * 0x9E3779B97F4A7C15ULL + i) >> 8) * (1.0f / 16777216.0f);
}
"""

if cp is not None:
    # The same kernel serves forward (x -> y) and backward (g -> dx): both are "masked scale".
    _masked_scale = cp.ElementwiseKernel(
        "T x, uint64 key, float32 p, float32 scale", "T y",
        "y = uniform01(key, (unsigned long long)i) >= p ? (T)((float)x * scale) : (T)0",
        "anvil_dropout", preamble=_PRE)


_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def uniform_ref(key: int, n: int):
    """The kernel's uniform01(key, i) for i in [0, n), in NumPy."""
    with np.errstate(over="ignore"):
        i = np.arange(n, dtype=np.uint64)
        x = np.uint64(key) * np.uint64(0x9E3779B97F4A7C15) + i
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xFF51AFD7ED558CCD)
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xC4CEB9FE1A85EC53)
        x ^= x >> np.uint64(33)
        x &= np.uint64(0xFFFFFFFF)
    return (x >> np.uint64(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def masked_scale(x, key, p):
    scale = 1.0 / (1.0 - p)
    if _cuda.use_cuda(x):
        return _masked_scale(_cuda.contiguous(x), np.uint64(key), np.float32(p), np.float32(scale))
    xp = xp_of(x)
    keep = xp.asarray(uniform_ref(key, x.size).reshape(x.shape) >= np.float32(p))
    return (x * keep * x.dtype.type(scale)).astype(x.dtype)


class Dropout(Function):
    @staticmethod
    def forward(ctx, x, p=0.5):
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), got {p}")
        key = arandom.next_key()
        ctx.extra.update(key=key, p=p)
        return masked_scale(x, key, p)

    @staticmethod
    def backward(ctx, g):
        return (masked_scale(g, ctx.extra["key"], ctx.extra["p"]),)
