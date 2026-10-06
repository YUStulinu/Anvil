"""
GELU, exact (erf) or tanh-approximated, and GELU fused with the bias add that
precedes it in a Transformer MLP:  y = gelu(x + b).

The fused version reads x once and writes y once; the backward pass recomputes
x + b instead of storing it, and reduces the bias gradient over the rows in fp32.

    gelu(u)   = u * Phi(u)                     Phi = standard normal CDF
    gelu'(u)  = Phi(u) + u * phi(u)            phi = standard normal PDF
"""

from __future__ import annotations

import math

import numpy as np

from ..autograd import Function
from ..backend import cp, xp_of
from . import _cuda

_PRE = r"""
__device__ __forceinline__ float gelu_f(float u, int approx) {
    if (approx) {
        const float k = 0.7978845608028654f * (u + 0.044715f * u * u * u);
        return 0.5f * u * (1.f + tanhf(k));
    }
    return 0.5f * u * (1.f + erff(u * 0.7071067811865476f));
}
__device__ __forceinline__ float gelu_grad_f(float u, int approx) {
    if (approx) {
        const float k = 0.7978845608028654f * (u + 0.044715f * u * u * u);
        const float t = tanhf(k);
        const float dk = 0.7978845608028654f * (1.f + 3.f * 0.044715f * u * u);
        return 0.5f * (1.f + t) + 0.5f * u * (1.f - t * t) * dk;
    }
    return 0.5f * (1.f + erff(u * 0.7071067811865476f)) + u * 0.3989422804014327f * __expf(-0.5f * u * u);
}
"""

if cp is not None:
    _gelu_fwd = cp.ElementwiseKernel("T x, int32 approx", "T y", "y = (T)gelu_f((float)x, approx)",
                                     "anvil_gelu_fwd", preamble=_PRE)
    _gelu_bwd = cp.ElementwiseKernel("T x, G g, int32 approx", "T dx",
                                     "dx = (T)((float)g * gelu_grad_f((float)x, approx))",
                                     "anvil_gelu_bwd", preamble=_PRE)
    _bias_gelu_fwd = cp.ElementwiseKernel("T x, B b", "T y", "y = (T)gelu_f((float)x + (float)b, 0)",
                                          "anvil_bias_gelu_fwd", preamble=_PRE)
    _bias_gelu_bwd = cp.ElementwiseKernel("T x, B b, G g", "T dx",
                                          "dx = (T)((float)g * gelu_grad_f((float)x + (float)b, 0))",
                                          "anvil_bias_gelu_bwd", preamble=_PRE)


# ---- NumPy twin -------------------------------------------------------------------------------------
_erf_scalar = np.frompyfunc(math.erf, 1, 1)


def _erf(xp, u):
    if xp is np:
        return _erf_scalar(u).astype(u.dtype)
    import cupyx.scipy.special

    return cupyx.scipy.special.erf(u)


def gelu_ref(u, approximate):
    xp = xp_of(u)
    acc = np.float64 if u.dtype == np.float64 else np.float32
    uf = u.astype(acc)
    if approximate == "tanh":
        y = 0.5 * uf * (1 + xp.tanh(math.sqrt(2 / math.pi) * (uf + 0.044715 * uf ** 3)))
    else:
        y = 0.5 * uf * (1 + _erf(xp, uf / math.sqrt(2)))
    return y.astype(u.dtype)


def gelu_grad_ref(u, approximate):
    xp = xp_of(u)
    acc = np.float64 if u.dtype == np.float64 else np.float32
    uf = u.astype(acc)
    if approximate == "tanh":
        k = math.sqrt(2 / math.pi) * (uf + 0.044715 * uf ** 3)
        t = xp.tanh(k)
        dk = math.sqrt(2 / math.pi) * (1 + 3 * 0.044715 * uf ** 2)
        return 0.5 * (1 + t) + 0.5 * uf * (1 - t * t) * dk
    return 0.5 * (1 + _erf(xp, uf / math.sqrt(2))) + uf * xp.exp(-0.5 * uf * uf) / math.sqrt(2 * math.pi)


class GELU(Function):
    @staticmethod
    def forward(ctx, x, approximate="none"):
        approx = approximate == "tanh"
        ctx.save(x)
        ctx.extra["approx"] = approximate
        if _cuda.use_cuda(x):
            return _gelu_fwd(x, np.int32(approx))
        return gelu_ref(x, approximate)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved
        approximate = ctx.extra["approx"]
        if _cuda.use_cuda(x, g):
            return _gelu_bwd(x, g, np.int32(approximate == "tanh"))
        d = gelu_grad_ref(x, approximate)
        return (g.astype(d.dtype) * d).astype(x.dtype)


class BiasGELU(Function):
    """gelu(x + b) for x of shape (..., n) and b of shape (n,); exact GELU."""

    @staticmethod
    def forward(ctx, x, b):
        ctx.save(x, b)
        if _cuda.use_cuda(x, b):
            return _bias_gelu_fwd(x, b)
        acc = np.float64 if x.dtype == np.float64 else np.float32
        return gelu_ref(x.astype(acc) + b.astype(acc), "none").astype(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, b = ctx.saved
        if _cuda.use_cuda(x, b, g):
            dx = _bias_gelu_bwd(x, b, g)
            db = dx.reshape(-1, dx.shape[-1]).sum(axis=0, dtype=np.float32)
        else:
            acc = np.float64 if x.dtype == np.float64 else np.float32
            d = g.astype(acc) * gelu_grad_ref(x.astype(acc) + b.astype(acc), "none")
            dx = d.astype(x.dtype)
            db = d.reshape(-1, d.shape[-1]).sum(axis=0)
        return dx, db.astype(b.dtype) if ctx.needs[1] else None
