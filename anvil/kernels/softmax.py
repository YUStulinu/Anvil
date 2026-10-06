"""
Softmax and log-softmax over one dimension: one thread block per row, the row
maximum and the sum of exponentials accumulated in fp32.

    softmax      y = exp(x - max) / sum(exp(x - max))
                 dx = y * (g - sum(g * y))
    log-softmax  y = x - max - log(sum(exp(x - max)))
                 dx = g - exp(y) * sum(g)

Both backward passes need only the output y, so the input is not kept.
"""

from __future__ import annotations

import numpy as np

from ..autograd import Function
from ..backend import xp_of
from . import _cuda

_CODE = r"""
template <typename T>
__global__ void softmax_fwd(const T* __restrict__ x, T* __restrict__ y, int cols, int log_mode) {
    __shared__ float buf[32];
    const long long base = (long long)blockIdx.x * cols;
    const T* xr = x + base;
    T* yr = y + base;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, ld(xr + c));
    m = block_max(m, buf);
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __expf(ld(xr + c) - m);
    s = block_sum(s, buf);
    if (log_mode) {
        const float lse = m + __logf(s);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) st(yr + c, ld(xr + c) - lse);
    } else {
        const float inv = 1.f / s;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) st(yr + c, __expf(ld(xr + c) - m) * inv);
    }
}

template <typename T>
__global__ void softmax_bwd(const T* __restrict__ y, const T* __restrict__ g, T* __restrict__ dx, int cols, int log_mode) {
    __shared__ float buf[32];
    const long long base = (long long)blockIdx.x * cols;
    const T* yr = y + base;
    const T* gr = g + base;
    T* dr = dx + base;
    float s = 0.f;
    if (log_mode) {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) s += ld(gr + c);
        s = block_sum(s, buf);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) st(dr + c, ld(gr + c) - __expf(ld(yr + c)) * s);
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) s += ld(gr + c) * ld(yr + c);
        s = block_sum(s, buf);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) st(dr + c, ld(yr + c) * (ld(gr + c) - s));
    }
}
"""

_fwd = _cuda.Kernel(_CODE, "softmax_fwd", _cuda.float_instantiations())
_bwd = _cuda.Kernel(_CODE, "softmax_bwd", _cuda.float_instantiations())


# ---- NumPy twin (also the float64 path on the GPU) ------------------------------------------------
def _acc_dtype(dtype):
    return np.float64 if dtype == np.float64 else np.float32


def softmax_ref(x, log):
    xp = xp_of(x)
    xf = x.astype(_acc_dtype(x.dtype))
    z = xf - xf.max(axis=-1, keepdims=True)
    lse = xp.log(xp.exp(z).sum(axis=-1, keepdims=True))
    return (z - lse if log else xp.exp(z - lse)).astype(x.dtype)


def softmax_bwd_ref(y, g, log):
    xp = xp_of(y)
    acc = _acc_dtype(y.dtype)
    yf, gf = y.astype(acc), g.astype(acc)
    if log:
        dx = gf - xp.exp(yf) * gf.sum(axis=-1, keepdims=True)
    else:
        dx = yf * (gf - (gf * yf).sum(axis=-1, keepdims=True))
    return dx.astype(y.dtype)


# ---- dispatch ---------------------------------------------------------------------------------------
def softmax_last(x, log=False):
    if not _cuda.use_cuda(x):
        return softmax_ref(x, log)
    x = _cuda.contiguous(x)
    y = _cuda.cp.empty_like(x)
    rows, cols = _cuda.rows_cols(x)
    if rows:
        _fwd[x.dtype]((rows,), (_cuda.threads_for(cols),), (x, y, np.int32(cols), np.int32(log)))
    return y


def softmax_last_bwd(y, g, log=False):
    if not _cuda.use_cuda(y, g):
        return softmax_bwd_ref(y, g, log)
    g = _cuda.contiguous(g.astype(y.dtype, copy=False))
    dx = _cuda.cp.empty_like(y)
    rows, cols = _cuda.rows_cols(y)
    if rows:
        _bwd[y.dtype]((rows,), (_cuda.threads_for(cols),), (y, g, dx, np.int32(cols), np.int32(log)))
    return dx


class Softmax(Function):
    @staticmethod
    def forward(ctx, x, dim=-1, log=False):
        dim = dim % x.ndim
        last = dim == x.ndim - 1
        if not last:
            x = xp_of(x).moveaxis(x, dim, -1)
        y = softmax_last(x, log)
        ctx.save(y)
        ctx.extra.update(dim=dim, last=last, log=log)
        return y if last else xp_of(y).moveaxis(y, -1, dim)

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved
        e = ctx.extra
        if not e["last"]:
            g = xp_of(g).moveaxis(g, e["dim"], -1)
        dx = softmax_last_bwd(y, g, e["log"])
        return dx if e["last"] else xp_of(dx).moveaxis(dx, -1, e["dim"])
