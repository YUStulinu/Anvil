"""
Layer normalisation over the last dimension, forward and backward in one
kernel each.

Forward (one block per row): mean and variance in fp32, then
    y = (x - mean) * rstd * w + b
stored in the requested output dtype - under autocast that is fp16, which
fuses the cast the next matmul would otherwise do. Only mean and rstd (8 bytes
per row) are kept for the backward pass.

Backward: with xhat = (x - mean) * rstd and gh = g * w,
    dx = rstd * (gh - mean(gh) - xhat * mean(gh * xhat))
    dw = sum over rows of g * xhat,   db = sum over rows of g
A fixed grid of blocks walks the rows; every thread keeps running dw/db sums
for the columns it owns in registers, and the per-block partial sums are added
at the end (deterministic, no atomics).
"""

from __future__ import annotations

import numpy as np

from ..autograd import Function
from ..backend import xp_of
from . import _cuda

MAX_COLS_PER_THREAD = 8

_CODE = r"""
#define MAXC 8

template <typename T, typename W, typename O>
__global__ void ln_fwd(const T* __restrict__ x, const W* __restrict__ w, const W* __restrict__ b,
                       O* __restrict__ y, float* __restrict__ mean_out, float* __restrict__ rstd_out,
                       int cols, float eps, int has_w, int has_b) {
    __shared__ float buf[32];
    const long long base = (long long)blockIdx.x * cols;
    float v[MAXC];
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < MAXC; ++k) {
        const int c = threadIdx.x + k * blockDim.x;
        v[k] = c < cols ? ld(x + base + c) : 0.f;
        s += v[k];
    }
    const float mean = block_sum(s, buf) / cols;
    float q = 0.f;
    #pragma unroll
    for (int k = 0; k < MAXC; ++k) {
        const int c = threadIdx.x + k * blockDim.x;
        const float d = c < cols ? v[k] - mean : 0.f;
        q += d * d;
    }
    const float rstd = rsqrtf(block_sum(q, buf) / cols + eps);
    #pragma unroll
    for (int k = 0; k < MAXC; ++k) {
        const int c = threadIdx.x + k * blockDim.x;
        if (c < cols) {
            float o = (v[k] - mean) * rstd;
            if (has_w) o *= ld(w + c);
            if (has_b) o += ld(b + c);
            st(y + base + c, o);
        }
    }
    if (threadIdx.x == 0) { mean_out[blockIdx.x] = mean; rstd_out[blockIdx.x] = rstd; }
}

template <typename T, typename W, typename G>
__global__ void ln_bwd(const T* __restrict__ x, const W* __restrict__ w, const G* __restrict__ g,
                       const float* __restrict__ mean, const float* __restrict__ rstd,
                       T* __restrict__ dx, float* __restrict__ dw_part, float* __restrict__ db_part,
                       int rows, int cols, int has_w) {
    __shared__ float buf[32];
    float dw[MAXC], db[MAXC], wv[MAXC];
    #pragma unroll
    for (int k = 0; k < MAXC; ++k) {
        const int c = threadIdx.x + k * blockDim.x;
        dw[k] = 0.f; db[k] = 0.f;
        wv[k] = (c < cols && has_w) ? ld(w + c) : 1.f;
    }
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const long long base = (long long)row * cols;
        const float mu = mean[row], rs = rstd[row];
        float xh[MAXC], gh[MAXC];
        float s1 = 0.f, s2 = 0.f;
        #pragma unroll
        for (int k = 0; k < MAXC; ++k) {
            const int c = threadIdx.x + k * blockDim.x;
            if (c < cols) {
                const float gv = ld(g + base + c);
                xh[k] = (ld(x + base + c) - mu) * rs;
                gh[k] = gv * wv[k];
                dw[k] += gv * xh[k];
                db[k] += gv;
            } else {
                xh[k] = 0.f; gh[k] = 0.f;
            }
            s1 += gh[k];
            s2 += gh[k] * xh[k];
        }
        s1 = block_sum(s1, buf) / cols;
        s2 = block_sum(s2, buf) / cols;
        #pragma unroll
        for (int k = 0; k < MAXC; ++k) {
            const int c = threadIdx.x + k * blockDim.x;
            if (c < cols) st(dx + base + c, rs * (gh[k] - s1 - xh[k] * s2));
        }
    }
    #pragma unroll
    for (int k = 0; k < MAXC; ++k) {
        const int c = threadIdx.x + k * blockDim.x;
        if (c < cols) {
            dw_part[(long long)blockIdx.x * cols + c] = dw[k];
            db_part[(long long)blockIdx.x * cols + c] = db[k];
        }
    }
}
"""

_fwd = _cuda.Kernel(_CODE, "ln_fwd", _cuda.float_instantiations(3))
_bwd = _cuda.Kernel(_CODE, "ln_bwd", _cuda.float_instantiations(3))


def _threads(cols):
    t = 32
    while t * MAX_COLS_PER_THREAD < cols:
        t *= 2
    if t > 1024:
        raise ValueError(f"layer_norm kernel supports up to {1024 * MAX_COLS_PER_THREAD} features, got {cols}")
    return t


# ---- NumPy twin -------------------------------------------------------------------------------------
def ln_fwd_ref(x, w, b, eps, out_dtype):
    xp = xp_of(x)
    acc = np.float64 if x.dtype == np.float64 else np.float32
    xf = x.astype(acc)
    mean = xf.mean(axis=-1)
    rstd = 1.0 / xp.sqrt(((xf - mean[..., None]) ** 2).mean(axis=-1) + eps)
    y = (xf - mean[..., None]) * rstd[..., None]
    if w is not None:
        y = y * w.astype(acc)
    if b is not None:
        y = y + b.astype(acc)
    return y.astype(out_dtype), mean.astype(acc), rstd.astype(acc)


def ln_bwd_ref(x, w, g, mean, rstd):
    acc = mean.dtype
    cols = x.shape[-1]
    xh = (x.astype(acc) - mean[:, None]) * rstd[:, None]
    gf = g.astype(acc)
    gh = gf * (w.astype(acc) if w is not None else 1.0)
    dx = rstd[:, None] * (gh - gh.sum(-1, keepdims=True) / cols - xh * (gh * xh).sum(-1, keepdims=True) / cols)
    return dx.astype(x.dtype), (gf * xh).sum(0), gf.sum(0)


class LayerNorm(Function):
    @staticmethod
    def forward(ctx, x, weight=None, bias=None, eps=1e-5, out_dtype=None):
        xp = xp_of(x)
        out_dtype = np.dtype(out_dtype or x.dtype)
        shape = x.shape
        cols = shape[-1]
        x2 = x.reshape(-1, cols)
        if _cuda.use_cuda(x2, weight, bias) and np.dtype(out_dtype) in _cuda.CTYPES:
            x2 = _cuda.contiguous(x2)
            rows = x2.shape[0]
            wdt = (weight if weight is not None else bias if bias is not None else x2).dtype
            if weight is not None and bias is not None and weight.dtype != bias.dtype:
                bias = bias.astype(weight.dtype)
            dummy = xp.empty(1, wdt)
            y = xp.empty((rows, cols), out_dtype)
            mean = xp.empty(rows, np.float32)
            rstd = xp.empty(rows, np.float32)
            if rows:
                _fwd[x2.dtype, wdt, out_dtype]((rows,), (_threads(cols),), (
                    x2, weight if weight is not None else dummy, bias if bias is not None else dummy,
                    y, mean, rstd, np.int32(cols), np.float32(eps), np.int32(weight is not None),
                    np.int32(bias is not None)))
        else:
            y, mean, rstd = ln_fwd_ref(x2, weight, bias, eps, out_dtype)
        ctx.save(x2, weight, mean, rstd)
        ctx.extra.update(shape=shape, has_b=bias is not None, wdtype=None if weight is None else weight.dtype,
                         bdtype=None if bias is None else bias.dtype)
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, g):
        x2, w, mean, rstd = ctx.saved
        e = ctx.extra
        xp = xp_of(x2)
        rows, cols = x2.shape
        g2 = g.reshape(rows, cols)
        if _cuda.use_cuda(x2, w, g2):
            g2 = _cuda.contiguous(g2)
            dx = xp.empty_like(x2)
            nblocks = int(min(rows, 512)) or 1
            dw_part = xp.empty((nblocks, cols), np.float32)
            db_part = xp.empty((nblocks, cols), np.float32)
            wdt = w.dtype if w is not None else np.float32
            if rows:
                _bwd[x2.dtype, wdt, g2.dtype]((nblocks,), (_threads(cols),), (
                    x2, w if w is not None else xp.empty(1, np.float32), g2, mean, rstd, dx, dw_part, db_part,
                    np.int32(rows), np.int32(cols), np.int32(w is not None)))
            dw, db = dw_part.sum(0), db_part.sum(0)
        else:
            dx, dw, db = ln_bwd_ref(x2, w, g2, mean, rstd)
        gw = dw.astype(e["wdtype"]) if e["wdtype"] is not None and ctx.needs[1] else None
        gb = db.astype(e["bdtype"]) if e["has_b"] and ctx.needs[2] else None
        return dx.reshape(e["shape"]), gw, gb
