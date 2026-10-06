"""
Cross-entropy fused with log-softmax.

The forward kernel reads each row of logits once for the maximum and once for
the sum of exponentials and stores only the row's log-sum-exp (4 bytes per row):

    loss_r = logsumexp(x_r) - x_r[t_r]          (0 for ignored rows)

The backward kernel rebuilds the softmax from the logits and that one number:

    dx_rc = (exp(x_rc - lse_r) - [c == t_r]) * w_r

where w_r is the incoming gradient divided by the number of counted rows. The
fp16 logits never need an fp32 copy (the accumulation is in fp32 registers),
and the (rows x vocabulary) probability matrix is never stored.
"""

from __future__ import annotations

import numpy as np

from ..autograd import Function
from ..backend import xp_of
from . import _cuda

_CODE = r"""
template <typename T>
__global__ void xent_fwd(const T* __restrict__ x, const long long* __restrict__ tgt, float* __restrict__ loss,
                         float* __restrict__ lse_out, int cols, long long ignore_index) {
    __shared__ float buf[32];
    const int row = blockIdx.x;
    const T* xr = x + (long long)row * cols;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, ld(xr + c));
    m = block_max(m, buf);
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __expf(ld(xr + c) - m);
    s = block_sum(s, buf);
    if (threadIdx.x == 0) {
        const float lse = m + __logf(s);
        const long long t = tgt[row];
        lse_out[row] = lse;
        loss[row] = (t == ignore_index || t < 0 || t >= cols) ? 0.f : lse - ld(xr + t);
    }
}

template <typename T>
__global__ void xent_bwd(const T* __restrict__ x, const long long* __restrict__ tgt, const float* __restrict__ lse,
                         const float* __restrict__ w, T* __restrict__ dx, int cols) {
    const int row = blockIdx.x;
    const long long base = (long long)row * cols;
    const float wr = w[row];
    const float l = lse[row];
    const long long t = tgt[row];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float p = __expf(ld(x + base + c) - l);
        st(dx + base + c, (p - (c == t ? 1.f : 0.f)) * wr);
    }
}
"""

_fwd = _cuda.Kernel(_CODE, "xent_fwd", _cuda.float_instantiations())
_bwd = _cuda.Kernel(_CODE, "xent_bwd", _cuda.float_instantiations())


def _valid(t, ignore_index, cols):
    return (t != ignore_index) & (t >= 0) & (t < cols)


# ---- NumPy twin -------------------------------------------------------------------------------------
def xent_fwd_ref(x, t, ignore_index):
    xp = xp_of(x)
    acc = np.float64 if x.dtype == np.float64 else np.float32
    xf = x.astype(acc)
    m = xf.max(axis=-1)
    lse = m + xp.log(xp.exp(xf - m[:, None]).sum(axis=-1))
    valid = _valid(t, ignore_index, x.shape[1])
    picked = xp.take_along_axis(xf, xp.where(valid, t, 0)[:, None], axis=1)[:, 0]
    return xp.where(valid, lse - picked, 0).astype(acc), lse


def xent_bwd_ref(x, t, lse, w):
    xp = xp_of(x)
    acc = lse.dtype
    p = xp.exp(x.astype(acc) - lse[:, None])
    onehot = xp.arange(x.shape[1])[None, :] == t[:, None]
    return ((p - onehot) * w[:, None]).astype(x.dtype)


class CrossEntropy(Function):
    @staticmethod
    def forward(ctx, logits, targets, ignore_index=-100, reduction="mean"):
        xp = xp_of(logits)
        lead = logits.shape[:-1]
        cols = logits.shape[-1]
        x = logits.reshape(-1, cols)
        t = xp.asarray(targets).reshape(-1).astype(np.int64, copy=False)
        if x.shape[0] != t.shape[0]:
            raise ValueError(f"cross_entropy: {x.shape[0]} rows of logits but {t.shape[0]} targets")
        if _cuda.use_cuda(x):
            x = _cuda.contiguous(x)
            t = _cuda.contiguous(t)
            rows = x.shape[0]
            loss = xp.empty(rows, np.float32)
            lse = xp.empty(rows, np.float32)
            if rows:
                _fwd[x.dtype]((rows,), (_cuda.threads_for(cols),),
                              (x, t, loss, lse, np.int32(cols), np.int64(ignore_index)))
        else:
            loss, lse = xent_fwd_ref(x, t, ignore_index)
        valid = _valid(t, ignore_index, cols)
        count = None
        if reduction == "mean":
            count = xp.maximum(valid.sum(), 1).astype(loss.dtype)
            out = loss.sum() / count
        elif reduction == "sum":
            out = loss.sum()
        elif reduction == "none":
            out = loss.reshape(lead)
        else:
            raise ValueError(f"unknown reduction {reduction!r}")
        ctx.save(x, t, lse, valid, count)
        ctx.extra.update(shape=logits.shape, reduction=reduction)
        out_dtype = np.float64 if logits.dtype == np.float64 else np.float32
        return out.astype(out_dtype, copy=False)

    @staticmethod
    def backward(ctx, g):
        x, t, lse, valid, count = ctx.saved
        e = ctx.extra
        g = g.astype(lse.dtype, copy=False)
        if e["reduction"] == "mean":
            w = valid * (g / count)
        elif e["reduction"] == "sum":
            w = valid * g
        else:
            w = valid * g.reshape(-1)
        w = w.astype(lse.dtype)
        if _cuda.use_cuda(x):
            xp = xp_of(x)
            dx = xp.empty_like(x)
            rows, cols = x.shape
            if rows:
                _bwd[x.dtype]((rows,), (_cuda.threads_for(cols),), (x, t, lse, _cuda.contiguous(w), dx, np.int32(cols)))
        else:
            dx = xent_bwd_ref(x, t, lse, w)
        return dx.reshape(e["shape"]), None
