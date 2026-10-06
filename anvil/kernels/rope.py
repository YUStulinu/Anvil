"""
Rotary position embedding (RoPE) on interleaved pairs: for position t and pair i,

    out[2i]   = x[2i] cos(t, i) - x[2i+1] sin(t, i)
    out[2i+1] = x[2i] sin(t, i) + x[2i+1] cos(t, i)

The backward pass is the rotation by the opposite angle. One thread handles one
pair; the output is written contiguous (B, H, T, D), so the kernel also absorbs
the copy that the (B, T, H, D) -> (B, H, T, D) transpose would otherwise need.
"""

from __future__ import annotations

import numpy as np

from ..autograd import Function
from ..backend import device_of, to_device, xp_of
from . import _cuda

_CODE = r"""
template <typename T>
__global__ void rope_kernel(const T* __restrict__ x, const float* __restrict__ cs, const float* __restrict__ sn,
                            T* __restrict__ y, long long npairs, int T_, int half, float sign,
                            long long s0, long long s1, long long s2, int H) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs) return;
    const int i = (int)(p % half);
    const long long r = p / half;            // row index over (B, H, T)
    const int t = (int)(r % T_);
    const long long bh = r / T_;
    const int h = (int)(bh % H);
    const long long b = bh / H;
    const T* xr = x + b * s0 + h * s1 + t * s2 + 2 * i;    // the last dimension is contiguous
    const float x1 = ld(xr), x2 = ld(xr + 1);
    const float c = cs[t * half + i], s = sign * sn[t * half + i];
    st(y + 2 * p, x1 * c - x2 * s);
    st(y + 2 * p + 1, x1 * s + x2 * c);
}
"""

_kernel = _cuda.Kernel(_CODE, "rope_kernel", _cuda.float_instantiations())


def rope_ref(x, cos, sin, sign=1.0):
    xp = xp_of(x)
    acc = np.float64 if x.dtype == np.float64 else np.float32
    x1, x2 = x[..., 0::2].astype(acc), x[..., 1::2].astype(acc)
    c, s = cos.astype(acc), sign * sin.astype(acc)
    out = xp.stack((x1 * c - x2 * s, x1 * s + x2 * c), axis=-1)
    return out.reshape(x.shape).astype(x.dtype)


def _apply(x, cos, sin, sign):
    if not _cuda.use_cuda(x) or x.ndim != 4 or x.strides[-1] != x.itemsize:
        return rope_ref(x, cos, sin, sign)
    xp = xp_of(x)
    B, H, T, D = x.shape
    half = D // 2
    cos = _cuda.contiguous(cos.astype(np.float32, copy=False))
    sin = _cuda.contiguous(sin.astype(np.float32, copy=False))
    y = xp.empty((B, H, T, D), x.dtype)
    npairs = B * H * T * half
    if npairs:
        es = x.itemsize
        threads = 256
        _kernel[x.dtype](((npairs + threads - 1) // threads,), (threads,), (
            x, cos, sin, y, np.int64(npairs), np.int32(T), np.int32(half), np.float32(sign),
            np.int64(x.strides[0] // es), np.int64(x.strides[1] // es), np.int64(x.strides[2] // es), np.int32(H)))
    return y


class RoPE(Function):
    """x: (B, H, T, D); cos, sin: (T, D/2) float32."""

    @staticmethod
    def forward(ctx, x, cos, sin):
        T = x.shape[-2]
        dev = device_of(x)
        cos, sin = to_device(cos[:T], dev), to_device(sin[:T], dev)
        ctx.save(cos, sin)
        return _apply(x, cos, sin, 1.0)

    @staticmethod
    def backward(ctx, g):
        cos, sin = ctx.saved
        return _apply(g, cos, sin, -1.0), None, None
