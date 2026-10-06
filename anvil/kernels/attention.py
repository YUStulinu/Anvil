"""
Scaled dot-product attention, softmax(q k^T * scale + mask) v, for q, k, v of
shape (B, H, T, D).

Two implementations behind `attention(..., impl=)`:

"math"  - three steps, the two products on cuBLAS (tensor cores in fp16):
            S = q k^T                         (B, H, Tq, Tk)
            P = softmax(S * scale + causal)   one fused kernel, + dropout
            y = P v
          The fused kernel applies the scale, the causal mask, the softmax (in
          fp32) and dropout in one pass over S; its backward twin turns dP into
          dS = P * (dP - rowsum(dP * P)) * scale in one pass too. The (Tq x Tk)
          probabilities are stored for the backward pass.

"flash" - FlashAttention (anvil/kernels/flash_attention.py): one kernel that
          never materialises S or P, keeping only the row log-sum-exp; the
          backward pass recomputes P block by block. Memory is linear in T.

"auto" picks flash when its kernel supports the shapes (fp16/fp32 on the GPU,
no dropout on the probabilities) and math otherwise.
"""

from __future__ import annotations

import math

import numpy as np

from .. import random as arandom
from ..autograd import Function
from ..backend import xp_of
from . import _cuda
from .dropout import masked_scale

_CODE = r"""
// One block per row of S (B*H*Tq rows of Tk columns). Row r is query position
// qi = r % Tq, which (bottom-right aligned causal mask) sees keys 0 .. qi + Tk - Tq.
template <typename T>
__global__ void attn_softmax_fwd(const T* __restrict__ s, T* __restrict__ p, T* __restrict__ pd,
                                 int Tq, int Tk, float scale, int causal,
                                 unsigned long long key, float drop, float drop_scale) {
    __shared__ float buf[32];
    const long long base = (long long)blockIdx.x * Tk;
    const int qi = blockIdx.x % Tq;
    const int limit = causal ? min(Tk, qi + Tk - Tq + 1) : Tk;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < limit; c += blockDim.x) m = fmaxf(m, ld(s + base + c) * scale);
    m = block_max(m, buf);
    float sum = 0.f;
    for (int c = threadIdx.x; c < limit; c += blockDim.x) sum += __expf(ld(s + base + c) * scale - m);
    sum = block_sum(sum, buf);
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    for (int c = threadIdx.x; c < Tk; c += blockDim.x) {
        const float v = c < limit ? __expf(ld(s + base + c) * scale - m) * inv : 0.f;
        st(p + base + c, v);
        if (drop > 0.f) st(pd + base + c, uniform01(key, (unsigned long long)(base + c)) >= drop ? v * drop_scale : 0.f);
    }
}

// dS = P * (dP - rowsum(dP * P)) * scale, where dP is the gradient of the
// pre-dropout probabilities (dropout's mask is regenerated from the key).
// Written over dpd in place.
template <typename T>
__global__ void attn_softmax_bwd(const T* __restrict__ p, T* __restrict__ dpd, int Tk, float scale,
                                 unsigned long long key, float drop, float drop_scale) {
    __shared__ float buf[32];
    const long long base = (long long)blockIdx.x * Tk;
    float dot = 0.f;
    for (int c = threadIdx.x; c < Tk; c += blockDim.x) {
        float dp = ld(dpd + base + c);
        if (drop > 0.f) dp = uniform01(key, (unsigned long long)(base + c)) >= drop ? dp * drop_scale : 0.f;
        dot += dp * ld(p + base + c);
    }
    dot = block_sum(dot, buf);
    for (int c = threadIdx.x; c < Tk; c += blockDim.x) {
        float dp = ld(dpd + base + c);
        if (drop > 0.f) dp = uniform01(key, (unsigned long long)(base + c)) >= drop ? dp * drop_scale : 0.f;
        st(dpd + base + c, ld(p + base + c) * (dp - dot) * scale);
    }
}
"""

_fwd = _cuda.Kernel(_CODE, "attn_softmax_fwd", _cuda.float_instantiations())
_bwd = _cuda.Kernel(_CODE, "attn_softmax_bwd", _cuda.float_instantiations())


def _swap(a):
    return xp_of(a).swapaxes(a, -1, -2)


# ---- NumPy twin -------------------------------------------------------------------------------------
def causal_mask(xp, Tq, Tk):
    """True where query i may attend to key j (bottom-right aligned)."""
    return xp.arange(Tk)[None, :] <= xp.arange(Tq)[:, None] + (Tk - Tq)


def attn_probs_ref(s, scale, causal):
    xp = xp_of(s)
    acc = np.float64 if s.dtype == np.float64 else np.float32
    z = s.astype(acc) * scale
    if causal:
        z = xp.where(causal_mask(xp, s.shape[-2], s.shape[-1]), z, -xp.inf)
    z = z - z.max(axis=-1, keepdims=True)
    e = xp.exp(z)
    return (e / e.sum(axis=-1, keepdims=True)).astype(s.dtype)


def _probs(s, scale, causal, key, p):
    """(P, P after dropout)."""
    if _cuda.use_cuda(s):
        xp = xp_of(s)
        Tq, Tk = s.shape[-2:]
        P = xp.empty_like(s)
        Pd = xp.empty_like(s) if p > 0 else P
        rows = s.size // Tk if Tk else 0
        if rows:
            _fwd[s.dtype]((rows,), (_cuda.threads_for(Tk),), (
                s, P, Pd, np.int32(Tq), np.int32(Tk), np.float32(scale), np.int32(causal),
                np.uint64(key), np.float32(p), np.float32(1.0 / (1.0 - p))))
        return P, Pd
    P = attn_probs_ref(s, scale, causal)
    return P, (masked_scale(P, key, p) if p > 0 else P)


def _probs_bwd(P, dPd, scale, key, p):
    """Gradient of the scores S from the gradient of the dropped-out probabilities."""
    if _cuda.use_cuda(P, dPd):
        dS = _cuda.contiguous(dPd.astype(P.dtype, copy=False))
        Tk = P.shape[-1]
        rows = P.size // Tk if Tk else 0
        if rows:
            _bwd[P.dtype]((rows,), (_cuda.threads_for(Tk),), (
                P, dS, np.int32(Tk), np.float32(scale), np.uint64(key), np.float32(p),
                np.float32(1.0 / (1.0 - p) if p < 1 else 0.0)))
        return dS
    dP = masked_scale(dPd, key, p) if p > 0 else dPd
    acc = np.float64 if P.dtype == np.float64 else np.float32
    Pf, dPf = P.astype(acc), dP.astype(acc)
    return (Pf * (dPf - (dPf * Pf).sum(axis=-1, keepdims=True)) * scale).astype(P.dtype)


class AttentionMath(Function):
    @staticmethod
    def forward(ctx, q, k, v, causal=True, dropout_p=0.0, scale=None):
        scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
        key = arandom.next_key() if dropout_p > 0 else 0
        s = q @ _swap(k)
        P, Pd = _probs(_cuda.contiguous(s) if _cuda.use_cuda(s) else s, scale, causal, key, dropout_p)
        del s
        y = Pd @ v
        ctx.save(q, k, v, P)
        ctx.extra.update(scale=scale, key=key, p=dropout_p)
        return y

    @staticmethod
    def backward(ctx, g):
        q, k, v, P = ctx.saved
        e = ctx.extra
        g = g.astype(v.dtype, copy=False)
        Pd = masked_scale(P, e["key"], e["p"]) if e["p"] > 0 else P
        dv = _swap(Pd) @ g if ctx.needs[2] else None
        del Pd
        dS = _probs_bwd(P, g @ _swap(v), e["scale"], e["key"], e["p"])
        dq = dS @ k if ctx.needs[0] else None
        dk = _swap(dS) @ q if ctx.needs[1] else None
        return dq, dk, dv


def flash_supported(q, k, v, dropout_p):
    from . import flash_attention

    return flash_attention.supported(q, k, v, dropout_p)


def attention(q, k, v, causal=True, dropout_p=0.0, scale=None, impl="auto"):
    """Dispatches to the math or the flash implementation (q, k, v are Tensors)."""
    if impl not in ("auto", "math", "flash"):
        raise ValueError(f"unknown attention implementation {impl!r}")
    if impl == "flash" or (impl == "auto" and flash_supported(q.data, k.data, v.data, dropout_p)):
        from . import flash_attention

        if not flash_supported(q.data, k.data, v.data, dropout_p):
            raise ValueError("flash attention needs fp16/fp32 CUDA tensors, head_dim <= 128 and no dropout")
        return flash_attention.FlashAttention.apply(q, k, v, causal=causal, scale=scale)
    return AttentionMath.apply(q, k, v, causal=causal, dropout_p=dropout_p, scale=scale)
