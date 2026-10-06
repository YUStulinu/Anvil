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

"auto" picks flash when its kernel supports the inputs (fp16 on the GPU, head
dimension 16, 32 or 64) and math otherwise. Both apply dropout to the
probabilities with the same counter-based mask, so they agree even then.
"""

from __future__ import annotations

import math

import numpy as np

from .. import random as arandom
from ..autograd import Function
from ..backend import device_of, to_device, xp_of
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


def math_forward(q, k, v, causal, dropout_p, scale):
    """Returns (y, state for math_backward)."""
    key = arandom.next_key() if dropout_p > 0 else 0
    s = q @ _swap(k)
    P, Pd = _probs(_cuda.contiguous(s) if _cuda.use_cuda(s) else s, scale, causal, key, dropout_p)
    del s
    y = Pd @ v
    return y, (q, k, v, P, scale, key, dropout_p)


def math_backward(state, g, needs=(True, True, True)):
    q, k, v, P, scale, key, p = state
    g = g.astype(v.dtype, copy=False)
    Pd = masked_scale(P, key, p) if p > 0 else P
    dv = _swap(Pd) @ g if needs[2] else None
    del Pd
    dS = _probs_bwd(P, g @ _swap(v), scale, key, p)
    dq = dS @ k if needs[0] else None
    dk = _swap(dS) @ q if needs[1] else None
    return dq, dk, dv


class AttentionMath(Function):
    @staticmethod
    def forward(ctx, q, k, v, causal=True, dropout_p=0.0, scale=None):
        scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
        y, state = math_forward(q, k, v, causal, dropout_p, scale)
        ctx.extra["state"] = state
        return y

    @staticmethod
    def backward(ctx, g):
        return math_backward(ctx.extra["state"], g, ctx.needs)


class SelfAttentionQKV(Function):
    """Causal self-attention straight from the fused projection output.

    qkv: (B, T, 3C) laid out as [q | k | v], each C = H * D split into heads.
    Returns y: (B, T, C) with the heads merged - so the split, the transposes to
    (B, H, T, D) and back, and the concatenation of dq, dk, dv in the backward
    pass are all folded into this one operation. With RoPE tables, q and k are
    rotated on the way in (and the gradients rotated back).
    """

    @staticmethod
    def forward(ctx, qkv, cos=None, sin=None, n_head=1, causal=True, dropout_p=0.0, impl="auto"):
        from . import rope as rope_k

        xp = xp_of(qkv)
        B, T, C3 = qkv.shape
        C = C3 // 3
        D = C // n_head
        scale = 1.0 / math.sqrt(D)
        heads = qkv.reshape(B, T, 3, n_head, D)
        q, k, v = (heads[:, :, i].transpose(0, 2, 1, 3) for i in range(3))     # strided views (B, H, T, D)
        if cos is not None:
            dev = device_of(qkv)
            cos, sin = to_device(cos[:T], dev), to_device(sin[:T], dev)
            q, k = rope_k._apply(q, cos, sin, 1.0), rope_k._apply(k, cos, sin, 1.0)
        use_flash = impl in ("flash", "auto") and flash_supported(q, k, v, dropout_p)
        if impl == "flash" and not use_flash:
            raise ValueError(_FLASH_REQUIREMENTS)
        ctx.extra.update(flash=use_flash, shape=(B, T, n_head, D), rope=(cos, sin))
        if use_flash:
            from . import flash_attention

            # The kernel writes each head straight into its slot of the (B, T, C) output.
            y = xp.empty((B, T, C), qkv.dtype)
            _, ctx.extra["state"] = flash_attention.forward(q, k, v, causal, scale,
                                                            out=y.reshape(B, T, n_head, D).transpose(0, 2, 1, 3),
                                                            dropout_p=dropout_p)
            return y
        q, k, v = (xp.ascontiguousarray(t) for t in (q, k, v))
        y, ctx.extra["state"] = math_forward(q, k, v, causal, dropout_p, scale)
        return xp.ascontiguousarray(y.transpose(0, 2, 1, 3)).reshape(B, T, C)

    @staticmethod
    def backward(ctx, g):
        from . import rope as rope_k

        e = ctx.extra
        B, T, H, D = e["shape"]
        xp = xp_of(g)
        gh = g.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        cos, sin = e["rope"]
        if e["flash"] and cos is None:
            from . import flash_attention

            # dq, dk, dv are written by the kernels straight into their slots of dqkv.
            dqkv = xp.empty((B, T, 3, H, D), dtype=np.float16)
            slots = [dqkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
            flash_attention.backward(e["state"], gh, *slots)
            return dqkv.reshape(B, T, 3 * H * D), None, None
        if e["flash"]:
            from . import flash_attention

            dq, dk, dv = flash_attention.backward(e["state"], gh)
        else:
            dq, dk, dv = math_backward(e["state"], xp.ascontiguousarray(gh))
        if cos is not None:
            dq, dk = rope_k._apply(dq, cos, sin, -1.0), rope_k._apply(dk, cos, sin, -1.0)
        dqkv = xp.empty((B, T, 3, H, D), dtype=dq.dtype)
        for i, d in enumerate((dq, dk, dv)):
            dqkv[:, :, i] = d.transpose(0, 2, 1, 3)
        return dqkv.reshape(B, T, 3 * H * D), None, None


_FLASH_REQUIREMENTS = ("flash attention needs fp16 CUDA tensors (autocast), head_dim 16, 32 or 64 "
                       "and 16-byte aligned rows")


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
            raise ValueError(_FLASH_REQUIREMENTS)
        return flash_attention.FlashAttention.apply(q, k, v, causal=causal, scale=scale, dropout_p=dropout_p)
    return AttentionMath.apply(q, k, v, causal=causal, dropout_p=dropout_p, scale=scale)
