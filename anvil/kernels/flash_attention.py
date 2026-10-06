"""
FlashAttention, forward and backward, on tensor cores (fp16, WMMA 16x16x16).

Forward (one block = 4 warps = 64 queries, each warp owning 16 query rows):
for every tile of 32 keys the block loads K and V into shared memory, each warp
computes its 16x32 scores S = Q K^T on tensor cores, and folds them into an
online softmax in fp32 (running row maximum m, running sum l, output
accumulator rescaled by exp(m_old - m_new)), then adds P V on tensor cores.
The (T x T) score matrix never exists in memory; per row only the log-sum-exp
is written out. Under a causal mask the key tiles above the diagonal are
skipped entirely, which halves the work.

Backward (FlashAttention-2): one block per tile of 64 keys walks over the
query tiles that can see it, recomputing P = exp(S - lse) from the saved
log-sum-exp, and accumulates
    dV += P^T dO,   dS = P * (dP - delta) * scale  with dP = dO V^T,
    dK += dS^T Q,   dQ += dS K  (atomically, fp32; converted to fp16 after)
where delta = rowsum(dO * O) is computed by a small kernel beforehand. dK
and dV stay in tensor-core accumulators for the whole walk.

Inputs and outputs are strided (B, H, T, D) views - the kernels read q, k, v
straight out of the fused qkv projection and write the output and the
gradients straight into their (B, T, H, D) slots - so no transposes or copies
surround the attention.

All arithmetic on scores is in base 2 (exp2 with log2(e) folded into the
scale), the usual trick that saves a multiply per element.
"""

from __future__ import annotations

import numpy as np

from ..autograd import Function
from ..backend import cp
from . import _cuda

SUPPORTED_HEAD_DIMS = (16, 32, 64)

_CODE = r"""
#include <mma.h>
using namespace nvcuda;
#define LOG2E 1.4426950408889634f

// Loads `rows` rows of D halves (row stride `rs` elements) into shared memory, zero-filling past `limit`.
template <int D>
__device__ __forceinline__ void load_tile(__half* dst, const __half* src, long long rs, int row0, int rows, int limit) {
    for (int idx = threadIdx.x; idx < rows * (D / 8); idx += blockDim.x) {
        const int r = idx / (D / 8), c8 = (idx % (D / 8)) * 8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row0 + r < limit) val = *reinterpret_cast<const uint4*>(src + (long long)(row0 + r) * rs + c8);
        *reinterpret_cast<uint4*>(dst + r * D + c8) = val;
    }
}

template <int D>
__global__ void __launch_bounds__(128) flash_fwd(
        const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
        __half* __restrict__ o, float* __restrict__ lse, int H, int Tq, int Tk,
        long long qsb, long long qsh, long long qst, long long ksb, long long ksh, long long kst,
        long long vsb, long long vsh, long long vst, long long osb, long long osh, long long ost,
        float scale, int causal, unsigned long long key, float drop, float drop_scale) {
    constexpr int BQ = 64, BK = 32, SW = (D > BK ? D : BK);
    __shared__ __align__(32) __half Qs[BQ * D];
    __shared__ __align__(32) __half Ks[BK * D];
    __shared__ __align__(32) __half Vs[BK * D];
    __shared__ __align__(32) float Ss[4][16 * SW];
    __shared__ __align__(32) __half Ps[4][16 * BK];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bh = blockIdx.y, b = bh / H, h = bh % H;
    const int q0 = (gridDim.x - 1 - blockIdx.x) * BQ;       // heaviest (causal) blocks first
    const __half* qp = q + b * qsb + h * qsh;
    const __half* kp = k + b * ksb + h * ksh;
    const __half* vp = v + b * vsb + h * vsh;
    load_tile<D>(Qs, qp, qst, q0, BQ, Tq);

    const int row = lane >> 1, hid = lane & 1;
    const int qi = q0 + warp * 16 + row;
    const int off = Tk - Tq;
    const float sl2 = scale * LOG2E;
    float m = -INFINITY, l = 0.f;
    float acc[D / 2];
    #pragma unroll
    for (int i = 0; i < D / 2; ++i) acc[i] = 0.f;

    const int kend = causal ? min(Tk, q0 + BQ + off) : Tk;
    for (int k0 = 0; k0 < kend; k0 += BK) {
        __syncthreads();
        load_tile<D>(Ks, kp, kst, k0, BK, Tk);
        load_tile<D>(Vs, vp, vst, k0, BK, Tk);
        __syncthreads();

        {   // S = Q_w K^T  (16 x BK)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc[BK / 16];
            #pragma unroll
            for (int n = 0; n < BK / 16; ++n) wmma::fill_fragment(sacc[n], 0.f);
            #pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, Qs + warp * 16 * D + kk, D);
                #pragma unroll
                for (int n = 0; n < BK / 16; ++n) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
                    wmma::load_matrix_sync(bf, Ks + n * 16 * D + kk, D);
                    wmma::mma_sync(sacc[n], a, bf, sacc[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < BK / 16; ++n) wmma::store_matrix_sync(Ss[warp] + n * 16, sacc[n], BK, wmma::mem_row_major);
        }
        __syncwarp();

        // Online softmax: this lane owns row `row`, columns [hid * BK/2, hid * BK/2 + BK/2).
        float sv[BK / 2];
        float tmax = -INFINITY;
        #pragma unroll
        for (int j = 0; j < BK / 2; ++j) {
            const int c = hid * (BK / 2) + j, kj = k0 + c;
            const bool ok = kj < Tk && (!causal || kj <= qi + off);
            sv[j] = ok ? Ss[warp][row * BK + c] * sl2 : -INFINITY;
            tmax = fmaxf(tmax, sv[j]);
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        const float mnew = fmaxf(m, tmax);
        const float msafe = mnew == -INFINITY ? 0.f : mnew;
        const float alpha = exp2f(m - msafe);
        float psum = 0.f;
        const unsigned long long rbase = ((unsigned long long)bh * Tq + qi) * Tk + k0 + hid * (BK / 2);
        #pragma unroll
        for (int j = 0; j < BK / 2; ++j) {
            float p = exp2f(sv[j] - msafe);
            psum += p;                               // the normaliser counts every probability
            if (drop > 0.f) p = uniform01(key, rbase + j) >= drop ? p * drop_scale : 0.f;
            Ps[warp][row * BK + hid * (BK / 2) + j] = __float2half(p);
        }
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        l = l * alpha + psum;
        m = mnew;
        #pragma unroll
        for (int i = 0; i < D / 2; ++i) acc[i] *= alpha;
        __syncwarp();

        {   // O_w += P_w V  (16 x D)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[D / 16];
            #pragma unroll
            for (int n = 0; n < D / 16; ++n) wmma::fill_fragment(oacc[n], 0.f);
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, Ps[warp] + kk, BK);
                #pragma unroll
                for (int n = 0; n < D / 16; ++n) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
                    wmma::load_matrix_sync(bf, Vs + kk * D + n * 16, D);
                    wmma::mma_sync(oacc[n], a, bf, oacc[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < D / 16; ++n) wmma::store_matrix_sync(Ss[warp] + n * 16, oacc[n], D, wmma::mem_row_major);
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < D / 2; ++i) acc[i] += Ss[warp][row * D + hid * (D / 2) + i];
        __syncwarp();
    }

    if (qi < Tq) {
        const float inv = l > 0.f ? 1.f / l : 0.f;
        __half* orow = o + b * osb + h * osh + (long long)qi * ost + hid * (D / 2);
        #pragma unroll
        for (int i = 0; i < D / 2; i += 2) {
            *reinterpret_cast<__half2*>(orow + i) = __floats2half2_rn(acc[i] * inv, acc[i + 1] * inv);
        }
        if (hid == 0) lse[(long long)bh * Tq + qi] = l > 0.f ? m + log2f(l) : -INFINITY;
    }
}

// delta[bh, t] = sum_d dO[b, h, t, d] * O[b, h, t, d]: one warp per row.
template <int D>
__global__ void flash_delta(const __half* __restrict__ dout, const __half* __restrict__ o, float* __restrict__ delta,
                            int H, int Tq, long long gsb, long long gsh, long long gst,
                            long long osb, long long osh, long long ost, long long rows) {
    const long long r = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int t = (int)(r % Tq);
    const long long bh = r / Tq;
    const int b = (int)(bh / H), h = (int)(bh % H);
    const __half* g = dout + b * gsb + h * gsh + (long long)t * gst;
    const __half* op = o + b * osb + h * osh + (long long)t * ost;
    float s = 0.f;
    for (int d = lane; d < D; d += 32) s += __half2float(g[d]) * __half2float(op[d]);
    s = warp_sum(s);
    if (lane == 0) delta[r] = s;
}

template <int D>
__global__ void __launch_bounds__(128) flash_bwd(
        const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
        const __half* __restrict__ dout, const float* __restrict__ lse, const float* __restrict__ delta,
        float* __restrict__ dq_acc, __half* __restrict__ dk, __half* __restrict__ dv, int H, int Tq, int Tk,
        long long qsb, long long qsh, long long qst, long long ksb, long long ksh, long long kst,
        long long vsb, long long vsh, long long vst, long long gsb, long long gsh, long long gst,
        long long dksb, long long dksh, long long dkst, long long dvsb, long long dvsh, long long dvst,
        float scale, int causal, unsigned long long key, float drop, float drop_scale) {
    constexpr int BK = 64, BQ = 32;
    __shared__ __align__(32) __half Ks[BK * D];
    __shared__ __align__(32) __half Vs[BK * D];
    __shared__ __align__(32) __half Qs[BQ * D];
    __shared__ __align__(32) __half Gs[BQ * D];
    __shared__ __align__(32) __half dSTs[BK * BQ];
    __shared__ __align__(32) float scr[4][2 * 16 * BQ];
    __shared__ float Ls[BQ], Dl[BQ];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bh = blockIdx.y, b = bh / H, h = bh % H;
    const int k0 = blockIdx.x * BK;
    const int off = Tk - Tq;
    const float sl2 = scale * LOG2E;
    const __half* qp = q + b * qsb + h * qsh;
    const __half* gp = dout + b * gsb + h * gsh;
    load_tile<D>(Ks, k + b * ksb + h * ksh, kst, k0, BK, Tk);
    load_tile<D>(Vs, v + b * vsb + h * vsh, vst, k0, BK, Tk);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dk_acc[D / 16], dv_acc[D / 16];
    #pragma unroll
    for (int n = 0; n < D / 16; ++n) { wmma::fill_fragment(dk_acc[n], 0.f); wmma::fill_fragment(dv_acc[n], 0.f); }

    float* sS = scr[warp];                 // S^T  (16 x BQ), later P (half) and dQ staging
    float* sP = scr[warp] + 16 * BQ;       // dP^T (16 x BQ)
    __half* Pw = reinterpret_cast<__half*>(sS);

    const int qstart = causal ? (max(0, k0 - off) / BQ) * BQ : 0;
    for (int q0 = qstart; q0 < Tq; q0 += BQ) {
        __syncthreads();
        load_tile<D>(Qs, qp, qst, q0, BQ, Tq);
        load_tile<D>(Gs, gp, gst, q0, BQ, Tq);
        if (threadIdx.x < BQ) {
            const int qi = q0 + threadIdx.x;
            Ls[threadIdx.x] = qi < Tq ? lse[(long long)bh * Tq + qi] : 0.f;
            Dl[threadIdx.x] = qi < Tq ? delta[(long long)bh * Tq + qi] : 0.f;
        }
        __syncthreads();

        {   // S^T_w = K_w Q^T and dP^T_w = V_w dO^T  (16 x BQ each)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc[BQ / 16], pacc[BQ / 16];
            #pragma unroll
            for (int n = 0; n < BQ / 16; ++n) { wmma::fill_fragment(sacc[n], 0.f); wmma::fill_fragment(pacc[n], 0.f); }
            #pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ak, av;
                wmma::load_matrix_sync(ak, Ks + warp * 16 * D + kk, D);
                wmma::load_matrix_sync(av, Vs + warp * 16 * D + kk, D);
                #pragma unroll
                for (int n = 0; n < BQ / 16; ++n) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bq, bg;
                    wmma::load_matrix_sync(bq, Qs + n * 16 * D + kk, D);
                    wmma::load_matrix_sync(bg, Gs + n * 16 * D + kk, D);
                    wmma::mma_sync(sacc[n], ak, bq, sacc[n]);
                    wmma::mma_sync(pacc[n], av, bg, pacc[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < BQ / 16; ++n) {
                wmma::store_matrix_sync(sS + n * 16, sacc[n], BQ, wmma::mem_row_major);
                wmma::store_matrix_sync(sP + n * 16, pacc[n], BQ, wmma::mem_row_major);
            }
        }
        __syncwarp();

        constexpr int PER = 16 * BQ / 32;
        float pv[PER], dsv[PER];
        #pragma unroll
        for (int e = 0; e < PER; ++e) {
            const int idx = lane + 32 * e, r = idx / BQ, c = idx % BQ;
            const int kj = k0 + warp * 16 + r, qi = q0 + c;
            const bool ok = kj < Tk && qi < Tq && (!causal || kj <= qi + off) && Ls[c] != -INFINITY;
            const float p = ok ? exp2f(sS[idx] * sl2 - Ls[c]) : 0.f;
            float dp = sP[idx];
            float pd = p;
            if (drop > 0.f) {
                // The forward pass's mask: element (b, h, qi, kj) of the probability matrix.
                const bool keep = uniform01(key, ((unsigned long long)bh * Tq + qi) * Tk + kj) >= drop;
                pd = keep ? p * drop_scale : 0.f;
                dp = keep ? dp * drop_scale : 0.f;
            }
            pv[e] = pd;
            dsv[e] = p * (dp - Dl[c]) * scale;
        }
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < PER; ++e) {
            const int idx = lane + 32 * e;
            Pw[idx] = __float2half(pv[e]);
            dSTs[warp * 16 * BQ + idx] = __float2half(dsv[e]);
        }
        __syncwarp();

        // dV_w += P^T_w dO,  dK_w += dS^T_w Q
        #pragma unroll
        for (int kk = 0; kk < BQ; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ap, ads;
            wmma::load_matrix_sync(ap, Pw + kk, BQ);
            wmma::load_matrix_sync(ads, dSTs + warp * 16 * BQ + kk, BQ);
            #pragma unroll
            for (int n = 0; n < D / 16; ++n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bg, bq;
                wmma::load_matrix_sync(bg, Gs + kk * D + n * 16, D);
                wmma::load_matrix_sync(bq, Qs + kk * D + n * 16, D);
                wmma::mma_sync(dv_acc[n], ap, bg, dv_acc[n]);
                wmma::mma_sync(dk_acc[n], ads, bq, dk_acc[n]);
            }
        }
        __syncthreads();   // all of dS^T is in shared memory

        // dQ (BQ x D) += dS K: (BQ/16) x (D/16) output tiles shared among the 4 warps.
        for (int f = warp; f < (BQ / 16) * (D / 16); f += 4) {
            const int rb = f / (D / 16), cb = f % (D / 16);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> qacc;
            wmma::fill_fragment(qacc, 0.f);
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bk;
                wmma::load_matrix_sync(a, dSTs + ks * BQ + rb * 16, BQ);
                wmma::load_matrix_sync(bk, Ks + ks * D + cb * 16, D);
                wmma::mma_sync(qacc, a, bk, qacc);
            }
            wmma::store_matrix_sync(sP, qacc, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = lane + 32 * e, r = idx / 16, c = idx % 16;
                const int qi = q0 + rb * 16 + r;
                if (qi < Tq) atomicAdd(dq_acc + ((long long)bh * Tq + qi) * D + cb * 16 + c, sP[idx]);
            }
            __syncwarp();
        }
    }

    // Write this warp's 16 rows of dK and dV.
    #pragma unroll
    for (int n = 0; n < D / 16; ++n) {
        #pragma unroll
        for (int which = 0; which < 2; ++which) {
            wmma::store_matrix_sync(sS, which ? dv_acc[n] : dk_acc[n], 16, wmma::mem_row_major);
            __syncwarp();
            __half* dst = which ? dv + b * dvsb + h * dvsh : dk + b * dksb + h * dksh;
            const long long rs = which ? dvst : dkst;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = lane + 32 * e, r = idx / 16, c = idx % 16;
                const int kj = k0 + warp * 16 + r;
                if (kj < Tk) dst[(long long)kj * rs + n * 16 + c] = __float2half(sS[idx]);
            }
            __syncwarp();
        }
    }
}
"""


class _K:
    def __init__(self, name):
        self.name = name

    def __getitem__(self, d):
        names = tuple(f"{n}<{dd}>" for n in ("flash_fwd", "flash_delta", "flash_bwd") for dd in SUPPORTED_HEAD_DIMS)
        return _cuda._module(_CODE, names).get_function(f"{self.name}<{d}>")


_fwd, _delta, _bwd = _K("flash_fwd"), _K("flash_delta"), _K("flash_bwd")


def _strides(a):
    """(batch, head, time) strides in elements of a (B, H, T, D) view."""
    es = a.itemsize
    return tuple(np.int64(s // es) for s in a.strides[:3])


def supported(q, k, v, dropout_p=0.0):
    if cp is None:
        return False
    for a in (q, k, v):
        if not isinstance(a, cp.ndarray) or a.dtype != np.float16 or a.ndim != 4:
            return False
        if a.shape[-1] not in SUPPORTED_HEAD_DIMS or a.strides[-1] != 2:
            return False
        if any((s // 2) % 8 for s in a.strides[:3]) or a.data.ptr % 16:
            return False
    return q.shape[-1] == k.shape[-1] == v.shape[-1] and k.shape[-2] == v.shape[-2]


def _drop_args(key, p):
    return np.uint64(key), np.float32(p), np.float32(1.0 / (1.0 - p) if p > 0 else 1.0)


def forward(q, k, v, causal, scale, out=None, dropout_p=0.0):
    """Returns (o as a (B, H, T, D) view, state). `out` may be a strided (B, H, T, D) view to write into.
    Dropout on the probabilities uses the same counter-based mask as the math path."""
    from .. import random as arandom

    key = arandom.next_key() if dropout_p > 0 else 0
    B, H, Tq, D = q.shape
    Tk = k.shape[-2]
    if out is None:
        out = cp.empty((B, H, Tq, D), np.float16)
    lse = cp.empty((B * H, Tq), np.float32)
    grid = ((Tq + 63) // 64, B * H)
    _fwd[D](grid, (128,), (q, k, v, out, lse, np.int32(H), np.int32(Tq), np.int32(Tk), *_strides(q), *_strides(k),
                          *_strides(v), *_strides(out), np.float32(scale), np.int32(causal),
                          *_drop_args(key, dropout_p)))
    return out, (q, k, v, out, lse, scale, causal, key, dropout_p)


def backward(state, g, dq=None, dk=None, dv=None):
    """Gradients for q, k, v; `dq`, `dk`, `dv` may be strided views to write into."""
    q, k, v, o, lse, scale, causal, key, dropout_p = state
    B, H, Tq, D = q.shape
    Tk = k.shape[-2]
    g = g.astype(np.float16, copy=False)
    if g.strides[-1] != 2 or any((s // 2) % 8 for s in g.strides[:3]) or g.data.ptr % 16:
        g = cp.ascontiguousarray(g)
    rows = B * H * Tq
    delta = cp.empty((B * H, Tq), np.float32)
    _delta[D](((rows + 3) // 4,), (128,), (g, o, delta, np.int32(H), np.int32(Tq), *_strides(g), *_strides(o),
                                           np.int64(rows)))
    dq_acc = cp.zeros((B * H, Tq, D), np.float32)
    dk = cp.empty((B, H, Tk, D), np.float16) if dk is None else dk
    dv = cp.empty((B, H, Tk, D), np.float16) if dv is None else dv
    grid = ((Tk + 63) // 64, B * H)
    _bwd[D](grid, (128,), (q, k, v, g, lse, delta, dq_acc, dk, dv, np.int32(H), np.int32(Tq), np.int32(Tk),
                          *_strides(q), *_strides(k), *_strides(v), *_strides(g), *_strides(dk), *_strides(dv),
                          np.float32(scale), np.int32(causal), *_drop_args(key, dropout_p)))
    dq_acc = dq_acc.reshape(B, H, Tq, D)
    if dq is None:
        dq = dq_acc.astype(np.float16)
    else:
        dq[...] = dq_acc
    return dq, dk, dv


class FlashAttention(Function):
    """softmax(q k^T * scale + causal mask) v for fp16 CUDA tensors of shape (B, H, T, D)."""

    @staticmethod
    def forward(ctx, q, k, v, causal=True, scale=None, dropout_p=0.0):
        scale = 1.0 / np.sqrt(q.shape[-1]) if scale is None else scale
        out, state = forward(q, k, v, causal, scale, dropout_p=dropout_p)
        ctx.extra["state"] = state
        return out

    @staticmethod
    def backward(ctx, g):
        return backward(ctx.extra["state"], g)
