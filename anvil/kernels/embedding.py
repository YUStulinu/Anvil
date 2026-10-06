"""
Embedding lookup.

Forward is a gather (rows of the weight table). Backward is a scatter-add of
the output gradient into the rows that were used: a kernel where each thread
adds one gradient element into an fp32 accumulator with atomicAdd (a token
that appears several times in the batch receives the sum of its gradients).
"""

from __future__ import annotations

import numpy as np

from ..autograd import Function
from ..backend import xp_of
from . import _cuda

_CODE = r"""
template <typename G>
__global__ void emb_bwd(const long long* __restrict__ idx, const G* __restrict__ g, float* __restrict__ dw,
                        long long n, int dim) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n * dim) return;
    const long long row = e / dim;
    const int col = (int)(e - row * dim);
    atomicAdd(dw + idx[row] * dim + col, ld(g + e));
}
"""

_bwd = _cuda.Kernel(_CODE, "emb_bwd", _cuda.float_instantiations())


class Embedding(Function):
    @staticmethod
    def forward(ctx, indices, weight):
        xp = xp_of(weight)
        idx = xp.asarray(indices).astype(np.int64, copy=False)
        ctx.save(idx)
        ctx.extra.update(shape=weight.shape, dtype=weight.dtype)
        return xp.take(weight, idx, axis=0)

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved
        e = ctx.extra
        xp = xp_of(g)
        vocab, dim = e["shape"]
        flat_idx = idx.reshape(-1)
        g2 = g.reshape(-1, dim)
        if _cuda.use_cuda(g2):
            dw = xp.zeros((vocab, dim), np.float32)
            n = flat_idx.size
            if n:
                threads = 256
                blocks = (n * dim + threads - 1) // threads
                _bwd[g2.dtype]((blocks,), (threads,), (_cuda.contiguous(flat_idx), _cuda.contiguous(g2), dw,
                                                       np.int64(n), np.int32(dim)))
        else:
            acc = np.float64 if g.dtype == np.float64 else np.float32
            dw = xp.zeros((vocab, dim), acc)
            if xp is np:
                np.add.at(dw, flat_idx, g2.astype(acc))
            else:
                import cupyx

                cupyx.scatter_add(dw, flat_idx, g2.astype(acc))
        return None, dw.astype(e["dtype"], copy=False)
