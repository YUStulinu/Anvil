"""
Compiling and launching the CUDA kernels.

Kernels are C++ templates over the storage type (float or __half), compiled
with NVRTC the first time they are needed and cached by CuPy on disk, so later
runs start instantly. `common.cuh` below is prepended to every module: fp32
load/store helpers for both storage types and warp/block reductions.
"""

from __future__ import annotations

import functools

import numpy as np

from ..backend import cp

HEADER = r"""
#include <cuda_fp16.h>

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

__device__ __forceinline__ float ld(const float* p) { return *p; }
__device__ __forceinline__ float ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ void st(float* p, float v) { *p = v; }
__device__ __forceinline__ void st(__half* p, float v) { *p = __float2half(v); }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Block-wide reductions; every thread gets the result. `buf` holds >= 32 floats.
__device__ __forceinline__ float block_sum(float v, float* buf) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) buf[warp] = v;
    __syncthreads();
    v = lane < nwarps ? buf[lane] : 0.f;
    return warp_sum(v);
}
__device__ __forceinline__ float block_max(float v, float* buf) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) buf[warp] = v;
    __syncthreads();
    v = lane < nwarps ? buf[lane] : -INFINITY;
    return warp_max(v);
}

// Counter-based random numbers: a uniform float in [0, 1) from (seed, index), so
// the backward pass can regenerate a dropout mask instead of storing it.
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

CTYPES = {np.dtype(np.float32): "float", np.dtype(np.float16): "__half"}


def ctype(dtype) -> str:
    try:
        return CTYPES[np.dtype(dtype)]
    except KeyError:
        raise TypeError(f"CUDA kernels support float32 and float16, not {np.dtype(dtype)}") from None


@functools.lru_cache(maxsize=None)
def _module(code: str, names: tuple):
    return cp.RawModule(code=HEADER + code, options=("-std=c++17", "--use_fast_math"), name_expressions=names)


class Kernel:
    """A templated kernel: `Kernel(code, "name", n_types)` then `k[float_dtype, ...](grid, block, args)`."""

    def __init__(self, code: str, name: str, instantiations):
        self.code = code
        self.name = name
        # instantiations: list of tuples of C type names, e.g. [("float",), ("__half",)]
        self.names = tuple(f"{name}<{', '.join(ts)}>" for ts in instantiations)

    def __getitem__(self, dtypes):
        if not isinstance(dtypes, tuple):
            dtypes = (dtypes,)
        expr = f"{self.name}<{', '.join(ctype(d) for d in dtypes)}>"
        return _module(self.code, self.names).get_function(expr)


def float_instantiations(n=1):
    """All combinations of {float, __half} for n template parameters."""
    combos = [()]
    for _ in range(n):
        combos = [c + (t,) for c in combos for t in ("float", "__half")]
    return combos


def rows_cols(x):
    """A contiguous array viewed as (rows, last dimension)."""
    return int(x.size // x.shape[-1]) if x.shape[-1] else 0, int(x.shape[-1])


def threads_for(cols: int) -> int:
    """Threads per row-block: enough to cover the row with a few elements each, a multiple of 32."""
    for t in (32, 64, 128, 256, 512):
        if cols <= t * 4:
            return t
    return 1024


def contiguous(a):
    return a if a.flags.c_contiguous else cp.ascontiguousarray(a)


def use_cuda(*arrays) -> bool:
    """True when the CUDA kernels apply: CuPy arrays of fp32/fp16 (float64 on the GPU uses the twin)."""
    a = arrays[0]
    if cp is None or not isinstance(a, cp.ndarray):
        return False
    return all(x is None or np.dtype(x.dtype) in CTYPES for x in arrays)
