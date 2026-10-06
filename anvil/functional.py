"""
Differentiable operations.

Each operation is a `Function` with a forward and a backward written against
the NumPy/CuPy array API, so it runs on the CPU and the GPU. The neural-network
operations at the end (softmax, layer norm, cross-entropy, GELU, dropout,
embedding, attention) dispatch to fused kernels in anvil.kernels.

Broadcasting follows NumPy; a gradient flowing into a broadcast input is
summed back to the input's shape (`unbroadcast`).
"""

from __future__ import annotations

import math

import numpy as np

from .autograd import Function
from .backend import Device, to_device, xp_of
from .tensor import Tensor


def _arr(x):
    return x.data if isinstance(x, Tensor) else x


def unbroadcast(grad, shape):
    """Sums `grad` down to `shape`, undoing NumPy broadcasting."""
    if grad.shape == tuple(shape):
        return grad
    nd = grad.ndim - len(shape)
    axes = tuple(range(nd)) + tuple(i + nd for i, s in enumerate(shape) if s == 1 and grad.shape[i + nd] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    if nd:
        grad = grad.reshape(grad.shape[nd:])
    return grad.reshape(shape)


def _shape(x):
    return x.shape if hasattr(x, "shape") else ()


# ---- elementwise arithmetic -------------------------------------------------------------
class Add(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.extra["shapes"] = (_shape(a), _shape(b))
        return a + b

    @staticmethod
    def backward(ctx, g):
        sa, sb = ctx.extra["shapes"]
        return unbroadcast(g, sa) if ctx.needs[0] else None, unbroadcast(g, sb) if ctx.needs[1] else None


class Sub(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.extra["shapes"] = (_shape(a), _shape(b))
        return a - b

    @staticmethod
    def backward(ctx, g):
        sa, sb = ctx.extra["shapes"]
        return unbroadcast(g, sa) if ctx.needs[0] else None, unbroadcast(-g, sb) if ctx.needs[1] else None


class Mul(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save(a if ctx.needs[1] else None, b if ctx.needs[0] else None)
        ctx.extra["shapes"] = (_shape(a), _shape(b))
        return a * b

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved
        sa, sb = ctx.extra["shapes"]
        return (unbroadcast(g * b, sa) if ctx.needs[0] else None, unbroadcast(g * a, sb) if ctx.needs[1] else None)


class Div(Function):
    @staticmethod
    def forward(ctx, a, b):
        out = a / b
        ctx.save(b, out)
        ctx.extra["shapes"] = (_shape(a), _shape(b))
        return out

    @staticmethod
    def backward(ctx, g):
        b, out = ctx.saved
        sa, sb = ctx.extra["shapes"]
        ga = unbroadcast(g / b, sa) if ctx.needs[0] else None
        gb = unbroadcast(-g * out / b, sb) if ctx.needs[1] else None
        return ga, gb


class Neg(Function):
    @staticmethod
    def forward(ctx, a):
        return -a

    @staticmethod
    def backward(ctx, g):
        return (-g,)


class Pow(Function):
    @staticmethod
    def forward(ctx, a, p):
        ctx.save(a)
        ctx.extra["p"] = p
        return a ** p

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved
        p = ctx.extra["p"]
        return g * p * a ** (p - 1), None


class Exp(Function):
    @staticmethod
    def forward(ctx, a):
        out = xp_of(a).exp(a)
        ctx.save(out)
        return out

    @staticmethod
    def backward(ctx, g):
        return (g * ctx.saved[0],)


class Log(Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save(a)
        return xp_of(a).log(a)

    @staticmethod
    def backward(ctx, g):
        return (g / ctx.saved[0],)


class Sqrt(Function):
    @staticmethod
    def forward(ctx, a):
        out = xp_of(a).sqrt(a)
        ctx.save(out)
        return out

    @staticmethod
    def backward(ctx, g):
        return (g / (2 * ctx.saved[0]),)


class Tanh(Function):
    @staticmethod
    def forward(ctx, a):
        out = xp_of(a).tanh(a)
        ctx.save(out)
        return out

    @staticmethod
    def backward(ctx, g):
        y = ctx.saved[0]
        return (g * (1 - y * y),)


class Sigmoid(Function):
    @staticmethod
    def forward(ctx, a):
        xp = xp_of(a)
        out = 1 / (1 + xp.exp(-a))
        ctx.save(out)
        return out

    @staticmethod
    def backward(ctx, g):
        y = ctx.saved[0]
        return (g * y * (1 - y),)


class Relu(Function):
    @staticmethod
    def forward(ctx, a):
        mask = a > 0
        ctx.save(mask)
        return a * mask

    @staticmethod
    def backward(ctx, g):
        return (g * ctx.saved[0],)


class Abs(Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save(a)
        return xp_of(a).abs(a)

    @staticmethod
    def backward(ctx, g):
        return (g * xp_of(g).sign(ctx.saved[0]),)


class Cast(Function):
    """dtype conversion; the gradient is converted back."""

    @staticmethod
    def forward(ctx, a, dtype):
        ctx.extra["dtype"] = a.dtype
        return a.astype(dtype)

    @staticmethod
    def backward(ctx, g):
        return (g.astype(ctx.extra["dtype"]),)


class ToDevice(Function):
    @staticmethod
    def forward(ctx, a, device):
        ctx.extra["src"] = Device("cuda") if xp_of(a) is not np else Device("cpu")
        return to_device(a, device)

    @staticmethod
    def backward(ctx, g):
        return (to_device(g, ctx.extra["src"]),)


# ---- reductions ---------------------------------------------------------------------------
def _norm_axes(dim, ndim):
    if dim is None:
        return tuple(range(ndim))
    if isinstance(dim, int):
        dim = (dim,)
    return tuple(d % ndim for d in dim)


def _expand_back(g, shape, axes, keepdim):
    """Reshapes a reduced gradient so it broadcasts against the input."""
    if not keepdim:
        g = g.reshape([1 if i in axes else s for i, s in enumerate(shape)])
    return g


class Sum(Function):
    @staticmethod
    def forward(ctx, a, dim, keepdim):
        axes = _norm_axes(dim, a.ndim)
        ctx.extra.update(shape=a.shape, axes=axes, keepdim=keepdim)
        return a.sum(axis=axes, keepdims=keepdim)

    @staticmethod
    def backward(ctx, g):
        shape, axes, keepdim = ctx.extra["shape"], ctx.extra["axes"], ctx.extra["keepdim"]
        g = _expand_back(g, shape, axes, keepdim)
        return xp_of(g).broadcast_to(g, shape).copy(), None, None


class Mean(Function):
    @staticmethod
    def forward(ctx, a, dim, keepdim):
        axes = _norm_axes(dim, a.ndim)
        n = 1
        for ax in axes:
            n *= a.shape[ax]
        ctx.extra.update(shape=a.shape, axes=axes, keepdim=keepdim, n=n)
        return a.mean(axis=axes, keepdims=keepdim)

    @staticmethod
    def backward(ctx, g):
        e = ctx.extra
        g = _expand_back(g, e["shape"], e["axes"], e["keepdim"]) / e["n"]
        return xp_of(g).broadcast_to(g, e["shape"]).copy(), None, None


class Var(Function):
    """Population variance (unbiased=False), as LayerNorm uses it."""

    @staticmethod
    def forward(ctx, a, dim, keepdim):
        axes = _norm_axes(dim, a.ndim)
        mean = a.mean(axis=axes, keepdims=True)
        d = a - mean
        n = 1
        for ax in axes:
            n *= a.shape[ax]
        ctx.save(d)
        ctx.extra.update(shape=a.shape, axes=axes, keepdim=keepdim, n=n)
        return (d * d).mean(axis=axes, keepdims=keepdim)

    @staticmethod
    def backward(ctx, g):
        (d,) = ctx.saved
        e = ctx.extra
        g = _expand_back(g, e["shape"], e["axes"], e["keepdim"])
        return g * (2.0 / e["n"]) * d, None, None


class Max(Function):
    """Maximum; the gradient goes to the maximal element(s), split evenly among ties."""

    @staticmethod
    def forward(ctx, a, dim, keepdim):
        axes = _norm_axes(dim, a.ndim)
        out = a.max(axis=axes, keepdims=True)
        ctx.save(a == out)
        ctx.extra.update(axes=axes, keepdim=keepdim, shape=a.shape)
        return out if keepdim else out.reshape([s for i, s in enumerate(a.shape) if i not in axes])

    @staticmethod
    def backward(ctx, g):
        (mask,) = ctx.saved
        e = ctx.extra
        g = _expand_back(g, e["shape"], e["axes"], e["keepdim"])
        count = mask.sum(axis=e["axes"], keepdims=True)
        return g * mask / count, None, None


# ---- shape ---------------------------------------------------------------------------------
class Reshape(Function):
    @staticmethod
    def forward(ctx, a, shape):
        ctx.extra["shape"] = a.shape
        return a.reshape(shape)

    @staticmethod
    def backward(ctx, g):
        return g.reshape(ctx.extra["shape"]), None


class Permute(Function):
    @staticmethod
    def forward(ctx, a, dims):
        ctx.extra["inv"] = tuple(np.argsort(dims))
        return a.transpose(dims)

    @staticmethod
    def backward(ctx, g):
        return g.transpose(ctx.extra["inv"]), None


class Expand(Function):
    @staticmethod
    def forward(ctx, a, shape):
        ctx.extra["shape"] = a.shape
        shape = tuple(a.shape[i - (len(shape) - a.ndim)] if s == -1 else s for i, s in enumerate(shape))
        return xp_of(a).broadcast_to(a, shape)

    @staticmethod
    def backward(ctx, g):
        return unbroadcast(g, ctx.extra["shape"]), None


class Contiguous(Function):
    @staticmethod
    def forward(ctx, a):
        return xp_of(a).ascontiguousarray(a)

    @staticmethod
    def backward(ctx, g):
        return (g,)


def _index_arrays(idx, xp):
    """Moves Tensor / array indices to the right device."""
    def conv(i):
        if isinstance(i, Tensor):
            return i.data
        if isinstance(i, (list, np.ndarray)) and xp is not np:
            return xp.asarray(i)
        return i

    return tuple(conv(i) for i in idx) if isinstance(idx, tuple) else conv(idx)


def _has_advanced(idx):
    items = idx if isinstance(idx, tuple) else (idx,)
    return any(hasattr(i, "shape") and getattr(i, "ndim", 0) > 0 for i in items)


class GetItem(Function):
    @staticmethod
    def forward(ctx, a, idx):
        idx = _index_arrays(idx, xp_of(a))
        ctx.extra.update(shape=a.shape, dtype=a.dtype, idx=idx)
        return a[idx]

    @staticmethod
    def backward(ctx, g):
        e = ctx.extra
        xp = xp_of(g)
        out = xp.zeros(e["shape"], dtype=g.dtype)
        if _has_advanced(e["idx"]):
            # Repeated indices must add up: scatter-add, not assignment.
            if xp is np:
                np.add.at(out, e["idx"], g)
            else:
                import cupyx

                cupyx.scatter_add(out, e["idx"], g)
        else:
            out[e["idx"]] = g
        return out, None


class Cat(Function):
    @staticmethod
    def forward(ctx, *arrays, dim=0):
        ctx.extra["sizes"] = [a.shape[dim] for a in arrays]
        ctx.extra["dim"] = dim
        return xp_of(arrays[0]).concatenate(arrays, axis=dim)

    @staticmethod
    def backward(ctx, g):
        dim, sizes = ctx.extra["dim"], ctx.extra["sizes"]
        cuts = np.cumsum(sizes)[:-1].tolist()
        return tuple(xp_of(g).split(g, cuts, axis=dim))


class MaskedFill(Function):
    @staticmethod
    def forward(ctx, a, mask, value):
        xp = xp_of(a)
        mask = xp.broadcast_to(mask, a.shape)
        ctx.save(mask)
        return xp.where(mask, xp.asarray(value, dtype=a.dtype), a)

    @staticmethod
    def backward(ctx, g):
        (mask,) = ctx.saved
        return xp_of(g).where(mask, 0, g).astype(g.dtype), None, None


class Where(Function):
    @staticmethod
    def forward(ctx, cond, a, b):
        ctx.save(cond)
        ctx.extra["shapes"] = (_shape(a), _shape(b))
        return xp_of(cond).where(cond, a, b)

    @staticmethod
    def backward(ctx, g):
        (cond,) = ctx.saved
        xp = xp_of(g)
        sa, sb = ctx.extra["shapes"]
        ga = unbroadcast(xp.where(cond, g, 0).astype(g.dtype), sa) if ctx.needs[1] else None
        gb = unbroadcast(xp.where(cond, 0, g).astype(g.dtype), sb) if ctx.needs[2] else None
        return None, ga, gb


# ---- matrix products --------------------------------------------------------------------------
class MatMul(Function):
    """Batched matrix product with NumPy broadcasting over the batch dimensions (both inputs >= 2-D)."""

    @staticmethod
    def forward(ctx, a, b):
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("matmul needs inputs with at least 2 dimensions")
        ctx.save(a if ctx.needs[1] else None, b if ctx.needs[0] else None)
        ctx.extra["shapes"] = (a.shape, b.shape)
        return a @ b

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved
        sa, sb = ctx.extra["shapes"]
        xp = xp_of(g)
        ga = unbroadcast(g @ xp.swapaxes(b, -1, -2), sa) if ctx.needs[0] else None
        gb = unbroadcast(xp.swapaxes(a, -1, -2) @ g, sb) if ctx.needs[1] else None
        return ga, gb


class Linear(Function):
    """y = x W^T + b over the last dimension, as one GEMM on the flattened batch;
    the backward pass is two GEMMs (dx = g W, dW = g^T x) and a column sum."""

    @staticmethod
    def forward(ctx, x, w, b=None):
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        y = x2 @ w.T
        if b is not None:
            y += b
        ctx.save(x2 if ctx.needs[1] else None, w if ctx.needs[0] else None)
        ctx.extra.update(lead=lead, has_b=b is not None)
        return y.reshape(*lead, w.shape[0])

    @staticmethod
    def backward(ctx, g):
        x2, w = ctx.saved
        e = ctx.extra
        g2 = g.reshape(-1, g.shape[-1])
        gx = (g2 @ w).reshape(*e["lead"], w.shape[1]) if ctx.needs[0] else None
        gw = g2.T @ x2 if ctx.needs[1] else None
        gb = g2.sum(axis=0, dtype=np.float32 if g2.dtype == np.float16 else None) if e["has_b"] and ctx.needs[2] else None
        return gx, gw, gb


# ---- wrappers (the functional API) ------------------------------------------------------------
def add(a, b): return Add.apply(a, b)
def sub(a, b): return Sub.apply(a, b)
def mul(a, b): return Mul.apply(a, b)
def div(a, b): return Div.apply(a, b)
def neg(a): return Neg.apply(a)
def pow(a, p): return Pow.apply(a, p)  # noqa: A001 - mirrors torch.pow
def exp(a): return Exp.apply(a)
def log(a): return Log.apply(a)
def sqrt(a): return Sqrt.apply(a)
def rsqrt(a): return div(1.0, sqrt(a))
def tanh(a): return Tanh.apply(a)
def sigmoid(a): return Sigmoid.apply(a)
def relu(a): return Relu.apply(a)
def abs(a): return Abs.apply(a)  # noqa: A001
def sum(a, dim=None, keepdim=False): return Sum.apply(a, dim, keepdim)  # noqa: A001
def mean(a, dim=None, keepdim=False): return Mean.apply(a, dim, keepdim)
def var(a, dim=None, keepdim=False): return Var.apply(a, dim, keepdim)
def max(a, dim=None, keepdim=False): return Max.apply(a, dim, keepdim)  # noqa: A001
def matmul(a, b): return MatMul.apply(a, b)
def contiguous(a): return Contiguous.apply(a)
def where(cond, a, b): return Where.apply(_arr(cond), a, b)
def masked_fill(a, mask, value): return MaskedFill.apply(a, _arr(mask), value)


def linear(x, weight, bias=None):
    return Linear.apply(x, weight, bias)


def reshape(a, shape):
    return Reshape.apply(a, tuple(shape))


def flatten(a, start=0, end=-1):
    shape = a.shape
    end = end % len(shape)
    return reshape(a, shape[:start] + (math.prod(shape[start:end + 1]),) + shape[end + 1:])


def permute(a, dims):
    return Permute.apply(a, tuple(d % a.ndim for d in dims))


def transpose(a, d0, d1):
    dims = list(range(a.ndim))
    dims[d0], dims[d1] = dims[d1], dims[d0]
    return Permute.apply(a, tuple(dims))


def unsqueeze(a, dim):
    dim = dim % (a.ndim + 1)
    return reshape(a, a.shape[:dim] + (1,) + a.shape[dim:])


def squeeze(a, dim=None):
    if dim is None:
        return reshape(a, tuple(s for s in a.shape if s != 1))
    dim = dim % a.ndim
    if a.shape[dim] != 1:
        return a
    return reshape(a, a.shape[:dim] + a.shape[dim + 1:])


def expand(a, shape):
    return Expand.apply(a, tuple(shape))


def getitem(a, idx):
    return GetItem.apply(a, idx)


def cat(tensors, dim=0):
    return Cat.apply(*tensors, dim=dim)


def stack(tensors, dim=0):
    return cat([unsqueeze(t, dim) for t in tensors], dim=dim)


def split(a, size, dim=0):
    """Pieces of `size` along `dim` (or the given list of sizes), each a slice of `a`."""
    n = a.shape[dim]
    sizes = [size] * (n // size) + ([n % size] if n % size else []) if isinstance(size, int) else list(size)
    out, start = [], 0
    for s in sizes:
        idx = [slice(None)] * a.ndim
        idx[dim] = slice(start, start + s)
        out.append(getitem(a, tuple(idx)))
        start += s
    return out


# ---- neural-network operations (fused kernels) ----------------------------------------------------
def softmax(x, dim=-1):
    from .kernels import softmax as k

    return k.Softmax.apply(x, dim=dim, log=False)


def log_softmax(x, dim=-1):
    from .kernels import softmax as k

    return k.Softmax.apply(x, dim=dim, log=True)


def cross_entropy(logits, targets, ignore_index=-100, reduction="mean"):
    """Mean negative log-likelihood of `targets` under softmax(`logits`), over the last dimension."""
    from .kernels import cross_entropy as k

    return k.CrossEntropy.apply(logits, _arr(targets), ignore_index=ignore_index, reduction=reduction)


def layer_norm(x, weight=None, bias=None, eps=1e-5):
    from .kernels import layernorm as k

    return k.LayerNorm.apply(x, weight, bias, eps=eps)


def gelu(x, approximate="none"):
    from .kernels import activations as k

    return k.GELU.apply(x, approximate=approximate)


def bias_gelu(x, bias):
    """gelu(x + bias) in one kernel (the MLP's first layer)."""
    from .kernels import activations as k

    return k.BiasGELU.apply(x, bias)


def dropout(x, p=0.5, training=True):
    if not training or p == 0.0:
        return x
    from .kernels import dropout as k

    return k.Dropout.apply(x, p=p)


def embedding(indices, weight):
    from .kernels import embedding as k

    return k.Embedding.apply(_arr(indices), weight)


def scaled_dot_product_attention(q, k, v, causal=True, dropout_p=0.0, scale=None, impl="auto"):
    """softmax(q k^T * scale + causal mask) v, for q, k, v of shape (B, H, T, D)."""
    from .kernels import attention as a

    return a.attention(q, k, v, causal=causal, dropout_p=dropout_p, scale=scale, impl=impl)


def self_attention_qkv(qkv, n_head, causal=True, dropout_p=0.0, rope_tables=None, impl="auto"):
    """Multi-head self-attention from a fused (B, T, 3C) q|k|v projection; returns (B, T, C)."""
    from .kernels import attention as a

    cos, sin = rope_tables if rope_tables is not None else (None, None)
    return a.SelfAttentionQKV.apply(qkv, _arr(cos), _arr(sin), n_head=n_head, causal=causal, dropout_p=dropout_p,
                                    impl=impl)


def rope(x, cos, sin):
    """Rotary position embedding on interleaved pairs (x[2i], x[2i+1]); x is (B, H, T, D)."""
    from .kernels import rope as r

    return r.RoPE.apply(x, _arr(cos), _arr(sin))
