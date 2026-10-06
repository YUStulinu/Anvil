"""The layers: Linear, Embedding, LayerNorm, Dropout, GELU."""

from __future__ import annotations

import numpy as np

from .. import amp
from .. import functional as F
from ..tensor import get_default_dtype
from . import init
from .module import Module, Parameter


def _param(*shape, device=None):
    from ..backend import Device

    xp = Device(device or "cpu").xp
    return Parameter(xp.zeros(shape, dtype=get_default_dtype()))


class Linear(Module):
    """y = x W^T + b. Under autocast the product runs in fp16 (tensor cores)."""

    def __init__(self, in_features, out_features, bias=True, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = _param(out_features, in_features, device=device)
        init.kaiming_uniform_linear_(self.weight)
        self.bias = _param(out_features, device=device) if bias else None
        if bias:
            bound = 1.0 / np.sqrt(in_features)
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x, w, b = amp.maybe_cast(x, self.weight, self.bias)
        return F.linear(x, w, b)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class Embedding(Module):
    def __init__(self, num_embeddings, dim, device=None):
        super().__init__()
        self.num_embeddings, self.dim = num_embeddings, dim
        self.weight = _param(num_embeddings, dim, device=device)
        init.normal_(self.weight)

    def forward(self, idx):
        return F.embedding(idx, self.weight)

    def extra_repr(self):
        return f"{self.num_embeddings}, {self.dim}"


class LayerNorm(Module):
    """Normalises the last dimension. Under autocast the output is produced directly in
    fp16 - its consumer is a matrix product that would cast it anyway."""

    def __init__(self, dim, eps=1e-5, bias=True, device=None):
        super().__init__()
        self.dim, self.eps = dim, eps
        self.weight = _param(dim, device=device)
        init.ones_(self.weight)
        self.bias = _param(dim, device=device) if bias else None

    def forward(self, x):
        from ..kernels.layernorm import LayerNorm as LN

        return LN.apply(x, self.weight, self.bias, eps=self.eps, out_dtype=amp.autocast_dtype())

    def extra_repr(self):
        return f"{self.dim}, eps={self.eps}"


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, self.p, self.training)

    def extra_repr(self):
        return f"p={self.p}"


class GELU(Module):
    def __init__(self, approximate="none"):
        super().__init__()
        self.approximate = approximate

    def forward(self, x):
        return F.gelu(x, self.approximate)
