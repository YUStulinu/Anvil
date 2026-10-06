"""
Anvil: a deep-learning framework written from scratch.

Tensors on the CPU (NumPy) or the GPU (CuPy), reverse-mode autograd, fused
CUDA kernels for the Transformer operations, mixed precision with loss scaling,
gradient checkpointing, and AdamW over flat parameter buffers.
"""

from . import amp, functional, nn, optim
from . import random
from .autograd import enable_grad, is_grad_enabled, no_grad
from .backend import Device, cuda_available, synchronize
from .checkpoint import checkpoint
from .random import manual_seed
from .serialization import load, save
from .tensor import (
    Tensor,
    arange,
    bool_,
    empty,
    float16,
    float32,
    float64,
    from_numpy,
    full,
    get_default_dtype,
    int32,
    int64,
    ones,
    ones_like,
    set_default_dtype,
    tensor,
    uint8,
    zeros,
    zeros_like,
)

__version__ = "0.1.0"

__all__ = [
    "Tensor", "tensor", "zeros", "ones", "full", "empty", "arange", "zeros_like", "ones_like", "from_numpy",
    "float16", "float32", "float64", "int32", "int64", "bool_", "uint8", "set_default_dtype",
    "get_default_dtype", "no_grad", "enable_grad", "is_grad_enabled", "Device", "cuda_available",
    "synchronize", "manual_seed", "checkpoint", "save", "load", "amp", "functional", "nn", "optim", "random",
]
