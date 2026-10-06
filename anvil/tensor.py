"""
The Tensor: an n-dimensional array on a device, plus what autograd needs.

    data           the array (numpy.ndarray on the CPU, cupy.ndarray on the GPU)
    requires_grad  whether gradients should flow to it
    grad           the accumulated gradient (a Tensor), for leaves
    _node          the graph node that produced it (None for leaves)

Operations are defined in anvil.functional as `Function`s; the methods and
operators here are thin wrappers around them.
"""

from __future__ import annotations

import numpy as np

from . import autograd
from .backend import CPU, Device, device_of, to_device, xp_of

float16 = np.float16
float32 = np.float32
float64 = np.float64
int32 = np.int32
int64 = np.int64
bool_ = np.bool_
uint8 = np.uint8

_default_dtype = np.float32


def set_default_dtype(dtype):
    global _default_dtype
    _default_dtype = np.dtype(dtype).type


def get_default_dtype():
    return _default_dtype


class Tensor:
    __slots__ = ("data", "requires_grad", "_grad", "_node", "_name", "__weakref__")
    __array_priority__ = 1000  # so numpy scalars defer to Tensor operators

    def __init__(self, data, dtype=None, device=None, requires_grad=False):
        if isinstance(data, Tensor):
            data = data.data
        from_python = not hasattr(data, "dtype")  # lists and scalars: float64 becomes the default dtype
        dev = Device(device) if device is not None else device_of(data)
        data = to_device(data, dev)
        if dtype is not None:
            data = data.astype(dtype, copy=False)
        elif from_python and data.dtype == np.float64:
            data = data.astype(_default_dtype)
        self.data = data
        self.requires_grad = bool(requires_grad)
        self._grad = None
        self._node = None
        self._name = None

    @classmethod
    def _wrap(cls, array):
        """A Tensor around an existing array, without copies or checks (internal)."""
        t = cls.__new__(cls)
        t.data = array
        t.requires_grad = False
        t._grad = None
        t._node = None
        t._name = None
        return t

    # ---- basic properties -------------------------------------------------------------
    @property
    def shape(self):
        return tuple(self.data.shape)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def device(self) -> Device:
        return device_of(self.data)

    @property
    def xp(self):
        return xp_of(self.data)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def numel(self):
        return int(self.data.size)

    def __len__(self):
        return self.shape[0]

    @property
    def is_leaf(self):
        return self._node is None

    # ---- gradients ----------------------------------------------------------------------
    @property
    def grad(self):
        return None if self._grad is None else Tensor._wrap(self._grad)

    @grad.setter
    def grad(self, value):
        self._grad = None if value is None else (value.data if isinstance(value, Tensor) else value)

    def _accumulate(self, g):
        """Adds g into this leaf's gradient - in place, so a gradient that is a view into
        a flat buffer (see nn.Module.flatten_parameters) keeps writing into the buffer."""
        if g.shape != self.data.shape:
            g = xp_of(g).broadcast_to(g, self.data.shape)
        if self._grad is None:
            self._grad = g.astype(self.data.dtype)    # always a fresh array
        else:
            self._grad += g                           # converts e.g. fp16 -> fp32 inside the add kernel

    def zero_grad(self):
        self._grad = None

    def backward(self, grad=None, retain_graph=False):
        """Computes the gradient of this tensor with respect to every leaf that requires one."""
        if not self.requires_grad:
            raise RuntimeError("backward() on a tensor that does not require grad")
        if grad is None:
            if self.numel() != 1:
                raise RuntimeError("backward() without a gradient argument needs a scalar output")
            g = self.xp.ones_like(self.data)
        else:
            g = grad.data if isinstance(grad, Tensor) else self.xp.asarray(grad, dtype=self.dtype)
        autograd.run_backward(self, g, retain_graph=retain_graph)

    def detach(self):
        """The same data, cut from the graph."""
        return Tensor._wrap(self.data)

    def requires_grad_(self, flag=True):
        self.requires_grad = bool(flag)
        return self

    # ---- conversion ---------------------------------------------------------------------------
    def numpy(self):
        return np.asarray(to_device(self.data, CPU))

    def item(self):
        return self.numpy().item()

    def tolist(self):
        return self.numpy().tolist()

    def to(self, device=None, dtype=None):
        out = self
        if device is not None and Device(device) != self.device:
            from .functional import ToDevice

            out = ToDevice.apply(out, device=Device(device))
        if dtype is not None and np.dtype(dtype) != out.dtype:
            out = out.astype(dtype)
        return out

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")

    def astype(self, dtype):
        from .functional import Cast

        if np.dtype(dtype) == self.dtype:
            return self
        return Cast.apply(self, dtype=np.dtype(dtype))

    def float(self):
        return self.astype(float32)

    def half(self):
        return self.astype(float16)

    def long(self):
        return self.astype(int64)

    def __repr__(self):
        grad = ", requires_grad=True" if self.requires_grad else ""
        dev = "" if self.device == CPU else f", device='{self.device}'"
        return f"tensor({np.array2string(self.numpy(), precision=4, threshold=20)}, dtype={self.dtype}{dev}{grad})"

    def __array__(self, dtype=None, copy=None):
        a = self.numpy()
        return a.astype(dtype) if dtype is not None else a

    def __hash__(self):
        return id(self)

    def __bool__(self):
        if self.numel() != 1:
            raise RuntimeError("the truth value of a tensor with more than one element is ambiguous")
        return bool(self.item())

    # ---- operators (defined in functional) -------------------------------------------------
    def __add__(self, o): return _F().add(self, o)
    def __radd__(self, o): return _F().add(o, self)
    def __sub__(self, o): return _F().sub(self, o)
    def __rsub__(self, o): return _F().sub(o, self)
    def __mul__(self, o): return _F().mul(self, o)
    def __rmul__(self, o): return _F().mul(o, self)
    def __truediv__(self, o): return _F().div(self, o)
    def __rtruediv__(self, o): return _F().div(o, self)
    def __neg__(self): return _F().neg(self)
    def __pow__(self, p): return _F().pow(self, p)
    def __matmul__(self, o): return _F().matmul(self, o)
    def __rmatmul__(self, o): return _F().matmul(o, self)
    def __getitem__(self, idx): return _F().getitem(self, idx)

    # Comparisons give boolean tensors, outside the graph.
    def __lt__(self, o): return Tensor._wrap(self.data < _raw(o))
    def __le__(self, o): return Tensor._wrap(self.data <= _raw(o))
    def __gt__(self, o): return Tensor._wrap(self.data > _raw(o))
    def __ge__(self, o): return Tensor._wrap(self.data >= _raw(o))
    def eq(self, o): return Tensor._wrap(self.data == _raw(o))
    def ne(self, o): return Tensor._wrap(self.data != _raw(o))

    def sum(self, dim=None, keepdim=False): return _F().sum(self, dim, keepdim)
    def mean(self, dim=None, keepdim=False): return _F().mean(self, dim, keepdim)
    def var(self, dim=None, keepdim=False): return _F().var(self, dim, keepdim)
    def max(self, dim=None, keepdim=False): return _F().max(self, dim, keepdim)
    def exp(self): return _F().exp(self)
    def log(self): return _F().log(self)
    def sqrt(self): return _F().sqrt(self)
    def rsqrt(self): return _F().rsqrt(self)
    def tanh(self): return _F().tanh(self)
    def sigmoid(self): return _F().sigmoid(self)
    def relu(self): return _F().relu(self)
    def abs(self): return _F().abs(self)
    def reshape(self, *shape): return _F().reshape(self, _shape_arg(shape))
    def view(self, *shape): return _F().reshape(self, _shape_arg(shape))
    def flatten(self, start=0, end=-1): return _F().flatten(self, start, end)
    def transpose(self, a, b): return _F().transpose(self, a, b)
    def permute(self, *dims): return _F().permute(self, _shape_arg(dims))
    def unsqueeze(self, dim): return _F().unsqueeze(self, dim)
    def squeeze(self, dim=None): return _F().squeeze(self, dim)
    def expand(self, *shape): return _F().expand(self, _shape_arg(shape))
    def split(self, size, dim=0): return _F().split(self, size, dim)
    def masked_fill(self, mask, value): return _F().masked_fill(self, mask, value)
    def softmax(self, dim=-1): return _F().softmax(self, dim)
    def log_softmax(self, dim=-1): return _F().log_softmax(self, dim)
    def contiguous(self): return _F().contiguous(self)
    def argmax(self, dim=None): return Tensor._wrap(self.data.argmax(axis=dim))

    @property
    def T(self):
        return _F().transpose(self, -2, -1)


def _F():
    from . import functional

    return functional


def _raw(x):
    return x.data if isinstance(x, Tensor) else x


def _shape_arg(shape):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(shape[0])
    return tuple(shape)


# ---- creation ------------------------------------------------------------------------------------
def _xp(device):
    return Device(device if device is not None else "cpu").xp


def tensor(data, dtype=None, device=None, requires_grad=False) -> Tensor:
    return Tensor(data, dtype=dtype, device=device, requires_grad=requires_grad)


def zeros(*shape, dtype=None, device=None, requires_grad=False) -> Tensor:
    t = Tensor._wrap(_xp(device).zeros(_shape_arg(shape), dtype=dtype or _default_dtype))
    return t.requires_grad_(requires_grad)


def ones(*shape, dtype=None, device=None, requires_grad=False) -> Tensor:
    t = Tensor._wrap(_xp(device).ones(_shape_arg(shape), dtype=dtype or _default_dtype))
    return t.requires_grad_(requires_grad)


def full(shape, value, dtype=None, device=None, requires_grad=False) -> Tensor:
    t = Tensor._wrap(_xp(device).full(_shape_arg((shape,)), value, dtype=dtype or _default_dtype))
    return t.requires_grad_(requires_grad)


def empty(*shape, dtype=None, device=None) -> Tensor:
    return Tensor._wrap(_xp(device).empty(_shape_arg(shape), dtype=dtype or _default_dtype))


def arange(start, stop=None, step=1, dtype=None, device=None) -> Tensor:
    if stop is None:
        start, stop = 0, start
    return Tensor._wrap(_xp(device).arange(start, stop, step, dtype=dtype or np.int64))


def zeros_like(t: Tensor, dtype=None) -> Tensor:
    return Tensor._wrap(t.xp.zeros_like(t.data, dtype=dtype))


def ones_like(t: Tensor, dtype=None) -> Tensor:
    return Tensor._wrap(t.xp.ones_like(t.data, dtype=dtype))


def from_numpy(a, device=None) -> Tensor:
    return Tensor(a, device=device)
