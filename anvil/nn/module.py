"""
Module: a container of parameters, buffers and sub-modules (the torch.nn.Module idea).

Attributes that are Parameters or Modules are registered automatically on
assignment, in order. Tied parameters (one Parameter assigned in two places)
are yielded once by `parameters()`.

`flatten_parameters()` moves every parameter into one contiguous buffer and
every gradient into another; each parameter's data and gradient become views
into them. Backward then accumulates straight into the flat gradient buffer,
and the optimizer updates the whole model with a single kernel.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from ..backend import Device, to_device
from ..tensor import Tensor


class Parameter(Tensor):
    """A tensor that is a trainable parameter of a Module (requires_grad=True)."""

    __slots__ = ("_flat", "_flat_range")

    def __init__(self, data, requires_grad=True):
        super().__init__(data, requires_grad=requires_grad)
        self._flat = None          # the FlatParameters holding it, once flattened
        self._flat_range = None

    def __repr__(self):
        return "Parameter containing:\n" + super().__repr__()


class Module:
    def __init__(self):
        object.__setattr__(self, "_params", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "training", True)

    # ---- registration ----------------------------------------------------------------------------
    def __setattr__(self, name, value):
        if "_params" not in self.__dict__:
            raise RuntimeError("call Module.__init__() before assigning attributes")
        for d in (self._params, self._modules, self._buffers):
            d.pop(name, None)
        if isinstance(value, Parameter):
            self._params[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def register_buffer(self, name, tensor):
        """A non-trainable tensor that moves with the module (e.g. RoPE tables)."""
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    # ---- traversal ---------------------------------------------------------------------------------
    def named_modules(self, prefix=""):
        yield prefix, self
        for name, m in self._modules.items():
            yield from m.named_modules(f"{prefix}.{name}" if prefix else name)

    def modules(self):
        return (m for _, m in self.named_modules())

    def children(self):
        return iter(self._modules.values())

    def named_parameters(self, prefix="", remove_duplicate=True):
        seen = set()
        for mname, m in self.named_modules(prefix):
            for pname, p in m._params.items():
                if remove_duplicate:
                    if id(p) in seen:
                        continue
                    seen.add(id(p))
                yield (f"{mname}.{pname}" if mname else pname), p

    def parameters(self):
        return (p for _, p in self.named_parameters())

    def named_buffers(self):
        for mname, m in self.named_modules():
            for bname, b in m._buffers.items():
                yield (f"{mname}.{bname}" if mname else bname), b

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    # ---- modes and placement ---------------------------------------------------------------------
    def train(self, mode=True):
        for m in self.modules():
            object.__setattr__(m, "training", mode)
        return self

    def eval(self):
        return self.train(False)

    def to(self, device=None, dtype=None):
        """Moves (and/or converts) parameters and buffers in place; returns self."""
        dev = Device(device) if device is not None else None
        for t in list(self.parameters()) + [b for _, b in self.named_buffers()]:
            if dev is not None:
                t.data = to_device(t.data, dev)
            if dtype is not None and np.issubdtype(t.dtype, np.floating):
                t.data = t.data.astype(dtype)
            if t._grad is not None:
                t._grad = None
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")

    def zero_grad(self):
        flat = self.__dict__.get("_flat")
        if flat is not None:
            flat.zero_grad()   # one memset; the gradient views stay attached
            return
        for p in self.parameters():
            p._grad = None

    def flatten_parameters(self, order=None):
        """Puts all parameters (and their gradients) into flat buffers; returns the FlatParameters.

        `order`, a list of parameters, sets the layout (the optimizer puts the ones with
        weight decay first). Call this after moving the module to its device.
        """
        from .flat import FlatParameters

        flat = FlatParameters(list(order) if order is not None else list(self.parameters()))
        object.__setattr__(self, "_flat", flat)
        return flat

    # ---- state ---------------------------------------------------------------------------------------
    def state_dict(self):
        """name -> NumPy array, for every parameter (tied parameters under each name)."""
        return OrderedDict((name, p.numpy().copy()) for name, p in self.named_parameters(remove_duplicate=False))

    def load_state_dict(self, sd, strict=True):
        params = dict(self.named_parameters(remove_duplicate=False))
        missing = [k for k in params if k not in sd]
        unexpected = [k for k in sd if k not in params]
        if strict and (missing or unexpected):
            raise KeyError(f"state_dict mismatch: missing {missing}, unexpected {unexpected}")
        for name, p in params.items():
            if name not in sd:
                continue
            value = np.asarray(sd[name])
            if tuple(value.shape) != p.shape:
                raise ValueError(f"{name}: shape {tuple(value.shape)} does not match {p.shape}")
            # Write into the existing array, so flat-buffer views stay valid.
            p.data[...] = to_device(value.astype(p.dtype), p.device)
            if getattr(p, "_flat", None) is not None:
                p._flat.invalidate_shadow()
        return self

    # ---- calling -------------------------------------------------------------------------------------
    def forward(self, *args, **kwargs):  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def extra_repr(self):
        return ""

    def __repr__(self):
        lines = [f"{type(self).__name__}({self.extra_repr()}"]
        for name, m in self._modules.items():
            sub = repr(m).replace("\n", "\n  ")
            lines.append(f"  ({name}): {sub}")
        return lines[0] + ")" if len(lines) == 1 else "\n".join(lines) + "\n)"


class ModuleList(Module):
    def __init__(self, modules=()):
        super().__init__()
        for m in modules:
            self.append(m)

    def append(self, m):
        setattr(self, str(len(self._modules)), m)
        return self

    def __iter__(self):
        return iter(self._modules.values())

    def __len__(self):
        return len(self._modules)

    def __getitem__(self, i):
        return list(self._modules.values())[i]


class Sequential(ModuleList):
    def forward(self, x):
        for m in self:
            x = m(x)
        return x
