"""
Devices and array libraries.

A tensor lives on a device: "cpu" (NumPy arrays) or "cuda" (CuPy arrays). Most
of Anvil is written once against the common NumPy/CuPy API and runs on both;
the CUDA kernels in anvil/kernels have a NumPy twin that is both the CPU
implementation and the reference the tests compare the kernel against.

CuPy is optional: without it (or without a GPU) everything runs on the CPU.
Setting ANVIL_DISABLE_CUDA=1 forces the CPU path even when a GPU is present.
"""

from __future__ import annotations

import os

import numpy as np

try:  # pragma: no cover - depends on the machine
    if os.environ.get("ANVIL_DISABLE_CUDA", "") not in ("", "0"):
        raise ImportError("CUDA disabled by ANVIL_DISABLE_CUDA")
    import cupy as cp

    try:
        _CUDA = cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        _CUDA = False
except Exception:  # pragma: no cover
    cp = None
    _CUDA = False


def cuda_available() -> bool:
    return _CUDA


class Device:
    """A place where tensors live: Device("cpu") or Device("cuda")."""

    __slots__ = ("type",)

    def __init__(self, name: str | "Device" = "cpu"):
        if isinstance(name, Device):
            name = name.type
        name = str(name)
        if name.startswith("cuda"):
            if not _CUDA:
                raise RuntimeError("CUDA is not available (install cupy and use an NVIDIA GPU), use device='cpu'")
            name = "cuda"
        elif name != "cpu":
            raise ValueError(f"unknown device {name!r} (use 'cpu' or 'cuda')")
        self.type = name

    @property
    def xp(self):
        """The array module for this device: numpy or cupy."""
        return cp if self.type == "cuda" else np

    def __eq__(self, other):
        return isinstance(other, Device) and other.type == self.type

    def __hash__(self):
        return hash(self.type)

    def __repr__(self):
        return f"device('{self.type}')"

    def __str__(self):
        return self.type


CPU = Device("cpu")


def device_of(array) -> Device:
    if cp is not None and isinstance(array, cp.ndarray):
        return Device("cuda")
    return CPU


def xp_of(array):
    """numpy or cupy, whichever owns `array`."""
    if cp is not None and isinstance(array, cp.ndarray):
        return cp
    return np


def to_device(array, device: Device):
    """Moves an array between host and GPU (no copy if it is already there)."""
    if device.type == "cuda":
        if isinstance(array, cp.ndarray):
            return array
        return cp.asarray(array)
    if cp is not None and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


def synchronize():
    """Waits for queued GPU work (for timing)."""
    if _CUDA:
        cp.cuda.get_current_stream().synchronize()
