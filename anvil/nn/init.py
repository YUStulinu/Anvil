"""Parameter initialisation, drawn on the host from anvil.random's generator (so a seed
gives the same model on the CPU and on the GPU) and copied into the tensor in place."""

from __future__ import annotations

import math

import numpy as np

from .. import random as arandom
from ..backend import to_device


def _fill(t, values):
    t.data[...] = to_device(np.asarray(values, dtype=t.dtype), t.device)
    return t


def normal_(t, mean=0.0, std=1.0):
    return _fill(t, arandom.generator().normal(mean, std, size=t.shape))


def uniform_(t, a=0.0, b=1.0):
    return _fill(t, arandom.generator().uniform(a, b, size=t.shape))


def zeros_(t):
    t.data.fill(0)
    return t


def ones_(t):
    t.data.fill(1)
    return t


def kaiming_uniform_linear_(weight):
    """torch.nn.Linear's default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = 1.0 / math.sqrt(weight.shape[1])
    return uniform_(weight, -bound, bound)
