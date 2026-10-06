"""
Random numbers.

A single global generator: `manual_seed(s)` fixes everything random in Anvil
(parameter initialisation and dropout). Dropout does not draw a mask from a
stateful stream; each call takes a fresh 64-bit key from `next_key()` and the
kernel derives every element's random number from (key, element index). The
backward pass regenerates the same mask from the key, so masks are never
stored, and the CPU and GPU produce bit-identical masks.

`get_state` / `set_state` capture and restore the generator; gradient
checkpointing uses them to replay the same dropout masks when it recomputes a
segment.
"""

from __future__ import annotations

import numpy as np

_state = {"seed": 0, "counter": 0}
_rng = np.random.default_rng(0)


def manual_seed(seed: int):
    global _rng
    _state["seed"] = int(seed) & 0xFFFFFFFFFFFFFFFF
    _state["counter"] = 0
    _rng = np.random.default_rng(seed)


def next_key() -> int:
    """A fresh 63-bit key for a counter-based random kernel."""
    _state["counter"] += 1
    x = (_state["seed"] * 0x9E3779B97F4A7C15 + _state["counter"] * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 29
    return x & 0x7FFFFFFFFFFFFFFF


def generator() -> np.random.Generator:
    """The NumPy generator used for parameter initialisation (on the host, then moved)."""
    return _rng


def get_state():
    return dict(_state), _rng.bit_generator.state


def set_state(state):
    s, bitgen = state
    _state.update(s)
    _rng.bit_generator.state = bitgen
