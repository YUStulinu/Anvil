"""Saving and loading: state dicts as .npz archives (portable, no pickle)."""

from __future__ import annotations

import json

import numpy as np


def save(state: dict, path):
    """Saves a flat dict of arrays (and JSON-serialisable values under '__meta__')."""
    arrays = {k: np.asarray(v) for k, v in state.items() if not k.startswith("__")}
    meta = {k: v for k, v in state.items() if k.startswith("__")}
    np.savez(path, __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files if k != "__meta__"}
        if "__meta__" in z.files:
            out.update(json.loads(bytes(z["__meta__"]).decode()))
    return out
