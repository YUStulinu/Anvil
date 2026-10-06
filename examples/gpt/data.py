"""Kindling's token data: a long run of uint16 token ids on disk, read through memmap."""

from __future__ import annotations

import json
import os

import numpy as np

import anvil


class TokenData:
    def __init__(self, data_dir, split):
        self.tokens = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")

    def __len__(self):
        return len(self.tokens)

    def offsets(self, batch_size, block_size, rng):
        return rng.integers(0, len(self.tokens) - block_size - 1, batch_size)

    def batch_at(self, ix, block_size, device):
        """Windows starting at offsets `ix`; the target is the input shifted by one token."""
        x = np.stack([self.tokens[i:i + block_size] for i in ix]).astype(np.int64)
        y = np.stack([self.tokens[i + 1:i + 1 + block_size] for i in ix]).astype(np.int64)
        return anvil.tensor(x, device=device), anvil.tensor(y, device=device)

    def batch(self, batch_size, block_size, device, rng):
        return self.batch_at(self.offsets(batch_size, block_size, rng), block_size, device)


def load_meta(data_dir):
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def default_data_dir():
    """Kindling's data directory, next to this repository by default (override with KINDLING_DATA)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.environ.get("KINDLING_DATA", os.path.normpath(os.path.join(here, "..", "..", "..", "Kindling", "data")))
