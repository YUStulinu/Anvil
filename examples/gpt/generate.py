"""
Generate text with a GPT trained on Anvil, using Kindling's tokenizer.

    python examples/gpt/generate.py --ckpt runs/anvil_base/best.npz --prompt "A fost odată ca niciodată"

The model sees at most block_size tokens; each new token is predicted from the
last block_size tokens (recomputed every step - simple, and fast enough for a
14M-parameter model on a GPU).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import anvil  # noqa: E402
from anvil.amp import autocast  # noqa: E402
from data import default_data_dir  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402


def load_tokenizer(kindling_dir):
    """Kindling's BPE tokenizer (pure Python), loaded straight from its source file."""
    path = os.path.join(kindling_dir, "tinyllm", "tokenizer.py")
    spec = importlib.util.spec_from_file_location("kindling_tokenizer", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BPETokenizer.load(os.path.join(kindling_dir, "data", "tokenizer.json"))


def sample(logits, temperature, top_k, rng):
    if temperature == 0:
        return int(np.argmax(logits))
    logits = logits.astype(np.float64) / temperature
    if top_k:
        cut = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < cut, -np.inf, logits)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return int(rng.choice(len(p), p=p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="runs/anvil_base/best.npz")
    ap.add_argument("--kindling", default=os.path.dirname(default_data_dir()))
    ap.add_argument("--prompt", default="A fost odată ca niciodată")
    ap.add_argument("--tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if anvil.cuda_available() else "cpu")
    a = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tok = load_tokenizer(a.kindling)
    state = anvil.load(a.ckpt)
    cfg = GPTConfig(dropout=0.0)
    model = GPT(cfg).to(a.device)
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("__")})
    model.eval()
    rng = np.random.default_rng(a.seed)
    ids = tok.encode(a.prompt)
    print(a.prompt, end="", flush=True)
    with anvil.no_grad():
        for _ in range(a.tokens):
            ctx = ids[-cfg.block_size:]
            with autocast(enabled=a.device == "cuda"):
                logits, _ = model(anvil.tensor(np.array([ctx]), device=a.device))
            nxt = sample(logits[0, -1].numpy(), a.temperature, a.top_k, rng)
            ids.append(nxt)
            piece = tok.decode([nxt])
            if piece == "<|endoftext|>":
                break
            print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
