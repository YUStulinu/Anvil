"""
The PyTorch side of the parity check: Kindling's own model and optimizer.

Run with a Python that has PyTorch (Kindling's environment); it imports
Kindling's `tinyllm` package from --kindling. It builds Kindling's GPT, saves
its initial weights, then trains it on the batches given by --seed (the same
offsets Anvil's run draws) and writes the per-step losses:

    python examples/gpt/torch_reference.py --kindling ../Kindling --steps 200 --out runs/parity/torch
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kindling", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max_steps", type=int, default=6000, help="length of the lr schedule")
    ap.add_argument("--bench", type=int, default=0, help="only time this many steps (no parity output)")
    ap.add_argument("--attn_impl", default="manual")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.kindling))
    import torch

    from tinyllm.config import ModelConfig, TrainConfig
    from tinyllm.model import GPT
    from tinyllm.optim import AdamW, clip_grad_norm, lr_at

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    mcfg = ModelConfig(dropout=a.dropout, attn_impl=a.attn_impl)
    tcfg = TrainConfig(max_steps=a.max_steps)
    model = GPT(mcfg).to(device)
    os.makedirs(a.out, exist_ok=True)
    if not a.bench:
        np.savez(os.path.join(a.out, "init.npz"), **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})

    tokens = np.memmap(os.path.join(a.kindling, "data", "train.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(a.seed)
    T = mcfg.block_size

    def batch():
        ix = rng.integers(0, len(tokens) - T - 1, a.batch_size)
        x = np.stack([tokens[i:i + T] for i in ix]).astype(np.int64)
        y = np.stack([tokens[i + 1:i + 1 + T] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    optimizer = AdamW(model.optim_groups(tcfg.weight_decay), lr=tcfg.lr, betas=(tcfg.beta1, tcfg.beta2))
    fp16 = a.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    model.train()
    losses, norms = [], []
    n = a.bench or a.steps
    torch.cuda.reset_peak_memory_stats()
    t0 = None
    for step in range(n):
        if step == min(5, n - 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        lr = lr_at(step, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr
        x, y = batch()
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = clip_grad_norm(model.parameters(), tcfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if not a.bench:
            losses.append(loss.item())
            norms.append(norm.item())
    torch.cuda.synchronize()
    timed = n - min(5, n - 1)
    result = {"framework": "torch " + torch.__version__, "precision": a.precision, "dropout": a.dropout,
              "losses": losses, "grad_norms": norms,
              "tok_s": timed * a.batch_size * T / (time.perf_counter() - t0),
              "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
    name = "bench.json" if a.bench else "losses.json"
    with open(os.path.join(a.out, name), "w") as f:
        json.dump(result, f)
    print(json.dumps({k: v for k, v in result.items() if k not in ("losses", "grad_norms")}))


if __name__ == "__main__":
    main()
