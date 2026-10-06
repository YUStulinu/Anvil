"""
Train Kindling's GPT on Anvil.

    python examples/gpt/train.py                         # Kindling's main run: 6000 steps, fp16
    python examples/gpt/train.py --max_steps 300 --out_dir runs/short
    python examples/gpt/train.py --precision fp32 --checkpoint 1

The training loop is Kindling's: AdamW (beta2 0.95, weight decay 0.1 on matrices),
warmup + cosine schedule, gradient clipping at 1.0, fp16 autocast with dynamic
loss scaling, periodic evaluation on fixed validation batches, and a log.json in
Kindling's format, so the two runs can be plotted on the same axes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, fields

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import anvil  # noqa: E402
from anvil.amp import GradScaler, autocast  # noqa: E402
from anvil.optim import cosine_with_warmup  # noqa: E402
from data import TokenData, default_data_dir, load_meta  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402

TRAIN_DEFAULTS = dict(out_dir="runs/anvil", data_dir="", batch_size=32, max_steps=6000, lr=1e-3, min_lr=1e-4,
                      warmup_steps=200, weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0, precision="fp16",
                      eval_interval=250, eval_iters=40, log_interval=25, seed=1337, device="cuda")


def _bool(s):
    return str(s).lower() in ("1", "true", "yes")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(GPTConfig):
        ap.add_argument(f"--{f.name}", type=_bool if isinstance(f.default, bool) else type(f.default),
                        default=f.default)
    for k, v in TRAIN_DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args(argv)
    mcfg = GPTConfig(**{f.name: getattr(a, f.name) for f in fields(GPTConfig)})
    tcfg = argparse.Namespace(**{k: getattr(a, k) for k in TRAIN_DEFAULTS})
    tcfg.data_dir = tcfg.data_dir or default_data_dir()
    return mcfg, tcfg


def estimate_loss(model, data, mcfg, tcfg, ctx):
    """Mean loss over eval_iters batches; validation always uses the same batches."""
    model.eval()
    out = {}
    with anvil.no_grad():
        for split, d in data.items():
            rng = np.random.default_rng(1234 if split == "val" else None)
            total = 0.0
            for _ in range(tcfg.eval_iters):
                x, y = d.batch(tcfg.batch_size, mcfg.block_size, tcfg.device, rng)
                with ctx():
                    _, loss = model(x, y)
                total += float(loss.item())
            out[split] = total / tcfg.eval_iters
    model.train()
    return out


def main(argv=None):
    mcfg, tcfg = parse_args(argv)
    anvil.manual_seed(tcfg.seed)
    meta = load_meta(tcfg.data_dir)
    mcfg.vocab_size = meta["vocab_size"]
    data = {"train": TokenData(tcfg.data_dir, "train"), "val": TokenData(tcfg.data_dir, "val")}
    rng = np.random.default_rng(tcfg.seed)

    model = GPT(mcfg).to(tcfg.device)
    opt = model.optimizer(tcfg.lr, (tcfg.beta1, tcfg.beta2), tcfg.weight_decay)
    fp16 = tcfg.precision == "fp16"
    scaler = GradScaler(enabled=fp16)

    def ctx():
        return autocast(enabled=fp16)

    os.makedirs(tcfg.out_dir, exist_ok=True)
    tokens_per_step = tcfg.batch_size * mcfg.block_size
    log = {"framework": "anvil", "model_cfg": asdict(mcfg), "train_cfg": vars(tcfg), "precision": tcfg.precision,
           "params": model.num_params(), "params_total": model.num_params(False), "train": [], "eval": []}
    print(f"Anvil {anvil.__version__} | device {tcfg.device} | precision {tcfg.precision} | "
          f"attention {mcfg.attn_impl} | checkpointing {mcfg.checkpoint}")
    print(f"Parameters: {log['params'] / 1e6:.2f}M (non-embedding), {log['params_total'] / 1e6:.2f}M total")

    best_val = float("inf")
    model.train()
    t_last, train_time, steps_since = time.time(), 0.0, 0
    for step in range(tcfg.max_steps + 1):
        opt.lr = cosine_with_warmup(step, tcfg.lr, tcfg.min_lr, tcfg.warmup_steps, tcfg.max_steps)

        if step % tcfg.eval_interval == 0 or step == tcfg.max_steps:
            anvil.synchronize()
            train_time += time.time() - t_last
            losses = estimate_loss(model, data, mcfg, tcfg, ctx)
            log["eval"].append({"step": step, "tokens": step * tokens_per_step, "time": train_time,
                                "train_loss": losses["train"], "val_loss": losses["val"]})
            mark = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                anvil.save({**model.state_dict(), "__step__": step}, os.path.join(tcfg.out_dir, "best.npz"))
                mark = " *"
            print(f"[eval] step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| val ppl {math.exp(losses['val']):7.2f}{mark}")
            with open(os.path.join(tcfg.out_dir, "log.json"), "w", encoding="utf-8") as f:
                json.dump(log, f)
            t_last, steps_since = time.time(), 0
        if step == tcfg.max_steps:
            break

        x, y = data["train"].batch(tcfg.batch_size, mcfg.block_size, tcfg.device, rng)
        with ctx():
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        grad_norm = opt.step(max_grad_norm=tcfg.grad_clip, scaler=scaler)
        scaler.update()
        opt.zero_grad()
        steps_since += 1

        if step % tcfg.log_interval == 0:
            loss_val = float(loss.item())          # synchronises, so the timing below is real
            dt = time.time() - t_last
            tok_s = steps_since * tokens_per_step / max(dt, 1e-9)
            train_time += dt
            t_last, steps_since = time.time(), 0
            log["train"].append({"step": step, "loss": loss_val, "lr": opt.lr, "grad_norm": float(grad_norm),
                                 "tok_s": tok_s, "scale": scaler.get_scale()})
            print(f"step {step:5d} | loss {loss_val:.4f} | lr {opt.lr:.2e} | |g| {float(grad_norm):5.2f} "
                  f"| {tok_s / 1000:5.1f}k tok/s")

    log["train_time"] = train_time
    with open(os.path.join(tcfg.out_dir, "log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f)
    print(f"Done. Best val loss: {best_val:.4f} (perplexity {math.exp(best_val):.2f}), {train_time:.0f}s of training")


if __name__ == "__main__":
    main()
