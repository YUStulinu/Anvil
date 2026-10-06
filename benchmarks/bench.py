"""
Training throughput and memory: Anvil against PyTorch on Kindling's GPT.

    python benchmarks/bench.py --torch_python ../Kindling/.venv/Scripts/python.exe

Every configuration trains Kindling's model (6 layers, d_model 384, 256-token
context, batch 32, dropout 0.1) for --steps steps after a warm-up and reports
tokens per second and peak GPU memory held by tensors. PyTorch runs Kindling's
own code (tinyllm) in a subprocess with its interpreter. The configurations
run interleaved --repeats times and the best run of each is reported, which
filters out interference from other programs using the GPU. Results go to
runs/bench/results.json, a Markdown table and a bar chart.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples", "gpt"))

import anvil  # noqa: E402
from anvil.amp import GradScaler, autocast  # noqa: E402

ANVIL_CONFIGS = [
    ("Anvil fp16, flash attention", dict(precision="fp16", attn_impl="auto")),
    ("Anvil fp16, math attention", dict(precision="fp16", attn_impl="math")),
    ("Anvil fp16, flash + checkpointing", dict(precision="fp16", attn_impl="auto", checkpoint=True)),
    ("Anvil fp32", dict(precision="fp32", attn_impl="math")),
]
TORCH_CONFIGS = [
    ("PyTorch fp16, Kindling (manual attention)", dict(precision="fp16", attn_impl="manual")),
    ("PyTorch fp16, Kindling + SDPA", dict(precision="fp16", attn_impl="sdpa")),
    ("PyTorch fp32, Kindling (manual attention)", dict(precision="fp32", attn_impl="manual")),
]


class PeakTracker:
    """Wraps CuPy's memory pool to record the peak number of bytes held by live arrays."""

    def __init__(self):
        import cupy as cp

        self.cp = cp
        self.pool = cp.get_default_memory_pool()
        self.peak = 0
        cp.cuda.set_allocator(self._malloc)

    def _malloc(self, size):
        mem = self.pool.malloc(size)
        used = self.pool.used_bytes()
        if used > self.peak:
            self.peak = used
        return mem

    def reset(self):
        gc.collect()          # models from earlier configurations (parameter <-> flat buffer cycles)
        self.pool.free_all_blocks()
        self.peak = self.pool.used_bytes()


def bench_anvil(data_dir, steps, warmup, precision, attn_impl, checkpoint=False, dropout=0.1, tracker=None):
    from data import TokenData
    from model import GPT, GPTConfig

    anvil.manual_seed(0)
    model = GPT(GPTConfig(dropout=dropout, attn_impl=attn_impl, checkpoint=checkpoint)).to("cuda")
    opt = model.optimizer(1e-3, (0.9, 0.95), 0.1)
    fp16 = precision == "fp16"
    scaler = GradScaler(enabled=fp16)
    data = TokenData(data_dir, "train")
    rng = np.random.default_rng(0)
    model.train()
    if tracker:
        tracker.reset()
    t0 = None
    for step in range(warmup + steps):
        if step == warmup:
            anvil.synchronize()
            t0 = time.perf_counter()
        x, y = data.batch(32, 256, "cuda", rng)
        with autocast(enabled=fp16):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        opt.step(max_grad_norm=1.0, scaler=scaler)
        scaler.update()
        opt.zero_grad()
    anvil.synchronize()
    dt = time.perf_counter() - t0
    result = {"tok_s": steps * 32 * 256 / dt, "ms_per_step": 1000 * dt / steps,
              "peak_mem_mb": tracker.peak / 2 ** 20 if tracker else None, "final_loss": float(loss.item())}
    del model, opt
    return result


def bench_torch(torch_python, kindling, steps, precision, attn_impl, out_dir):
    cmd = [torch_python, os.path.join(ROOT, "examples", "gpt", "torch_reference.py"), "--kindling", kindling,
           "--out", out_dir, "--bench", str(steps), "--precision", precision, "--dropout", "0.1",
           "--attn_impl", attn_impl]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    with open(os.path.join(out_dir, "bench.json")) as f:
        r = json.load(f)
    r["ms_per_step"] = 32 * 256 / r["tok_s"] * 1000
    return r


def chart(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results)
    tok = [results[n]["tok_s"] / 1000 for n in names]
    mem = [results[n]["peak_mem_mb"] for n in names]
    colors = ["#d9480f" if n.startswith("Anvil") else "#495057" for n in names]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.55 * len(names) + 1.6))
    y = np.arange(len(names))[::-1]
    a1.barh(y, tok, color=colors)
    a1.set_yticks(y, names)
    a1.set_xlabel("thousand tokens / second (higher is better)")
    for yi, t in zip(y, tok):
        a1.text(t, yi, f" {t:.1f}k", va="center")
    a2.barh(y, mem, color=colors)
    a2.set_yticks(y, [""] * len(names))
    a2.set_xlabel("peak tensor memory, MB (lower is better)")
    for yi, m in zip(y, mem):
        a2.text(m, yi, f" {m:.0f}", va="center")
    for a in (a1, a2):
        a.grid(axis="x", alpha=0.3)
        a.set_xlim(0, max(a.get_xlim()[1], 1) * 1.15)
    fig.suptitle("Kindling GPT (14M params, batch 32 x 256 tokens), training step, RTX 2060")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch_python", default="", help="a Python interpreter with PyTorch + CUDA (optional)")
    ap.add_argument("--kindling", default=os.path.normpath(os.path.join(ROOT, "..", "Kindling")))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="runs/bench")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data_dir = os.path.join(a.kindling, "data")

    results = {}
    tracker = PeakTracker()

    def keep_best(name, r):
        print(f"{name:45s} {r['tok_s'] / 1000:6.1f}k tok/s  {r['peak_mem_mb']:6.0f} MB")
        if name not in results or r["tok_s"] > results[name]["tok_s"]:
            results[name] = r

    for rep in range(a.repeats):
        print(f"--- round {rep + 1}/{a.repeats}")
        for name, cfg in ANVIL_CONFIGS:
            keep_best(name, bench_anvil(data_dir, a.steps, a.warmup, tracker=tracker, **cfg))
        if a.torch_python:
            for name, cfg in TORCH_CONFIGS:
                keep_best(name, bench_torch(a.torch_python, a.kindling, a.steps + a.warmup, out_dir=a.out, **cfg))
    results = {n: results[n] for n, _ in ANVIL_CONFIGS + (TORCH_CONFIGS if a.torch_python else [])}

    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    lines = ["| configuration | tokens/s | ms/step | peak memory |", "|---|---:|---:|---:|"]
    for n, r in results.items():
        lines.append(f"| {n} | {r['tok_s'] / 1000:.1f}k | {r['ms_per_step']:.0f} | {r['peak_mem_mb']:.0f} MB |")
    table = "\n".join(lines)
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)
    try:
        chart(results, os.path.join(a.out, "bench.png"))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
