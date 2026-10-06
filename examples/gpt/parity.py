"""
Parity check: Kindling's GPT trained by PyTorch and by Anvil from the same
initial weights, on the same batches, compared step by step.

    python examples/gpt/parity.py --torch_python ../Kindling/.venv/Scripts/python.exe --steps 300

1. runs torch_reference.py with the PyTorch interpreter: it saves Kindling's
   initial weights and its per-step training losses;
2. loads those weights into the Anvil model and trains it on the same batches
   with the same optimizer settings;
3. prints the largest per-step difference and writes runs/parity/parity.png.

With dropout 0 and fp32, the two runs differ only by floating-point summation
order, so the curves coincide (differences around 1e-5 at first, growing slowly
as training amplifies rounding, as two PyTorch runs on different GPUs would).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import anvil  # noqa: E402
from anvil.amp import GradScaler, autocast  # noqa: E402
from anvil.optim import cosine_with_warmup  # noqa: E402
from data import TokenData  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402


def run_anvil(init_path, data_dir, steps, batch_size, precision, dropout, seed, max_steps, attn_impl):
    cfg = GPTConfig(dropout=dropout, attn_impl=attn_impl)
    model = GPT(cfg).to("cuda")
    model.load_state_dict(dict(np.load(init_path)))
    opt = model.optimizer(1e-3, (0.9, 0.95), 0.1)
    fp16 = precision == "fp16"
    scaler = GradScaler(enabled=fp16)
    data = TokenData(data_dir, "train")
    rng = np.random.default_rng(seed)
    losses, norms = [], []
    model.train()
    for step in range(steps):
        opt.lr = cosine_with_warmup(step, 1e-3, 1e-4, 200, max_steps)
        x, y = data.batch(batch_size, cfg.block_size, "cuda", rng)
        with autocast(enabled=fp16):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        norm = opt.step(max_grad_norm=1.0, scaler=scaler)
        scaler.update()
        opt.zero_grad()
        losses.append(float(loss.item()))
        norms.append(float(norm))
    return losses, norms


def plot(path, torch_losses, anvil_losses, title, control=None):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: no plot)")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    steps = np.arange(len(torch_losses))
    ax1.plot(steps, torch_losses, label="PyTorch (Kindling)", lw=2.5, alpha=0.6)
    ax1.plot(steps, anvil_losses, label="Anvil", lw=1, ls="--", color="k")
    ax1.set_xlabel("step")
    ax1.set_ylabel("training loss")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(alpha=0.3)
    diff = np.abs(np.array(torch_losses) - np.array(anvil_losses))
    ax2.semilogy(steps, np.maximum(diff, 1e-9), label="PyTorch vs Anvil", lw=1)
    if control is not None:
        cdiff = np.abs(np.array(torch_losses) - np.array(control))
        ax2.semilogy(steps, np.maximum(cdiff, 1e-9), label="control: PyTorch vs PyTorch (SDPA attention)",
                     lw=1, alpha=0.7)
        ax2.legend(loc="upper left", fontsize=8)
    ax2.set_xlabel("step")
    ax2.set_ylabel("|loss difference| vs PyTorch")
    ax2.set_title("per-step difference")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"plot: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch_python", required=True, help="a Python interpreter with PyTorch + CUDA")
    ap.add_argument("--kindling", default=os.path.normpath(os.path.join(HERE, "..", "..", "..", "Kindling")))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max_steps", type=int, default=6000)
    ap.add_argument("--attn_impl", default="auto")
    ap.add_argument("--out", default="runs/parity")
    ap.add_argument("--control", action="store_true",
                    help="also run PyTorch with SDPA attention: how far two PyTorch runs drift apart")
    a = ap.parse_args()

    out = os.path.join(a.out, f"{a.precision}")
    os.makedirs(out, exist_ok=True)
    torch_dir = os.path.join(out, "torch")
    cmd = [a.torch_python, os.path.join(HERE, "torch_reference.py"), "--kindling", a.kindling, "--out", torch_dir,
           "--steps", str(a.steps), "--batch_size", str(a.batch_size), "--precision", a.precision,
           "--dropout", str(a.dropout), "--seed", str(a.seed), "--max_steps", str(a.max_steps)]
    print("PyTorch run:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    with open(os.path.join(torch_dir, "losses.json")) as f:
        ref = json.load(f)

    control = None
    if a.control:
        cdir = os.path.join(out, "torch_sdpa")
        subprocess.run(cmd[:cmd.index("--out") + 1] + [cdir] + cmd[cmd.index("--out") + 2:] + ["--attn_impl", "sdpa"],
                       check=True)
        with open(os.path.join(cdir, "losses.json")) as f:
            control = json.load(f)["losses"]

    print("Anvil run ...")
    losses, norms = run_anvil(os.path.join(torch_dir, "init.npz"), os.path.join(a.kindling, "data"), a.steps,
                              a.batch_size, a.precision, a.dropout, a.seed, a.max_steps, a.attn_impl)
    t, n = np.array(ref["losses"]), np.array(losses)
    diff = np.abs(t - n)
    report = {"steps": a.steps, "precision": a.precision, "dropout": a.dropout,
              "first_loss": {"torch": t[0], "anvil": n[0]}, "last_loss": {"torch": t[-1], "anvil": n[-1]},
              "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
              "max_abs_diff_first_10": float(diff[:10].max()),
              "grad_norm_max_rel_diff": float(np.max(np.abs(np.array(ref["grad_norms"]) - np.array(norms))
                                                     / np.array(ref["grad_norms"]))),
              "torch_losses": ref["losses"], "anvil_losses": losses}
    if control is not None:
        cdiff = np.abs(t - np.array(control))
        report.update(control_max_abs_diff=float(cdiff.max()), control_mean_abs_diff=float(cdiff.mean()),
                      control_losses=control)
    with open(os.path.join(out, "parity.json"), "w") as f:
        json.dump(report, f)
    for i in [0, 1, 2, 5, 10, 50, 100, 200, a.steps - 1]:
        if i < a.steps:
            print(f"step {i:4d}  torch {t[i]:.6f}  anvil {n[i]:.6f}  |diff| {diff[i]:.2e}")
    print(f"max |diff| {diff.max():.2e}   mean |diff| {diff.mean():.2e}")
    if control is not None:
        print(f"control (PyTorch vs PyTorch-SDPA): max |diff| {report['control_max_abs_diff']:.2e}   "
              f"mean |diff| {report['control_mean_abs_diff']:.2e}")
    plot(os.path.join(out, "parity.png"), ref["losses"], losses,
         f"Kindling GPT, {a.precision}, dropout {a.dropout}: same init, same batches", control)


if __name__ == "__main__":
    main()
