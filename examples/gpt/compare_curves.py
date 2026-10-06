"""
Overlay a full Anvil training run on Kindling's PyTorch run of the same model.

    python examples/gpt/compare_curves.py --anvil runs/anvil_base/log.json --torch ../Kindling/runs/base/log.json

Both runs use the same configuration (6000 steps, batch 32 x 256, fp16 with
loss scaling, dropout 0.1, AdamW, cosine schedule) but independent random
initialisation, batches and dropout masks - so the curves should agree as two
runs of one framework with different seeds do, not step for step (that is what
parity.py checks).
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--anvil", default="runs/anvil_base/log.json")
    ap.add_argument("--torch", default=os.path.normpath(os.path.join(here, "..", "..", "..", "Kindling", "runs",
                                                                     "base", "log.json")))
    ap.add_argument("--out", default="runs/anvil_vs_torch.png")
    a = ap.parse_args()
    an, pt = load(a.anvil), load(a.torch)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    runs = [("PyTorch (Kindling)", pt, "#495057", 2.5), ("Anvil", an, "#d9480f", 1.4)]
    for name, log, color, lw in runs:
        tr = log["train"]
        axes[0].plot([r["step"] for r in tr], [r["loss"] for r in tr], color=color, lw=lw, alpha=0.8, label=name)
        ev = log["eval"]
        axes[1].plot([r["step"] for r in ev], [r["val_loss"] for r in ev], "o-", color=color, lw=lw, ms=3, label=name)
        axes[2].plot([r["time"] / 60 for r in ev], [r["val_loss"] for r in ev], "o-", color=color, lw=lw, ms=3,
                     label=name)
    axes[0].set(title="training loss", xlabel="step", ylabel="loss")
    axes[1].set(title="validation loss", xlabel="step")
    axes[2].set(title="validation loss vs. training time", xlabel="minutes on an RTX 2060")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    for ax in axes[1:]:
        ax.set_ylim(3.4, 6.0)
    fig.suptitle("Kindling GPT (14M parameters), 6000 steps, fp16 - PyTorch vs Anvil")
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)

    fv_t, fv_a = pt["eval"][-1]["val_loss"], an["eval"][-1]["val_loss"]
    best_t = min(r["val_loss"] for r in pt["eval"])
    best_a = min(r["val_loss"] for r in an["eval"])
    print(f"final val loss: torch {fv_t:.4f}  anvil {fv_a:.4f}  (best: {best_t:.4f} / {best_a:.4f})")
    print(f"training time:  torch {pt['eval'][-1]['time'] / 60:.1f} min  anvil {an['eval'][-1]['time'] / 60:.1f} min")
    print(f"plot: {a.out}")


if __name__ == "__main__":
    main()
