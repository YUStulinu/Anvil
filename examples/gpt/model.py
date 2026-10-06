"""
Kindling's GPT, rebuilt on Anvil.

The same architecture as Kindling (tinyllm/model.py) - a pre-norm decoder-only
Transformer with learned (or rotary) positions, tied input/output embeddings
and GPT-2 initialisation - and the same parameter names, so weights move
between the two implementations unchanged.

Anvil-specific pieces:
  - attention runs as one fused operation from the qkv projection
    (anvil.functional.self_attention_qkv), FlashAttention when possible;
  - the MLP's bias add and GELU are one kernel (bias_gelu);
  - under autocast, layer norms emit fp16 directly for the matmul after them;
  - `checkpoint=True` recomputes each block in the backward pass instead of
    keeping its activations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import anvil
import anvil.functional as F
from anvil import amp, nn


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.1
    pos_emb: str = "learned"     # "learned" | "rope"
    tie_weights: bool = True
    attn_impl: str = "auto"      # "auto" | "math" | "flash"
    checkpoint: bool = False     # gradient checkpointing per block


def rope_tables(head_dim, max_len, base=10000.0):
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    angles = np.outer(np.arange(max_len, dtype=np.float32), inv_freq)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.impl = cfg.attn_impl
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rope=None):
        qkv = self.qkv(x)
        y = F.self_attention_qkv(qkv, self.n_head, causal=True, dropout_p=self.dropout if self.training else 0.0,
                                 rope_tables=rope, impl=self.impl)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x, w, b = amp.maybe_cast(x, self.fc.weight, self.fc.bias)
        h = F.bias_gelu(F.linear(x, w), b)        # gelu(x W^T + b), the bias add fused into the GELU
        return self.drop(self.proj(h))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x, rope=None):
        x = x + self.attn(self.ln1(x), rope)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model) if cfg.pos_emb == "learned" else None
        self.rope = rope_tables(cfg.d_model // cfg.n_head, cfg.block_size) if cfg.pos_emb == "rope" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # GPT-2 initialisation, as in Kindling: N(0, 0.02) for matrices and embeddings, zero biases,
        # and the projections into the residual stream scaled by 1/sqrt(2 * n_layer).
        for name, p in self.named_parameters():
            if name.endswith(".bias"):
                nn.init.zeros_(p)
            elif name.endswith("ln1.weight") or name.endswith("ln2.weight") or name.endswith("ln_f.weight"):
                nn.init.ones_(p)
            elif name.endswith("proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))
            else:
                nn.init.normal_(p, 0.0, 0.02)

    def to(self, device=None, dtype=None):
        super().to(device, dtype)
        if self.rope is not None and device is not None:
            dev = anvil.Device(device)
            self.rope = tuple(anvil.backend.to_device(t, dev) for t in self.rope)
        return self

    def num_params(self, non_embedding=True):
        n = self.num_parameters()
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence of {T} tokens is longer than block_size {self.cfg.block_size}")
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(anvil.arange(T, device=idx.device))
        x = self.drop(x)
        for block in self.blocks:
            if self.cfg.checkpoint and self.training:
                x = anvil.checkpoint(block, x, extra_args=(self.rope,))
            else:
                x = block(x, self.rope)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.reshape(B * T, -1), targets.reshape(B * T), ignore_index=-1)
        return logits, loss

    def optimizer(self, lr, betas, weight_decay, eps=1e-8):
        """AdamW with weight decay on matrices (Linear, Embedding) only - Kindling's grouping."""
        return anvil.optim.AdamW(self, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                 decay=lambda name, p: p.ndim >= 2)
