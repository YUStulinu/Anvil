"""Anvil against PyTorch (CPU) on the same inputs: forward values and gradients."""

import math

import numpy as np
import pytest

import anvil
import anvil.functional as F
from conftest import DEVICES

torch = pytest.importorskip("torch")
TF = torch.nn.functional

rng = np.random.default_rng(0)


def both(fn_anvil, fn_torch, *arrays, device="cpu", rtol=1e-5, atol=1e-5, int_args=()):
    """Runs both on float32 copies of `arrays`, back-propagates the same random weights, compares."""
    ta = [anvil.tensor(a.astype(np.float32), device=device, requires_grad=True) for a in arrays]
    tt = [torch.tensor(a.astype(np.float32), requires_grad=True) for a in arrays]
    oa = fn_anvil(*ta, *int_args)
    ot = fn_torch(*tt, *[torch.tensor(i) for i in int_args])
    np.testing.assert_allclose(oa.numpy(), ot.detach().numpy(), rtol=rtol, atol=atol, err_msg="forward")
    w = rng.standard_normal(ot.shape).astype(np.float32)
    oa.backward(anvil.tensor(w, device=device))
    ot.backward(torch.tensor(w))
    for i, (a, t) in enumerate(zip(ta, tt)):
        np.testing.assert_allclose(a.grad.numpy(), t.grad.numpy(), rtol=rtol, atol=atol, err_msg=f"grad {i}")


@pytest.mark.parametrize("device", DEVICES)
def test_elementwise_chain(device):
    both(lambda a, b: ((a * b).tanh() + (a - b).exp() / (b * b + 1)).sum(-1),
         lambda a, b: ((a * b).tanh() + (a - b).exp() / (b * b + 1)).sum(-1),
         rng.standard_normal((4, 5)), rng.standard_normal((4, 5)), device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_ops_vs_torch(device):
    x = rng.standard_normal((3, 4, 64))
    both(lambda a: F.softmax(a, -1), lambda a: TF.softmax(a, -1), x, device=device)
    both(lambda a: F.log_softmax(a, -1), lambda a: TF.log_softmax(a, -1), x, device=device)
    both(lambda a: F.gelu(a), lambda a: TF.gelu(a), x, device=device)
    both(lambda a: F.gelu(a, "tanh"), lambda a: TF.gelu(a, approximate="tanh"), x, device=device)
    both(lambda a, w, b: F.layer_norm(a, w, b), lambda a, w, b: TF.layer_norm(a, (64,), w, b),
         x, rng.uniform(0.5, 1.5, 64), rng.standard_normal(64), device=device, atol=1e-5)
    both(lambda a, w, b: F.linear(a, w, b), lambda a, w, b: TF.linear(a, w, b),
         x, rng.standard_normal((32, 64)), rng.standard_normal(32), device=device, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_cross_entropy_vs_torch(device):
    t = rng.integers(0, 50, 40)
    t[::7] = -1
    both(lambda a, tt: F.cross_entropy(a, tt, ignore_index=-1),
         lambda a, tt: TF.cross_entropy(a, tt, ignore_index=-1),
         rng.standard_normal((40, 50)), device=device, int_args=(t,))


@pytest.mark.parametrize("device", DEVICES)
def test_embedding_vs_torch(device):
    idx = rng.integers(0, 30, (4, 9))
    both(lambda w, i: F.embedding(i, w), lambda w, i: TF.embedding(i, w), rng.standard_normal((30, 8)),
         device=device, int_args=(idx,))


@pytest.mark.parametrize("device", DEVICES)
def test_attention_vs_torch(device):
    q, k, v = (rng.standard_normal((2, 3, 20, 16)) for _ in range(3))
    both(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, causal=True),
         lambda a, b, c: TF.scaled_dot_product_attention(a, b, c, is_causal=True),
         q, k, v, device=device, rtol=1e-4, atol=1e-5)


def test_adamw_matches_torch():
    """Several steps of Anvil's fused AdamW (with clipping) against torch.optim.AdamW + clip_grad_norm_."""
    shapes = [(8, 5), (5,), (3, 8)]
    init = [rng.standard_normal(s).astype(np.float32) for s in shapes]
    grads = [[rng.standard_normal(s).astype(np.float32) * 3 for s in shapes] for _ in range(5)]
    pa = [anvil.nn.Parameter(a.copy()) for a in init]
    pt = [torch.nn.Parameter(torch.tensor(a.copy())) for a in init]
    opt_a = anvil.optim.AdamW(pa, lr=0.01, betas=(0.9, 0.95), weight_decay=0.1)
    opt_t = torch.optim.AdamW([{"params": [pt[0], pt[2]], "weight_decay": 0.1},
                               {"params": [pt[1]], "weight_decay": 0.0}], lr=0.01, betas=(0.9, 0.95))
    for gs in grads:
        opt_a.zero_grad()
        for p, g in zip(pa, gs):
            p._accumulate(g)
        norm_a = opt_a.step(max_grad_norm=1.0)
        for p, g in zip(pt, gs):
            p.grad = torch.tensor(g)
        norm_t = torch.nn.utils.clip_grad_norm_(pt, 1.0)
        opt_t.step()
        assert abs(float(norm_a) - float(norm_t)) < 1e-4 * float(norm_t)
    for a, t in zip(pa, pt):
        np.testing.assert_allclose(a.numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)


def test_lr_schedule_matches_kindling_formula():
    from anvil.optim import cosine_with_warmup

    for step in [0, 50, 199, 200, 1000, 5999, 6000, 7000]:
        expect = (1e-3 * (step + 1) / 200 if step < 200 else
                  1e-4 + 0.5 * (1 + math.cos(math.pi * min(1.0, (step - 200) / 5800))) * (1e-3 - 1e-4))
        assert abs(cosine_with_warmup(step, 1e-3, 1e-4, 200, 6000) - expect) < 1e-12
