"""Modules, flat buffers, gradient checkpointing, mixed precision and serialization."""

import os
import sys

import numpy as np
import pytest

import anvil
import anvil.functional as F
from anvil import amp, nn
from conftest import DEVICES, requires_cuda

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "gpt"))
from model import GPT, GPTConfig  # noqa: E402

TINY = dict(vocab_size=50, block_size=16, n_layer=2, n_head=2, d_model=32, dropout=0.0)


def tiny_batch(device, B=3, T=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 50, (B, T))
    return anvil.tensor(x, device=device), anvil.tensor(np.roll(x, -1, axis=1), device=device)


def grads_of(model):
    return {n: p.grad.numpy().copy() for n, p in model.named_parameters() if p.grad is not None}


class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 8)
        self.b = nn.Linear(8, 3)
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        return self.b(F.gelu(self.norm(self.a(x))))


def test_module_registration_and_state_dict():
    m = TwoLayer()
    names = [n for n, _ in m.named_parameters()]
    assert names == ["a.weight", "a.bias", "b.weight", "b.bias", "norm.weight", "norm.bias"]
    assert m.num_parameters() == 4 * 8 + 8 + 8 * 3 + 3 + 16
    sd = m.state_dict()
    m2 = TwoLayer()
    m2.load_state_dict(sd)
    x = anvil.tensor(np.random.default_rng(0).standard_normal((5, 4)).astype(np.float32))
    np.testing.assert_array_equal(m(x).numpy(), m2(x).numpy())
    with pytest.raises(KeyError):
        m2.load_state_dict({"a.weight": sd["a.weight"]})


def test_tied_weights_are_one_parameter():
    model = GPT(GPTConfig(**TINY))
    assert model.lm_head.weight is model.tok_emb.weight
    names = [n for n, _ in model.named_parameters()]
    assert "lm_head.weight" not in names and "tok_emb.weight" in names
    assert "lm_head.weight" in model.state_dict()


def test_train_eval_switches_dropout():
    m = nn.Dropout(0.5)
    x = anvil.ones(100)
    assert (m(x).numpy() == 0).any()
    m.eval()
    np.testing.assert_array_equal(m(x).numpy(), np.ones(100))


@pytest.mark.parametrize("device", DEVICES)
def test_flat_buffers_do_not_change_gradients(device):
    anvil.manual_seed(0)
    ref = GPT(GPTConfig(**TINY)).to(device)
    anvil.manual_seed(0)
    flat = GPT(GPTConfig(**TINY)).to(device)
    flat.flatten_parameters()
    x, y = tiny_batch(device)
    ref(x, y)[1].backward()
    flat(x, y)[1].backward()
    g1, g2 = grads_of(ref), grads_of(flat)
    for n in g1:
        np.testing.assert_allclose(g1[n], g2[n], rtol=1e-5, atol=1e-7, err_msg=n)
    # the gradients really live in the flat buffer
    assert np.abs(anvil.backend.to_device(flat._flat.grad, anvil.backend.CPU)).sum() > 0
    flat.zero_grad()
    assert float(np.abs(anvil.backend.to_device(flat._flat.grad, anvil.backend.CPU)).sum()) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_checkpointing_gives_identical_gradients(device):
    """Recomputing the blocks (with dropout replayed from the saved RNG state) changes nothing."""
    results = []
    for ckpt in (False, True):
        anvil.manual_seed(0)
        model = GPT(GPTConfig(**{**TINY, "dropout": 0.2, "checkpoint": ckpt})).to(device)
        x, y = tiny_batch(device)
        anvil.manual_seed(5)
        _, loss = model(x, y)
        loss.backward()
        results.append((loss.item(), grads_of(model)))
    assert abs(results[0][0] - results[1][0]) < 1e-6
    for n in results[0][1]:
        np.testing.assert_allclose(results[0][1][n], results[1][1][n], rtol=1e-5, atol=1e-7, err_msg=n)


def test_checkpoint_function_directly():
    lin = nn.Linear(3, 3)
    x = anvil.tensor(np.random.default_rng(1).standard_normal((2, 3)).astype(np.float32), requires_grad=True)

    def f(t):
        return F.tanh(lin(t)) * 2

    f(x).sum().backward()
    gx, gw = x.grad.numpy().copy(), lin.weight.grad.numpy().copy()
    x.zero_grad()
    lin.weight.zero_grad()
    lin.bias.zero_grad()
    out = anvil.checkpoint(f, x)
    out.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), gx, rtol=1e-6)
    np.testing.assert_allclose(lin.weight.grad.numpy(), gw, rtol=1e-6)


def test_checkpoint_with_input_that_needs_no_grad_still_trains_parameters():
    lin = nn.Linear(3, 2)
    x = anvil.ones(4, 3)
    anvil.checkpoint(lin, x).sum().backward()
    assert lin.weight.grad is not None and np.abs(lin.weight.grad.numpy()).sum() > 0


def test_autocast_runs_linear_in_fp16_and_keeps_master_weights():
    lin = nn.Linear(4, 4)
    x = anvil.ones(2, 4)
    with amp.autocast():
        y = lin(x)
    assert y.dtype == np.float16
    assert lin.weight.dtype == np.float32
    y.astype(np.float32).sum().backward()
    assert lin.weight.grad.dtype == np.float32


def test_autocast_cast_is_cached_within_a_region():
    w = nn.Parameter(np.ones((2, 2), np.float32))
    with amp.autocast():
        a, b = amp.cast(w), amp.cast(w)
    assert a is b


@requires_cuda
def test_shadow_weights_follow_the_optimizer():
    anvil.manual_seed(0)
    model = GPT(GPTConfig(**TINY)).to("cuda")
    opt = model.optimizer(1e-2, (0.9, 0.95), 0.1)
    x, y = tiny_batch("cuda")
    for _ in range(3):
        with amp.autocast():
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad()
    flat = model._flat
    np.testing.assert_array_equal(flat.shadow.get(), flat.data.get().astype(np.float16))
    # Changing weights outside the optimizer invalidates the shadow, which is then rebuilt.
    model.load_state_dict({k: v * 0 for k, v in model.state_dict().items()})
    view = flat.shadow_view(model.ln_f.weight)
    assert float(abs(view).max()) == 0.0


@requires_cuda
def test_grad_scaler_skips_overflowing_steps_and_backs_off():
    p = nn.Parameter(anvil.ones(4, device="cuda").data)
    opt = anvil.optim.AdamW([p], lr=0.1)
    scaler = amp.GradScaler(init_scale=2.0 ** 16, growth_interval=2)
    loss = (p * 1e4).sum()                         # scaled gradient 1e4 * 65536 overflows nothing in fp32 ...
    scaler.scale(loss).backward()
    p._grad[0] = np.inf                            # ... so plant an inf as an fp16 overflow would
    opt.step(scaler=scaler)
    scaler.update()
    np.testing.assert_array_equal(p.numpy(), np.ones(4))
    assert scaler.get_scale() == 2.0 ** 15 and opt.step_count == 0
    for _ in range(2):                             # two clean steps: the scale grows back
        opt.zero_grad()
        scaler.scale(p.sum()).backward()
        opt.step(scaler=scaler)
        scaler.update()
    assert scaler.get_scale() == 2.0 ** 16 and opt.step_count == 2
    assert (p.numpy() < 1).all()


@requires_cuda
def test_fp16_training_tracks_fp32_training():
    """A few steps of the tiny GPT in mixed precision stay close to the fp32 run."""
    losses = {}
    for prec in ("fp32", "fp16"):
        anvil.manual_seed(0)
        model = GPT(GPTConfig(**TINY)).to("cuda")
        opt = model.optimizer(3e-3, (0.9, 0.95), 0.1)
        scaler = amp.GradScaler(enabled=prec == "fp16")
        out = []
        for _ in range(20):
            x, y = tiny_batch("cuda")             # one fixed batch: the model can memorise it
            with amp.autocast(enabled=prec == "fp16"):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            opt.step(max_grad_norm=1.0, scaler=scaler)
            scaler.update()
            opt.zero_grad()
            out.append(loss.item())
        losses[prec] = np.array(out)
    assert losses["fp32"][-1] < losses["fp32"][0] - 0.3
    np.testing.assert_allclose(losses["fp16"], losses["fp32"], atol=0.02)


def test_serialization_roundtrip(tmp_path):
    m = TwoLayer()
    path = str(tmp_path / "m.npz")
    anvil.save({**m.state_dict(), "__step__": 7, "__note__": "hello"}, path)
    loaded = anvil.load(path)
    assert loaded["__step__"] == 7 and loaded["__note__"] == "hello"
    m2 = TwoLayer()
    m2.load_state_dict({k: v for k, v in loaded.items() if not k.startswith("__")})
    for (n, a), (_, b) in zip(m.named_parameters(), m2.named_parameters()):
        np.testing.assert_array_equal(a.numpy(), b.numpy(), err_msg=n)


def test_gpt_learns_on_cpu():
    """End to end on the CPU (what CI runs): the tiny GPT memorises a fixed batch."""
    anvil.manual_seed(0)
    model = GPT(GPTConfig(**TINY))
    opt = model.optimizer(1e-2, (0.9, 0.95), 0.0)
    x, y = tiny_batch("cpu")
    first = None
    for _ in range(40):
        _, loss = model(x, y)
        loss.backward()
        opt.step(max_grad_norm=1.0)
        opt.zero_grad()
        first = first if first is not None else loss.item()
    assert loss.item() < first * 0.5
