"""The CUDA kernels against their NumPy twins (run on the CPU in float64), fp32 and fp16."""

import numpy as np
import pytest

import anvil
import anvil.functional as F
from conftest import requires_cuda

pytestmark = requires_cuda

TOL = {np.float32: dict(rtol=2e-4, atol=2e-5), np.float16: dict(rtol=2e-2, atol=2e-3)}


def run(fn, arrays, dtype, device, grad_w=None, wrt=None):
    """Forward and gradients of sum(fn(...) * grad_w) on a device; float inputs cast to dtype."""
    ts = []
    for i, a in enumerate(arrays):
        if np.issubdtype(a.dtype, np.floating):
            ts.append(anvil.tensor(a.astype(dtype), device=device, requires_grad=wrt is None or i in wrt))
        else:
            ts.append(anvil.tensor(a, device=device))
    out = fn(*ts)
    w = anvil.tensor(grad_w.astype(out.dtype), device=device)
    out.backward(w)
    grads = [t.grad.numpy().astype(np.float64) if t.requires_grad else None for t in ts]
    return out.numpy().astype(np.float64), grads


def compare(fn, arrays, dtype, wrt=None, scale_tol=1.0):
    ref_out, ref_grads = None, None
    with anvil.no_grad():
        shape = fn(*[anvil.tensor(a.astype(np.float64) if np.issubdtype(a.dtype, np.floating) else a)
                     for a in arrays]).shape
    w = np.random.default_rng(5).standard_normal(shape)
    ref_out, ref_grads = run(fn, [a.astype(np.float64) if np.issubdtype(a.dtype, np.floating) else a
                                  for a in arrays], np.float64, "cpu", w, wrt)
    out, grads = run(fn, arrays, dtype, "cuda", w, wrt)
    tol = {k: v * scale_tol for k, v in TOL[dtype].items()}
    # Absolute tolerance relative to the largest magnitude: fp16 rounds every input to ~3 digits,
    # so a sum of many terms carries an absolute error proportional to its scale, not its value.
    def check(a, ref, what):
        np.testing.assert_allclose(a, ref, rtol=tol["rtol"], atol=tol["atol"] * max(1.0, np.abs(ref).max()),
                                   err_msg=what)

    check(out, ref_out, "forward")
    for i, (g, rg) in enumerate(zip(grads, ref_grads)):
        if g is not None:
            check(g, rg, f"gradient {i}")


rng = np.random.default_rng(0)
DTYPES = [np.float32, np.float16]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cols", [7, 64, 1000, 8192])
def test_softmax(dtype, cols):
    x = rng.standard_normal((6, cols)) * 3
    compare(lambda a: F.softmax(a, -1), [x], dtype)
    compare(lambda a: F.log_softmax(a, -1), [x], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vocab", [10, 8192])
def test_cross_entropy(dtype, vocab):
    x = rng.standard_normal((37, vocab)) * 2
    t = rng.integers(0, vocab, 37)
    t[3] = -1
    compare(lambda a, tt: F.cross_entropy(a, tt, ignore_index=-1), [x, t], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cols", [5, 384, 1024, 4000])
def test_layer_norm(dtype, cols):
    x = rng.standard_normal((3, 11, cols)) * 2 + 1
    w, b = rng.uniform(0.5, 1.5, cols), rng.standard_normal(cols)
    compare(lambda a, ww, bb: F.layer_norm(a, ww, bb), [x, w, b], dtype, scale_tol=2)


def test_layer_norm_many_rows_reduces_parameter_grads():
    x = rng.standard_normal((2000, 64))
    w, b = rng.uniform(0.5, 1.5, 64), rng.standard_normal(64)
    compare(lambda a, ww, bb: F.layer_norm(a, ww, bb), [x, w, b], np.float32, scale_tol=5)


def test_layer_norm_fp16_output():
    from anvil.kernels.layernorm import LayerNorm

    x = anvil.tensor(rng.standard_normal((4, 384)).astype(np.float32), device="cuda")
    w = anvil.ones(384, device="cuda")
    y = LayerNorm.apply(x, w, None, out_dtype=np.float16)
    assert y.dtype == np.float16
    ref = LayerNorm.apply(x.cpu(), w.cpu(), None)
    np.testing.assert_allclose(y.numpy(), ref.numpy(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("approx", ["none", "tanh"])
def test_gelu(dtype, approx):
    compare(lambda a: F.gelu(a, approx), [rng.standard_normal((5, 300)) * 3], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bias_gelu(dtype):
    compare(lambda a, b: F.bias_gelu(a, b), [rng.standard_normal((4, 5, 96)) * 2, rng.standard_normal(96)], dtype,
            scale_tol=2)


@pytest.mark.parametrize("dtype", DTYPES)
def test_embedding(dtype):
    idx = rng.integers(0, 50, (8, 33))
    compare(lambda w, i: F.embedding(i, w), [rng.standard_normal((50, 24)), idx], dtype, wrt=[0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_rope(dtype):
    T, D = 17, 64
    ang = np.outer(np.arange(T), 1.0 / 10000 ** (np.arange(0, D, 2) / D)).astype(np.float32)
    x = rng.standard_normal((2, 3, T, D))
    compare(lambda a: F.rope(a, np.cos(ang), np.sin(ang)), [x], dtype)
    # strided input: (B, T, H, D) transposed to (B, H, T, D)
    compare(lambda a: F.rope(a.transpose(1, 2), np.cos(ang), np.sin(ang)), [rng.standard_normal((2, T, 3, D))],
            dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [True, False])
def test_attention_math(dtype, causal):
    q, k, v = (rng.standard_normal((2, 3, 70, 32)) for _ in range(3))
    compare(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, causal=causal, impl="math"), [q, k, v], dtype,
            scale_tol=2)


def _flash_or_math(a):
    """The kernel under test on the GPU; the float64 reference on the CPU uses the math path."""
    return "flash" if a.device.type == "cuda" else "math"


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("shape", [(2, 3, 70, 64), (1, 2, 256, 64), (2, 1, 33, 32), (1, 2, 17, 16), (1, 1, 1, 64)])
def test_flash_attention(causal, shape):
    q, k, v = (rng.standard_normal(shape) for _ in range(3))
    compare(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, causal=causal, impl=_flash_or_math(a)), [q, k, v],
            np.float16, scale_tol=2)


def test_flash_attention_cross_lengths():
    """Fewer queries than keys (bottom-right aligned causal mask, as with a KV cache)."""
    q = rng.standard_normal((1, 2, 20, 64))
    k, v = (rng.standard_normal((1, 2, 90, 64)) for _ in range(2))
    compare(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, causal=True, impl=_flash_or_math(a)), [q, k, v],
            np.float16, scale_tol=2)


def test_flash_dropout_matches_math():
    """With dropout on the probabilities, flash and math draw the same mask: same output and gradients."""
    q, k, v = (rng.standard_normal((2, 2, 40, 64)).astype(np.float16) for _ in range(3))
    g = rng.standard_normal((2, 2, 40, 64)).astype(np.float16)
    res = []
    for impl in ("math", "flash"):
        anvil.manual_seed(11)
        ts = [anvil.tensor(a, device="cuda", requires_grad=True) for a in (q, k, v)]
        y = F.scaled_dot_product_attention(*ts, dropout_p=0.3, impl=impl)
        y.backward(anvil.tensor(g, device="cuda"))
        res.append([y.numpy()] + [t.grad.numpy() for t in ts])
    for a, b in zip(*res):
        np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), rtol=2e-2,
                                   atol=4e-3 * np.abs(a).max())


@pytest.mark.parametrize("impl", ["math", "flash"])
@pytest.mark.parametrize("use_rope", [False, True])
def test_self_attention_qkv(impl, use_rope):
    B, T, H, D = 2, 50, 3, 64
    ang = np.outer(np.arange(T), 1.0 / 10000 ** (np.arange(0, D, 2) / D)).astype(np.float32)
    tables = (np.cos(ang), np.sin(ang)) if use_rope else None
    x = rng.standard_normal((B, T, 3 * H * D))
    compare(lambda a: F.self_attention_qkv(a, H, rope_tables=tables,
                                           impl=impl if a.device.type == "cuda" else "math"),
            [x], np.float16, scale_tol=2)


@pytest.mark.parametrize("dtype", DTYPES)
def test_dropout_mask_matches_cpu(dtype):
    x = rng.standard_normal((64, 129)).astype(dtype)
    anvil.manual_seed(7)
    y_gpu = F.dropout(anvil.tensor(x, device="cuda"), 0.25).numpy()
    anvil.manual_seed(7)
    y_cpu = F.dropout(anvil.tensor(x), 0.25).numpy()
    np.testing.assert_array_equal(y_gpu != 0, y_cpu != 0)
    np.testing.assert_allclose(y_gpu, y_cpu, rtol=1e-3)


def test_attention_dropout_matches_cpu():
    q, k, v = (rng.standard_normal((1, 2, 33, 16)) for _ in range(3))

    def f(a, b, c):
        return F.scaled_dot_product_attention(a, b, c, dropout_p=0.2, impl="math")

    anvil.manual_seed(3)
    ref_out, ref_g = None, None
    anvil.manual_seed(3)
    out, grads = __import__("test_kernels").run(f, [q, k, v], np.float32, "cuda", np.ones((1, 2, 33, 16)))
    anvil.manual_seed(3)
    ref_out, ref_g = __import__("test_kernels").run(f, [q, k, v], np.float64, "cpu", np.ones((1, 2, 33, 16)))
    np.testing.assert_allclose(out, ref_out, rtol=1e-3, atol=1e-4)
    for g, rg in zip(grads, ref_g):
        np.testing.assert_allclose(g, rg, rtol=1e-3, atol=1e-4)


def test_fused_adamw_matches_reference():
    from anvil.kernels import optim as k

    n = 1000
    p0, g = rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32)
    results = []
    for xp in (np, __import__("cupy")):
        p, m, v = xp.asarray(p0.copy()), xp.zeros(n, np.float32), xp.zeros(n, np.float32)
        t = xp.zeros((), np.float32)
        for _ in range(3):
            norm, coef, inf = k.step_coef(k.sumsq(xp.asarray(g)), xp.asarray(0.5, np.float32), 1.0)
            k.adamw_(p, xp.asarray(g), m, v, t, coef, inf, 1e-2, 0.9, 0.95, 1e-8, 0.1, 600)
        results.append((anvil.backend.to_device(p, anvil.backend.CPU), float(norm), float(t)))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-5, atol=1e-6)
    assert abs(results[0][1] - results[1][1]) < 1e-3 and results[0][2] == results[1][2] == 3


def test_adamw_skips_step_on_overflow():
    from anvil.kernels import optim as k
    import cupy as cp

    p = cp.ones(10, np.float32)
    g = cp.ones(10, np.float32)
    g[3] = np.inf
    m, v, t = cp.zeros(10, np.float32), cp.zeros(10, np.float32), cp.zeros((), np.float32)
    _, coef, inf = k.step_coef(k.sumsq(g), cp.asarray(1.0, np.float32), 1.0)
    k.adamw_(p, g, m, v, t, coef, inf, 1e-2, 0.9, 0.95, 1e-8, 0.1, 10)
    assert float(inf) == 1.0 and float(t) == 0.0
    np.testing.assert_array_equal(p.get(), np.ones(10))
