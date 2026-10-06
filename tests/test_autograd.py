"""Every differentiable operation against central differences, in float64."""

import numpy as np
import pytest

import anvil
import anvil.functional as F
from conftest import gradcheck

rng = np.random.default_rng(0)


def r(*shape):
    return rng.standard_normal(shape)


def pos(*shape):
    return rng.uniform(0.5, 2.0, shape)


@pytest.mark.parametrize("op", [
    lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a, b: a / b,
])
def test_binary_broadcast(op):
    gradcheck(op, r(3, 4), pos(4))
    gradcheck(op, r(2, 1, 4), pos(3, 1))


@pytest.mark.parametrize("fn,make", [
    (lambda a: -a, r), (lambda a: a ** 3, r), (lambda a: a.exp(), r), (lambda a: a.log(), pos),
    (lambda a: a.sqrt(), pos), (lambda a: a.rsqrt(), pos), (lambda a: a.tanh(), r),
    (lambda a: a.sigmoid(), r), (lambda a: a.relu(), r), (lambda a: a.abs(), r),
    (lambda a: F.gelu(a), r), (lambda a: F.gelu(a, "tanh"), r),
])
def test_unary(fn, make):
    gradcheck(fn, make(3, 5))


@pytest.mark.parametrize("fn", [
    lambda a: a.sum(), lambda a: a.sum(1), lambda a: a.sum((0, 2), keepdim=True), lambda a: a.mean(-1),
    lambda a: a.mean(), lambda a: a.var(-1, keepdim=True), lambda a: a.max(-1), lambda a: a.max(),
])
def test_reductions(fn):
    gradcheck(fn, r(2, 3, 4))


@pytest.mark.parametrize("fn", [
    lambda a: a.reshape(4, 6), lambda a: a.transpose(0, 2), lambda a: a.permute(1, 2, 0),
    lambda a: a.unsqueeze(1).expand(2, 5, 3, 4), lambda a: a[1], lambda a: a[:, 1:3, ::2],
    lambda a: a[np.array([0, 1, 0])], lambda a: a.flatten(1), lambda a: a.split(2, dim=2)[1],
    lambda a: F.cat([a, a * 2], dim=1), lambda a: F.stack([a, a], dim=0), lambda a: a.T,
    lambda a: a.masked_fill(anvil.tensor(np.arange(4) % 2 == 0), -1.0),
])
def test_shape_ops(fn):
    gradcheck(fn, r(2, 3, 4))


def test_matmul_batched_broadcast():
    gradcheck(lambda a, b: a @ b, r(2, 3, 4, 5), r(3, 5, 2))
    gradcheck(lambda a, b: a @ b, r(4, 5), r(5, 3))


def test_linear():
    gradcheck(lambda x, w, b: F.linear(x, w, b), r(2, 3, 4), r(5, 4), r(5))


def test_softmax_and_log_softmax():
    gradcheck(lambda a: F.softmax(a, -1), r(3, 6))
    gradcheck(lambda a: F.softmax(a, 0), r(3, 6))
    gradcheck(lambda a: F.log_softmax(a, -1), r(3, 6))


def test_cross_entropy():
    t = np.array([1, 0, 4, -100, 2])
    gradcheck(lambda a: F.cross_entropy(a, t), r(5, 6))
    gradcheck(lambda a: F.cross_entropy(a, t, reduction="sum"), r(5, 6))
    gradcheck(lambda a: F.cross_entropy(a, t, reduction="none"), r(5, 6))


def test_layer_norm():
    gradcheck(lambda x, w, b: F.layer_norm(x, w, b), r(2, 3, 8), pos(8), r(8), atol=1e-5)
    gradcheck(lambda x: F.layer_norm(x), r(4, 8), atol=1e-5)


def test_bias_gelu():
    gradcheck(lambda x, b: F.bias_gelu(x, b), r(3, 4, 5), r(5))


def test_embedding():
    idx = np.array([[0, 2, 2], [1, 0, 3]])
    gradcheck(lambda w: F.embedding(idx, w), r(4, 3))


def test_rope():
    T, D = 5, 6
    ang = np.outer(np.arange(T), 1.0 / 10000 ** (np.arange(0, D, 2) / D))
    gradcheck(lambda x: F.rope(x, np.cos(ang), np.sin(ang)), r(2, 3, T, D))


@pytest.mark.parametrize("causal", [True, False])
def test_attention_math(causal):
    gradcheck(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, causal=causal, impl="math"),
              r(1, 2, 4, 3), r(1, 2, 4, 3), r(1, 2, 4, 3))


def test_dropout_gradient_uses_same_mask():
    x = anvil.tensor(np.ones((50, 40)), requires_grad=True)
    y = F.dropout(x, 0.3)
    y.backward(anvil.ones(50, 40, dtype=anvil.float64))
    np.testing.assert_array_equal(x.grad.numpy(), y.numpy())
    keep = (y.numpy() != 0).mean()
    assert abs(keep - 0.7) < 0.03
    np.testing.assert_allclose(y.numpy()[y.numpy() != 0], 1 / 0.7)


def test_gradient_accumulates_over_uses_and_calls():
    x = anvil.tensor([1.0, 2.0, 3.0], requires_grad=True)
    (x * x + x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [3, 5, 7])
    (x * 2).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [5, 7, 9])


def test_no_grad_and_detach():
    x = anvil.tensor([1.0, 2.0], requires_grad=True)
    with anvil.no_grad():
        y = x * 2
    assert not y.requires_grad
    z = (x * 3).detach()
    assert not z.requires_grad and z.is_leaf


def test_deep_graph_does_not_overflow_the_stack():
    x = anvil.tensor([1.0], requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [1.0001 ** 5000], rtol=1e-4)


def test_graph_is_freed_after_backward():
    x = anvil.tensor(np.ones(3), requires_grad=True)
    y = (x.exp() * 2).sum()
    y.backward()
    with pytest.raises(RuntimeError):
        y.backward()


@pytest.mark.parametrize("use_rope", [False, True])
def test_self_attention_qkv_matches_composed_ops(use_rope):
    """The fused qkv attention against the same computation built from basic operations."""
    B, T, H, D = 2, 5, 2, 4
    C = H * D
    ang = np.outer(np.arange(T), 1.0 / 10000 ** (np.arange(0, D, 2) / D))
    tables = (np.cos(ang), np.sin(ang)) if use_rope else None

    def composed(qkv):
        q, k, v = qkv.split(C, dim=2)
        q, k, v = (t.reshape(B, T, H, D).transpose(1, 2) for t in (q, k, v))
        if use_rope:
            q, k = F.rope(q, *tables), F.rope(k, *tables)
        y = F.scaled_dot_product_attention(q, k, v, causal=True, impl="math")
        return y.transpose(1, 2).reshape(B, T, C)

    x = rng.standard_normal((B, T, 3 * C))
    gradcheck(lambda a: F.self_attention_qkv(a, H, rope_tables=tables, impl="math"), x)
    a = anvil.tensor(x, requires_grad=True)
    b = anvil.tensor(x, requires_grad=True)
    ya, yb = F.self_attention_qkv(a, H, rope_tables=tables, impl="math"), composed(b)
    np.testing.assert_allclose(ya.numpy(), yb.numpy(), atol=1e-12)
    ya.sum().backward()
    yb.sum().backward()
    np.testing.assert_allclose(a.grad.numpy(), b.grad.numpy(), atol=1e-12)
