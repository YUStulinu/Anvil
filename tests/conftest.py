import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import anvil  # noqa: E402

requires_cuda = pytest.mark.skipif(not anvil.cuda_available(), reason="needs a CUDA GPU and CuPy")

DEVICES = ["cpu"] + (["cuda"] if anvil.cuda_available() else [])


@pytest.fixture(autouse=True)
def _seed():
    anvil.manual_seed(0)
    np.random.seed(0)
    yield


def numeric_grad(f, arrays, i, eps=1e-6):
    """Central-difference gradient of sum(f(*arrays) * w) w.r.t. arrays[i] (float64, CPU)."""
    x = arrays[i]
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        fp = f(*arrays)
        x[idx] = old - eps
        fm = f(*arrays)
        x[idx] = old
        g[idx] = (fp - fm) / (2 * eps)
    return g


def gradcheck(fn, *arrays, atol=1e-6, rtol=1e-5, wrt=None):
    """Compares autograd gradients of fn (Tensors -> Tensor) with central differences."""
    arrays = [np.array(a, dtype=np.float64) for a in arrays]
    wrt = range(len(arrays)) if wrt is None else wrt
    out0 = fn(*[anvil.tensor(a) for a in arrays])
    w = np.random.default_rng(1).standard_normal(out0.shape)

    def scalar(*arrs):
        with anvil.no_grad():
            return float((fn(*[anvil.tensor(a) for a in arrs]).numpy() * w).sum())

    ts = [anvil.tensor(a, requires_grad=(i in wrt)) for i, a in enumerate(arrays)]
    out = fn(*ts)
    out.backward(anvil.tensor(w))
    for i in wrt:
        num = numeric_grad(scalar, arrays, i)
        ana = ts[i].grad.numpy()
        np.testing.assert_allclose(ana, num, atol=atol, rtol=rtol, err_msg=f"gradient of input {i}")
