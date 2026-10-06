"""
Optimizer kernels over flat buffers.

The model's parameters, gradients and Adam moments each live in one contiguous
fp32 buffer (see nn.Module.flatten_parameters), so a whole optimizer step is a
handful of kernel launches regardless of how many parameter tensors there are:

  sumsq        sum of squared gradients (one reduction) -> the global norm
  step_coef    on the device: the clipping coefficient, the loss-scale
               unscaling and the inf/NaN check, folded into one multiplier
  adamw        the update of every parameter, reading that multiplier

Nothing here synchronises with the host: the multiplier and the "found inf"
flag stay on the GPU, and an overflowed fp16 step is skipped inside the kernel.
"""

from __future__ import annotations

import numpy as np

from ..backend import cp, xp_of

if cp is not None:
    _sumsq = cp.ReductionKernel("T x", "float32 y", "(float)x * (float)x", "a + b", "y = a", "0",
                                "anvil_sumsq")

    # coef = inv_scale * min(1, max_norm / (norm + 1e-6)); found_inf = !isfinite(norm)
    _step_coef = cp.ElementwiseKernel(
        "float32 sumsq, float32 inv_scale, float32 max_norm", "float32 norm, float32 coef, float32 found_inf",
        r"""
        const float n = sqrtf(sumsq) * inv_scale;
        const bool bad = !isfinite(n);
        norm = n;
        found_inf = bad ? 1.f : 0.f;
        const float clip = max_norm > 0.f ? fminf(1.f, max_norm / (n + 1e-6f)) : 1.f;
        coef = bad ? 0.f : inv_scale * clip;
        """, "anvil_step_coef")

    # The step counter lives on the device too: a skipped (overflowed) step does not advance it.
    _advance = cp.ElementwiseKernel(
        "float32 found_inf, float32 beta1, float32 beta2", "float32 t, float32 bc1, float32 bc2",
        r"""
        if (found_inf == 0.f) t += 1.f;
        bc1 = 1.f - powf(beta1, t);
        bc2 = 1.f - powf(beta2, t);
        """, "anvil_adam_advance")

    _adamw = cp.ElementwiseKernel(
        "raw float32 g, raw float32 coef, raw float32 found_inf, raw float32 bc1, raw float32 bc2, "
        "float32 lr, float32 beta1, float32 beta2, float32 eps, float32 wd, int64 n_decay, int32 has_shadow",
        "float32 p, float32 m, float32 v, raw float16 shadow",
        r"""
        if (found_inf[0] == 0.f) {
            const float gi = g[i] * coef[0];
            m = beta1 * m + (1.f - beta1) * gi;
            v = beta2 * v + (1.f - beta2) * gi * gi;
            const float m_hat = m / bc1[0];
            const float v_hat = v / bc2[0];
            if (i < n_decay) p *= 1.f - lr * wd;
            p -= lr * m_hat / (sqrtf(v_hat) + eps);
            if (has_shadow) shadow[i] = (float16)p;
        }
        """, "anvil_adamw")


def sumsq(g):
    """sum(g * g) in fp32, as a 0-d array on g's device."""
    if cp is not None and isinstance(g, cp.ndarray):
        return _sumsq(g)
    gf = g.astype(np.float64 if g.dtype == np.float64 else np.float32)
    return (gf * gf).sum()


def step_coef(ss, inv_scale, max_norm):
    """(norm, coef, found_inf), all 0-d arrays on the device of `ss`."""
    xp = xp_of(ss)
    inv_scale = xp.asarray(inv_scale, dtype=np.float32)
    if cp is not None and xp is cp:
        return _step_coef(ss.astype(np.float32, copy=False), inv_scale, np.float32(max_norm or 0.0))
    n = np.sqrt(ss) * inv_scale
    bad = not np.isfinite(n)
    clip = min(1.0, max_norm / (n + 1e-6)) if max_norm else 1.0
    return n, np.asarray(0.0 if bad else inv_scale * clip, np.float32), np.asarray(float(bad), np.float32)


def adamw_(p, g, m, v, t, coef, found_inf, lr, beta1, beta2, eps, wd, n_decay, shadow=None):
    """One AdamW step in place over flat buffers; elements [0, n_decay) get weight decay.
    `t` is the step counter, a 0-d float32 device array advanced only by applied steps.
    `shadow`, an fp16 copy of p, is updated in the same pass."""
    if cp is not None and isinstance(p, cp.ndarray):
        bc1 = cp.empty((), np.float32)
        bc2 = cp.empty((), np.float32)
        _advance(found_inf, np.float32(beta1), np.float32(beta2), t, bc1, bc2)
        _adamw(g, coef, found_inf, bc1, bc2, np.float32(lr), np.float32(beta1), np.float32(beta2),
               np.float32(eps), np.float32(wd), np.int64(n_decay),
               np.int32(shadow is not None), p, m, v, shadow if shadow is not None else cp.empty(1, np.float16))
        return
    if float(found_inf) != 0.0:
        return
    t += 1
    bc1, bc2 = 1.0 - beta1 ** float(t), 1.0 - beta2 ** float(t)
    gi = g * coef
    m *= beta1
    m += (1 - beta1) * gi
    v *= beta2
    v += (1 - beta2) * gi * gi
    if n_decay:
        p[:n_decay] *= 1 - lr * wd
    p -= lr * (m / bc1) / (np.sqrt(v / bc2) + eps)
    if shadow is not None:
        shadow[...] = p
