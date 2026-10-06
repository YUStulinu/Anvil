"""
Gradient checkpointing: trade compute for memory.

`checkpoint(fn, *inputs)` runs `fn` without recording a graph, so none of its
intermediate activations are kept - only its inputs. When the backward pass
reaches it, it runs `fn` again with recording on and back-propagates through
that fresh graph. Wrapping each Transformer block this way cuts activation
memory from O(layers x activations per block) to O(layers x block input) plus
one block's activations, for the price of one extra forward pass.

The recomputation must see exactly what the first run saw: the random state
(so dropout draws the same masks) and the autocast state are captured on the
first run and restored for the replay.
"""

from __future__ import annotations

from . import amp
from . import random as arandom
from .autograd import Function, enable_grad, is_grad_enabled, no_grad
from .tensor import Tensor


class _Checkpoint(Function):
    @staticmethod
    def forward(ctx, *arrays, fn=None, others=()):
        ctx.extra.update(fn=fn, others=others, rng=arandom.get_state(), autocast=amp.autocast_dtype())
        ctx.save(*arrays)
        with no_grad():
            out = fn(*[Tensor._wrap(a) for a in arrays[:-1]], *others)
        if not isinstance(out, Tensor):
            raise TypeError("checkpoint: the function must return a single Tensor")
        return out.data

    @staticmethod
    def backward(ctx, g):
        e = ctx.extra
        inputs = [Tensor._wrap(a).requires_grad_(need) for a, need in zip(ctx.saved[:-1], ctx.needs[:-1])]
        current_rng = arandom.get_state()
        arandom.set_state(e["rng"])
        try:
            dtype = e["autocast"]
            with enable_grad(), amp.autocast(enabled=dtype is not None, dtype=dtype if dtype is not None else "float16"):
                out = e["fn"](*inputs, *e["others"])
        finally:
            arandom.set_state(current_rng)
        if out.requires_grad:
            out.backward(g)
        return tuple(t._grad if need else None for t, need in zip(inputs, ctx.needs)) + (None,)


def checkpoint(fn, *tensors, extra_args=()):
    """fn(*tensors, *extra_args) -> Tensor, without storing fn's intermediate activations.

    The parameters used inside fn receive their gradients during the recomputation.
    """
    if not is_grad_enabled():
        return fn(*tensors, *extra_args)
    # The parameters inside fn are not inputs of the node; a dummy input that requires grad
    # makes sure the node is recorded even when no tensor input needs a gradient.
    anchor = Tensor._wrap(tensors[0].xp.empty(0, dtype=tensors[0].dtype)).requires_grad_()
    return _Checkpoint.apply(*tensors, anchor, fn=fn, others=tuple(extra_args))
