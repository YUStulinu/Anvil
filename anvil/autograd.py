"""
Reverse-mode automatic differentiation.

Every differentiable operation is a `Function`. Calling `Fn.apply(...)` runs
its forward pass on raw arrays and, if any input needs a gradient, records a
node in the graph: the node remembers its inputs and whatever its backward
pass needs (`ctx.saved`). `Tensor.backward()` then walks the graph from the
output in reverse topological order, calling each node's `backward` with the
gradient of its output and routing the returned input gradients onward.

Design choices:
  - one output per Function: a node and its output tensor correspond 1:1,
    which keeps the engine simple (multi-output ops such as `split` are slices);
  - gradients are raw arrays inside the engine, wrapped in Tensors only at the
    leaves - no autograd bookkeeping on gradient arithmetic;
  - the walk is iterative, so deep graphs cannot overflow Python's stack;
  - a node drops what it saved as soon as its backward has run, so memory is
    released during the backward pass, not after it.
"""

from __future__ import annotations

import contextlib
import threading

_state = threading.local()


def is_grad_enabled() -> bool:
    return getattr(_state, "enabled", True)


@contextlib.contextmanager
def no_grad():
    """Inside this block, operations are not recorded (inference, optimizer steps)."""
    prev = is_grad_enabled()
    _state.enabled = False
    try:
        yield
    finally:
        _state.enabled = prev


@contextlib.contextmanager
def enable_grad():
    prev = is_grad_enabled()
    _state.enabled = True
    try:
        yield
    finally:
        _state.enabled = prev


class Context:
    """Per-node storage: what the forward pass leaves for the backward pass."""

    __slots__ = ("saved", "needs", "extra")

    def __init__(self, needs):
        self.saved = ()
        self.needs = needs        # tuple of bools: which inputs need a gradient
        self.extra = {}

    def save(self, *arrays):
        self.saved = arrays


class Node:
    """A recorded operation: the Function, its context, and its tensor inputs."""

    __slots__ = ("fn", "ctx", "inputs", "__weakref__")

    def __init__(self, fn, ctx, inputs):
        self.fn = fn
        self.ctx = ctx
        self.inputs = inputs      # Tensors (or None for non-tensor arguments)

    def __repr__(self):
        return f"<{self.fn.__name__} node>"


class Function:
    """Base class of differentiable operations.

    Subclasses implement
        forward(ctx, *arrays, **kwargs) -> array
        backward(ctx, grad) -> tuple of input gradients (array or None), one per tensor input
    and are used through `apply`, which accepts Tensors (and plain arguments).
    """

    @staticmethod
    def forward(ctx, *args, **kwargs):  # pragma: no cover - abstract
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad):  # pragma: no cover - abstract
        raise NotImplementedError

    @classmethod
    def apply(cls, *args, **kwargs):
        from .tensor import Tensor

        arrays = [a.data if isinstance(a, Tensor) else a for a in args]
        needs = tuple(isinstance(a, Tensor) and a.requires_grad for a in args)
        record = is_grad_enabled() and any(needs)
        ctx = Context(needs)
        out = cls.forward(ctx, *arrays, **kwargs)
        result = Tensor._wrap(out)
        if record:
            result.requires_grad = True
            result._node = Node(cls, ctx, tuple(a if isinstance(a, Tensor) else None for a in args))
        return result


def _toposort(root_node):
    """Nodes reachable from root_node, each after every node that consumes its output."""
    order, visited = [], set()
    stack = [(root_node, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for t in node.inputs:
            if t is not None and t._node is not None and id(t._node) not in visited:
                stack.append((t._node, False))
    order.reverse()  # outputs first
    return order


def run_backward(root, grad, retain_graph=False):
    """Back-propagates `grad` (array) from tensor `root` to every leaf that requires a gradient."""
    if root._node is None:
        if root.requires_grad:
            root._accumulate(grad)
        return
    grads = {id(root._node): grad}
    for node in _toposort(root._node):
        g = grads.pop(id(node), None)
        if g is None:
            continue  # this branch did not influence the output
        if node.ctx.saved is None:
            raise RuntimeError("backward through a graph that was already freed; "
                               "pass retain_graph=True to the first backward() to keep it")
        in_grads = node.fn.backward(node.ctx, g)
        if not isinstance(in_grads, tuple):
            in_grads = (in_grads,)
        for t, ig, need in zip(node.inputs, in_grads, node.ctx.needs):
            if t is None or ig is None or not need:
                continue
            if t._node is not None:
                if ig.dtype != t.data.dtype:
                    ig = ig.astype(t.data.dtype)  # a gradient has its input's dtype (mixed precision)
                key = id(t._node)
                prev = grads.get(key)
                grads[key] = ig if prev is None else prev + ig
            else:
                t._accumulate(ig)
        if not retain_graph:
            node.ctx.saved = None   # release the saved activations now, not when the graph dies
            node.ctx.extra = None
