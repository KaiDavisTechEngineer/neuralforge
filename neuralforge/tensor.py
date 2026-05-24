"""
Core Tensor class implementing reverse-mode automatic differentiation.

Design notes
------------
This module mirrors the PyTorch autograd pattern:
  - Each Tensor wraps an ndarray and a (possibly None) grad ndarray.
  - Operations on Tensors construct *new* Tensors whose ``_grad_fn`` holds
    a closure that knows how to propagate an incoming gradient back to the
    inputs. The set of input Tensors that require gradients is stored in
    ``_parents``.
  - ``backward()`` performs a topological sort of the resulting DAG and
    invokes each grad_fn in reverse order, accumulating gradients onto
    leaf tensors (tensors with ``requires_grad=True`` and no ``_grad_fn``).

Broadcasting in gradient computation is handled by ``_unbroadcast``, which
sums an incoming gradient back to the original input shape — this is the
piece every from-scratch autograd implementation gets wrong on the first try.
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union["Tensor", np.ndarray, float, int, list]


def _as_array(x: ArrayLike) -> np.ndarray:
    """Coerce an input to a contiguous float64 ndarray (no copy when possible)."""
    if isinstance(x, Tensor):
        return x.data
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x, dtype=np.float64)


def _unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Reduce ``grad`` to ``target_shape`` by summing over broadcast dimensions.

    When y = x + b and b is broadcast against x, the backward pass receives
    a gradient of y's shape and must sum it down to b's shape. This is the
    correct adjoint of the broadcast operation under chain rule.
    """
    # Sum over leading axes added by broadcasting.
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    # Sum over axes that were broadcast (size 1 in original, >1 after).
    for axis, size in enumerate(target_shape):
        if size == 1 and grad.shape[axis] > 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(target_shape)


class Tensor:
    """N-dimensional array with optional gradient tracking.

    Parameters
    ----------
    data : array-like
        The underlying numerical values.
    requires_grad : bool
        If True, operations involving this tensor will build a graph
        suitable for ``backward()``.
    """

    __slots__ = ("data", "requires_grad", "grad", "_grad_fn", "_parents")

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _grad_fn: Optional[Callable[[np.ndarray], None]] = None,
        _parents: Tuple["Tensor", ...] = (),
    ) -> None:
        self.data: np.ndarray = _as_array(data)
        self.requires_grad: bool = bool(requires_grad)
        self.grad: Optional[np.ndarray] = None
        self._grad_fn = _grad_fn
        self._parents = _parents

    # ------------------------------------------------------------------ repr
    def __repr__(self) -> str:
        grad_str = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.data!r}{grad_str})"

    # ----------------------------------------------------------- properties
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return int(self.data.size)

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    # ----------------------------------------------------------- backward
    def backward(self, gradient: Optional[np.ndarray] = None) -> None:
        """Run reverse-mode autograd starting at this tensor.

        If ``gradient`` is None, this tensor must be a scalar — we then
        initialize the incoming gradient to 1.0 (the derivative of a
        scalar w.r.t. itself).
        """
        if not self.requires_grad:
            raise RuntimeError(
                "backward() called on a tensor that does not require grad."
            )
        if gradient is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "backward() on non-scalar requires explicit gradient."
                )
            gradient = np.ones_like(self.data)

        # Topological sort: process a node only after all its descendants.
        topo: List[Tensor] = []
        visited: set = set()

        def build(node: "Tensor") -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for p in node._parents:
                build(p)
            topo.append(node)

        build(self)

        # Seed gradients.
        self.grad = gradient if self.grad is None else self.grad + gradient

        # Walk graph in reverse topological order, invoking each grad_fn.
        for node in reversed(topo):
            if node._grad_fn is not None and node.grad is not None:
                node._grad_fn(node.grad)

    def zero_grad(self) -> None:
        """Reset the gradient to None (parameters call this between steps)."""
        self.grad = None

    def detach(self) -> "Tensor":
        """Return a Tensor that shares data but is severed from the graph."""
        return Tensor(self.data, requires_grad=False)

    # ------------------------------------------------------- helpers
    @staticmethod
    def _accumulate(parent: "Tensor", grad: np.ndarray) -> None:
        """Add ``grad`` to ``parent.grad``, reshaping for broadcasting."""
        if not parent.requires_grad:
            return
        reduced = _unbroadcast(grad, parent.shape)
        parent.grad = reduced if parent.grad is None else parent.grad + reduced

    # ------------------------------------------------------ basic arithmetic
    def __add__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_data = self.data + other.data
        requires = self.requires_grad or other.requires_grad
        parents = tuple(p for p in (self, other) if p.requires_grad)

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g)
            Tensor._accumulate(other, g)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    __radd__ = __add__

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: ArrayLike) -> "Tensor":
        return self + (-Tensor(other) if not isinstance(other, Tensor) else -other)

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return Tensor(other) - self if not isinstance(other, Tensor) else other - self

    def __mul__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_data = self.data * other.data
        requires = self.requires_grad or other.requires_grad
        parents = tuple(p for p in (self, other) if p.requires_grad)

        a_data, b_data = self.data, other.data

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g * b_data)
            Tensor._accumulate(other, g * a_data)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    __rmul__ = __mul__

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_data = self.data / other.data
        requires = self.requires_grad or other.requires_grad
        parents = tuple(p for p in (self, other) if p.requires_grad)

        a_data, b_data = self.data, other.data

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g / b_data)
            Tensor._accumulate(other, -g * a_data / (b_data * b_data))

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return Tensor(other).__truediv__(self)

    def __pow__(self, power: float) -> "Tensor":
        out_data = self.data ** power
        requires = self.requires_grad
        parents = (self,) if requires else ()
        a_data = self.data

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g * power * (a_data ** (power - 1)))

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    # --------------------------------------------------- linear algebra
    def matmul(self, other: "Tensor") -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_data = self.data @ other.data
        requires = self.requires_grad or other.requires_grad
        parents = tuple(p for p in (self, other) if p.requires_grad)

        a_data, b_data = self.data, other.data

        def grad_fn(g: np.ndarray) -> None:
            # For Y = A @ B,  dA = dY @ B^T,  dB = A^T @ dY.
            # Generalized for batched matmul via swapaxes on last two dims.
            if a_data.ndim >= 2 and b_data.ndim >= 2:
                Tensor._accumulate(self, g @ np.swapaxes(b_data, -1, -2))
                Tensor._accumulate(other, np.swapaxes(a_data, -1, -2) @ g)
            else:  # fall back to einsum-style; handles 1-D vectors
                Tensor._accumulate(self, np.outer(g, b_data) if b_data.ndim == 1 else g @ b_data.T)
                Tensor._accumulate(other, np.outer(a_data, g) if a_data.ndim == 1 else a_data.T @ g)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.matmul(other)

    # --------------------------------------------------- shape ops
    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        original_shape = self.data.shape
        out_data = self.data.reshape(shape)
        requires = self.requires_grad
        parents = (self,) if requires else ()

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g.reshape(original_shape))

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def transpose(self, *axes: int) -> "Tensor":
        if not axes:
            out_data = self.data.T
            inv_axes = None
        else:
            out_data = self.data.transpose(axes)
            # Compute the inverse permutation for backward.
            inv_axes = np.argsort(axes).tolist()
        requires = self.requires_grad
        parents = (self,) if requires else ()

        def grad_fn(g: np.ndarray) -> None:
            grad_in = g.T if inv_axes is None else g.transpose(inv_axes)
            Tensor._accumulate(self, grad_in)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
            keepdims: bool = False) -> "Tensor":
        out_data = self.data.sum(axis=axis, keepdims=keepdims)
        requires = self.requires_grad
        parents = (self,) if requires else ()
        input_shape = self.data.shape

        def grad_fn(g: np.ndarray) -> None:
            # Re-expand the reduced axes so the gradient matches the input.
            if axis is None:
                expanded = np.broadcast_to(g, input_shape).copy()
            else:
                axes = (axis,) if isinstance(axis, int) else axis
                if not keepdims:
                    shape = list(input_shape)
                    for ax in axes:
                        shape[ax] = 1
                    expanded = g.reshape(shape)
                else:
                    expanded = g
                expanded = np.broadcast_to(expanded, input_shape).copy()
            Tensor._accumulate(self, expanded)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
             keepdims: bool = False) -> "Tensor":
        if axis is None:
            n = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            n = int(np.prod([self.data.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def max(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        out_data = self.data.max(axis=axis, keepdims=keepdims)
        requires = self.requires_grad
        parents = (self,) if requires else ()
        a_data = self.data

        def grad_fn(g: np.ndarray) -> None:
            # Gradient flows only through the max element(s).
            if axis is None:
                mask = (a_data == out_data).astype(np.float64)
                mask /= mask.sum()  # spread ties
                Tensor._accumulate(self, g * mask)
            else:
                expanded = out_data if keepdims else np.expand_dims(out_data, axis)
                mask = (a_data == expanded).astype(np.float64)
                mask /= mask.sum(axis=axis, keepdims=True)
                grad_expanded = g if keepdims else np.expand_dims(g, axis)
                Tensor._accumulate(self, mask * grad_expanded)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    # --------------------------------------------------- elementwise nonlinear
    def exp(self) -> "Tensor":
        out_data = np.exp(self.data)
        requires = self.requires_grad
        parents = (self,) if requires else ()

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g * out_data)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def log(self) -> "Tensor":
        out_data = np.log(self.data)
        requires = self.requires_grad
        parents = (self,) if requires else ()
        a_data = self.data

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g / a_data)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def sqrt(self) -> "Tensor":
        return self ** 0.5

    def relu(self) -> "Tensor":
        out_data = np.maximum(self.data, 0)
        requires = self.requires_grad
        parents = (self,) if requires else ()
        mask = (self.data > 0).astype(np.float64)

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g * mask)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def tanh(self) -> "Tensor":
        out_data = np.tanh(self.data)
        requires = self.requires_grad
        parents = (self,) if requires else ()

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g * (1 - out_data * out_data))

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def sigmoid(self) -> "Tensor":
        out_data = 1.0 / (1.0 + np.exp(-self.data))
        requires = self.requires_grad
        parents = (self,) if requires else ()

        def grad_fn(g: np.ndarray) -> None:
            Tensor._accumulate(self, g * out_data * (1 - out_data))

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def softmax(self, axis: int = -1) -> "Tensor":
        # Numerically stable softmax.
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(shifted)
        out_data = e / e.sum(axis=axis, keepdims=True)
        requires = self.requires_grad
        parents = (self,) if requires else ()

        def grad_fn(g: np.ndarray) -> None:
            # dL/dx_i = s_i * (dL/ds_i - sum_j(dL/ds_j * s_j))
            dot = (g * out_data).sum(axis=axis, keepdims=True)
            Tensor._accumulate(self, out_data * (g - dot))

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    def log_softmax(self, axis: int = -1) -> "Tensor":
        # Computed via the stable form: x - logsumexp(x).
        m = self.data.max(axis=axis, keepdims=True)
        lse = m + np.log(np.exp(self.data - m).sum(axis=axis, keepdims=True))
        out_data = self.data - lse
        requires = self.requires_grad
        parents = (self,) if requires else ()
        softmax_out = np.exp(out_data)

        def grad_fn(g: np.ndarray) -> None:
            # d log_softmax / dx = I - softmax;  so grad_in = g - softmax * sum(g)
            Tensor._accumulate(self, g - softmax_out * g.sum(axis=axis, keepdims=True))

        return Tensor(out_data, requires, grad_fn if requires else None, parents)

    # --------------------------------------------------- indexing & concat
    def __getitem__(self, idx) -> "Tensor":
        out_data = self.data[idx]
        requires = self.requires_grad
        parents = (self,) if requires else ()
        in_shape = self.data.shape

        def grad_fn(g: np.ndarray) -> None:
            grad_in = np.zeros(in_shape)
            np.add.at(grad_in, idx, g)
            Tensor._accumulate(self, grad_in)

        return Tensor(out_data, requires, grad_fn if requires else None, parents)


# ============================================================
# Constructors that mirror NumPy / PyTorch
# ============================================================
def tensor(data: ArrayLike, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


def zeros(*shape: int, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.zeros(shape), requires_grad=requires_grad)


def ones(*shape: int, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.ones(shape), requires_grad=requires_grad)


def randn(*shape: int, requires_grad: bool = False, std: float = 1.0) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.random.randn(*shape) * std, requires_grad=requires_grad)


def arange(*args, requires_grad: bool = False) -> Tensor:
    return Tensor(np.arange(*args, dtype=np.float64), requires_grad=requires_grad)


# ============================================================
# Concatenation / stacking with autograd
# ============================================================
def cat(tensors: Sequence["Tensor"], axis: int = 0) -> "Tensor":
    """Concatenate a sequence of tensors along ``axis``.

    Backward pass splits the incoming gradient back along the same axis using
    ``np.split`` at the cumulative-size boundaries — the gradient flowing into
    each input is exactly the slice of the output gradient that originated
    from that input.
    """
    if not tensors:
        raise ValueError("cat() requires at least one tensor")
    arrays = [t.data if isinstance(t, Tensor) else _as_array(t) for t in tensors]
    out_data = np.concatenate(arrays, axis=axis)

    parents = tuple(t for t in tensors if isinstance(t, Tensor) and t.requires_grad)
    requires = len(parents) > 0
    sizes = [a.shape[axis] for a in arrays]
    # Cumulative split points for np.split (exclude the final endpoint).
    splits = list(np.cumsum(sizes)[:-1])

    def grad_fn(g: np.ndarray) -> None:
        chunks = np.split(g, splits, axis=axis)
        for t, chunk in zip(tensors, chunks):
            if isinstance(t, Tensor) and t.requires_grad:
                Tensor._accumulate(t, chunk)

    return Tensor(out_data, requires, grad_fn if requires else None, parents)


def stack(tensors: Sequence["Tensor"], axis: int = 0) -> "Tensor":
    """Stack tensors along a new axis. Equivalent to ``cat`` after unsqueezing."""
    expanded = [t.reshape(*t.shape[:axis], 1, *t.shape[axis:]) for t in tensors]
    return cat(expanded, axis=axis)

