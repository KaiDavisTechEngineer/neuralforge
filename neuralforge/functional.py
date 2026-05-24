"""Numerical gradient checking — proves the autograd engine is correct.

This is the technique every serious deep learning framework uses to verify
its backward implementations. ``gradcheck`` perturbs each input by ±eps,
measures the resulting change in the output, and compares this finite-
difference estimate against the analytical gradient produced by autograd.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from neuralforge.tensor import Tensor


def gradcheck(fn: Callable[..., Tensor],
              inputs: Sequence[Tensor],
              eps: float = 1e-6,
              atol: float = 1e-4,
              rtol: float = 1e-3) -> bool:
    """Verify analytical gradients against central finite differences.

    Parameters
    ----------
    fn : callable taking ``len(inputs)`` Tensors, returning a scalar Tensor.
    inputs : sequence of Tensors; each must have requires_grad=True.
    eps : finite-difference perturbation size.
    atol, rtol : tolerances passed to np.allclose.

    Returns True if every analytical gradient matches the numerical one.
    Raises AssertionError on failure with details about the mismatch.
    """
    # 1) Analytical gradients via backward().
    for x in inputs:
        x.zero_grad()
    out = fn(*inputs)
    assert out.data.size == 1, "gradcheck requires a scalar output"
    out.backward()
    analytical = [x.grad.copy() if x.grad is not None else np.zeros_like(x.data) for x in inputs]

    # 2) Numerical gradients via central differences.
    numerical = []
    for x in inputs:
        ng = np.zeros_like(x.data)
        it = np.nditer(x.data, flags=["multi_index"], op_flags=["readwrite"])
        original = x.data.copy()
        for _ in it:
            idx = it.multi_index
            orig_val = original[idx]

            x.data[idx] = orig_val + eps
            f_plus = fn(*inputs).data.item()
            x.data[idx] = orig_val - eps
            f_minus = fn(*inputs).data.item()
            ng[idx] = (f_plus - f_minus) / (2 * eps)

            x.data[idx] = orig_val  # restore
        numerical.append(ng)

    # 3) Compare.
    for i, (a, n) in enumerate(zip(analytical, numerical)):
        if not np.allclose(a, n, atol=atol, rtol=rtol):
            diff = np.abs(a - n)
            raise AssertionError(
                f"Gradient mismatch on input {i}: max abs diff = {diff.max():.6e}\n"
                f"Analytical:\n{a}\nNumerical:\n{n}"
            )
    return True
