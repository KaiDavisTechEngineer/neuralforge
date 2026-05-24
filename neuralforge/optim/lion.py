"""Lion — EvoLved Sign Momentum (Chen et al., ICML 2023 best paper).

Lion is a sign-based optimizer discovered by a symbolic search over the space
of first-order update rules. It has two unusual properties that make it
attractive in practice:

1. **Half the memory of Adam.** Lion keeps a single exponential moving average
   ``m`` per parameter (Adam needs two: first and second moments). For large
   models the optimizer state dominates GPU RAM, so this is a real win.

2. **Sign-of-momentum updates.** Like SignSGD but with a smoother momentum
   buffer, Lion's update is ``sign(β₁·m + (1−β₁)·g)``. The magnitude of every
   parameter step is uniform — no per-parameter rescaling like Adam. This
   forces a different LR regime (typically ~3–10× smaller than AdamW), but
   it produces flatter minima and consistently matches or beats AdamW on
   vision and language at scale (see the original paper's ablations
   on ViT, ResNet, T5, and chinchilla-scale LMs).

Recipe
------
.. code-block:: text

    update = sign(β₁ · m + (1 − β₁) · g)        # what to update by
    θ      = θ − lr · (update + wd · θ)         # decoupled weight decay (AdamW-style)
    m      = β₂ · m + (1 − β₂) · g              # smoother EMA, used next step

Note the asymmetry: ``β₁`` is used in the update (momentum interpolation),
``β₂`` is used to write back to the state (slower EMA). The recommended
defaults are ``β₁=0.9, β₂=0.99``.

Typical hyperparameters
-----------------------
* ``lr``: 1e-4 to 3e-4 for transformers (~3× smaller than AdamW's lr).
* ``betas``: (0.9, 0.99).
* ``weight_decay``: 0.01 to 0.1 (typically larger than with AdamW because
  the update magnitudes are smaller).
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

from neuralforge.tensor import Tensor


class Lion:
    """EvoLved Sign Momentum optimizer."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ) -> None:
        self.params: List[Tensor] = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            # Direction to step in: sign of a momentum-blended gradient.
            update = np.sign(self.beta1 * self.m[i] + (1.0 - self.beta1) * g)
            # Decoupled weight decay, AdamW-style.
            p.data = p.data - self.lr * (update + self.weight_decay * p.data)
            # Update the EMA — uses β₂, not β₁.
            self.m[i] = self.beta2 * self.m[i] + (1.0 - self.beta2) * g

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
