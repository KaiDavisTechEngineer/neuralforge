"""Stochastic Gradient Descent with optional momentum and weight decay."""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

from neuralforge.tensor import Tensor


class SGD:
    """SGD with classical momentum (Sutskever et al. 2013 formulation).

    Update rule with momentum ``mu`` and weight decay ``wd``:
        g_t' = g_t + wd * w_{t-1}
        v_t  = mu * v_{t-1} + g_t'
        w_t  = w_{t-1} - lr * v_t
    """

    def __init__(self, params: Iterable[Tensor], lr: float = 1e-2,
                 momentum: float = 0.0, weight_decay: float = 0.0) -> None:
        self.params: List[Tensor] = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        # Per-parameter velocity buffer for momentum.
        self.velocities = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay > 0:
                g = g + self.weight_decay * p.data
            if self.momentum > 0:
                self.velocities[i] = self.momentum * self.velocities[i] + g
                update = self.velocities[i]
            else:
                update = g
            p.data = p.data - self.lr * update

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
