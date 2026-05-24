"""Adam (Kingma & Ba 2014) and AdamW (Loshchilov & Hutter 2017).

The difference between Adam-with-weight-decay and AdamW is subtle but real:
  - In classical Adam, weight decay enters as ``g + wd * w`` *before* the
    adaptive update — meaning it's scaled by the second-moment estimate.
    This couples the effective regularization strength to per-parameter
    gradient magnitudes, which is empirically bad.
  - In AdamW, the decay is applied *after* the adaptive step, so it's a
    true ℓ₂ shrinkage on the weights. This is now the default in modern
    transformer training (it's what HuggingFace, Llama, and GPT use).
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

from neuralforge.tensor import Tensor


class Adam:
    """Adam optimizer with bias correction.

    State per parameter:
        m_t = beta1 * m_{t-1} + (1-beta1) * g_t        # 1st moment
        v_t = beta2 * v_{t-1} + (1-beta2) * g_t^2      # 2nd moment
        m_hat = m_t / (1 - beta1^t)                    # bias correction
        v_hat = v_t / (1 - beta2^t)
        w_t = w_{t-1} - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, params: Iterable[Tensor], lr: float = 1e-3,
                 betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0) -> None:
        self.params: List[Tensor] = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay > 0:
                g = g + self.weight_decay * p.data  # classical Adam coupling
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p.data = p.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class AdamW(Adam):
    """Decoupled weight decay variant (Loshchilov & Hutter 2017)."""

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            # Adaptive update *and* decoupled weight decay applied separately.
            p.data = p.data - self.lr * (m_hat / (np.sqrt(v_hat) + self.eps)
                                          + self.weight_decay * p.data)
