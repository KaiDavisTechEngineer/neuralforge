"""Activation modules — thin wrappers around the Tensor primitives so they
fit into ``Sequential`` and the module tree.
"""
from __future__ import annotations

import numpy as np

from neuralforge.nn.module import Module
from neuralforge.tensor import Tensor


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Softmax(Module):
    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(axis=self.axis)


class GELU(Module):
    """Gaussian Error Linear Unit (tanh approximation, Hendrycks & Gimpel 2016).

    Used in BERT, GPT-2, and modern transformer architectures. The tanh
    approximation is faster than the exact erf-based version and is what
    the GPT-2 paper actually uses.
    """

    def forward(self, x: Tensor) -> Tensor:
        # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        c = np.sqrt(2.0 / np.pi)
        inner = (x + (x ** 3) * 0.044715) * c
        return x * 0.5 * (inner.tanh() + 1.0)


class SiLU(Module):
    r"""Sigmoid Linear Unit / Swish (Elfwing 2017, Ramachandran 2017).

    .. math::
        \mathrm{SiLU}(x) = x \cdot \sigma(x)

    SiLU is the gate inside the **SwiGLU** feed-forward block used by every
    modern LLM since PaLM (Shazeer 2020). On its own it's smoother and very
    slightly better than GELU; the real reason it matters is that SwiGLU
    needs a smooth, unbounded-above gating function and SiLU is the standard
    choice.
    """

    def forward(self, x: Tensor) -> Tensor:
        return x * x.sigmoid()
