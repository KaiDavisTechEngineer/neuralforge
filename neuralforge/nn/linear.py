"""Fully-connected layer with proper weight initialization."""
from __future__ import annotations

import math
import numpy as np

from neuralforge.nn.module import Module, Parameter
from neuralforge.tensor import Tensor


class Linear(Module):
    """Affine transformation: y = x @ W^T + b.

    Initialization follows He / Kaiming uniform — the same default PyTorch uses
    for ``nn.Linear``. This keeps the variance of activations roughly constant
    through the depth of a ReLU network (He et al. 2015).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming uniform: bound = sqrt(6 / fan_in)  (Kaiming init for ReLU)
        bound = math.sqrt(6.0 / in_features)
        weight_data = np.random.uniform(-bound, bound, (out_features, in_features))
        self.weight = Parameter(weight_data)

        if bias:
            bias_bound = 1.0 / math.sqrt(in_features)
            self.bias = Parameter(np.random.uniform(-bias_bound, bias_bound, (out_features,)))
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        # PyTorch convention: weight has shape (out, in), input (..., in).
        out = x @ self.weight.transpose()
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None})"
