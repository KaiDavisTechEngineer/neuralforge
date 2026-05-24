"""Inverted dropout — scaling at train time so inference needs no change."""
from __future__ import annotations

import numpy as np

from neuralforge.nn.module import Module
from neuralforge.tensor import Tensor


class Dropout(Module):
    """Set each element to zero with probability ``p``, scale survivors by 1/(1-p).

    The 1/(1-p) scaling at train time means we can leave the network alone at
    inference (which is why this is called *inverted* dropout). Active only
    when ``self.training`` is True.
    """

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        assert 0.0 <= p < 1.0
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep_prob = 1.0 - self.p
        mask = (np.random.rand(*x.data.shape) < keep_prob).astype(np.float64) / keep_prob
        # Multiplying by a constant Tensor keeps the gradient flowing through x.
        return x * Tensor(mask)
