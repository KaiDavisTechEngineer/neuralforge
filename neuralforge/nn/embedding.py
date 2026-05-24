"""Embedding layer — a learnable lookup table mapping integer tokens to vectors."""
from __future__ import annotations

import numpy as np

from neuralforge.nn.module import Module, Parameter
from neuralforge.tensor import Tensor


class Embedding(Module):
    """Lookup table of size (num_embeddings, embedding_dim).

    Forward takes integer indices and returns the corresponding rows.
    Used as the input layer of every NLP model.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # PyTorch uses N(0, 1) init for Embedding by default.
        self.weight = Parameter(np.random.randn(num_embeddings, embedding_dim))

    def forward(self, indices) -> Tensor:
        # Allow either np.ndarray or Tensor of integer indices.
        idx = indices.data.astype(np.int64) if isinstance(indices, Tensor) else np.asarray(indices, dtype=np.int64)
        out_data = self.weight.data[idx]

        w_ref = self.weight
        requires = w_ref.requires_grad

        def grad_fn(g: np.ndarray) -> None:
            # Scatter-add gradients back to the embedding table.
            dw = np.zeros_like(w_ref.data)
            np.add.at(dw, idx, g)
            Tensor._accumulate(w_ref, dw)

        return Tensor(out_data, requires, grad_fn if requires else None,
                      (w_ref,) if requires else ())
