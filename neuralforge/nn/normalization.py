"""Normalization layers: BatchNorm1d and LayerNorm.

Why both? They serve different niches in modern architectures:
  - **BatchNorm** normalizes across the batch dimension. Works well for CNNs
    on image classification but breaks with tiny batches and is awkward at
    inference time (running statistics).
  - **LayerNorm** normalizes across the feature dimension *per sample*. It's
    independent of batch size, which is why every transformer (BERT, GPT,
    ViT) uses it instead of BatchNorm.
"""
from __future__ import annotations

import numpy as np

from neuralforge.nn.module import Module, Parameter
from neuralforge.tensor import Tensor


class BatchNorm1d(Module):
    """1D batch normalization for inputs of shape (N, num_features).

    During training: normalize using batch statistics, update running stats.
    During eval: normalize using running statistics (no train-time leakage).
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = Parameter(np.ones(num_features))   # gamma
        self.bias = Parameter(np.zeros(num_features))    # beta
        # Buffers (not learnable, but persist across train/eval).
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            mean = x.mean(axis=0, keepdims=True)
            # Var = E[(x-mean)^2]
            centered = x - mean
            var = (centered * centered).mean(axis=0, keepdims=True)
            # EMA update of running stats — done on raw arrays, no grad.
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean.data.squeeze(0)
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var.data.squeeze(0)
            x_hat = centered / (var + self.eps).sqrt()
        else:
            x_hat = (x - Tensor(self.running_mean)) / (Tensor(self.running_var + self.eps)).sqrt()
        return x_hat * self.weight + self.bias


class LayerNorm(Module):
    """Layer normalization (Ba, Kiros & Hinton 2016).

    Normalizes across the last ``len(normalized_shape)`` dimensions of the input.
    Unlike BatchNorm, this is identical at train and eval time and is the
    default in every modern transformer.
    """

    def __init__(self, normalized_shape, eps: float = 1e-5) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = Parameter(np.ones(normalized_shape))
        self.bias = Parameter(np.zeros(normalized_shape))

    def forward(self, x: Tensor) -> Tensor:
        # Normalize across the last D dimensions (D = len(normalized_shape)).
        axes = tuple(range(x.ndim - len(self.normalized_shape), x.ndim))
        mean = x.mean(axis=axes, keepdims=True)
        centered = x - mean
        var = (centered * centered).mean(axis=axes, keepdims=True)
        x_hat = centered / (var + self.eps).sqrt()
        return x_hat * self.weight + self.bias


class RMSNorm(Module):
    r"""Root Mean Square Layer Normalization (Zhang & Sennrich 2019).

    .. math::
        \mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \cdot g

    The crucial difference from LayerNorm is that RMSNorm drops mean-centering
    entirely. It only rescales by the root-mean-square magnitude. Empirically:

      * **Equally good or better** quality across language modeling, machine
        translation, and image classification benchmarks (Zhang & Sennrich's
        original ablation; replicated by every Llama paper since).
      * **~10–15% faster forward and backward** because there is no mean
        computation, no centering subtraction, and one fewer broadcast on the
        backward pass.
      * **No learnable bias** — modern LLMs (Llama 1/2/3, Mistral, Gemma, Qwen,
        DeepSeek) all use RMSNorm with weight only, matching this implementation.

    The conventional placement in modern decoder blocks is *pre-norm* on both
    the attention input and the FFN input — i.e. ``x + Attn(RMSNorm(x))`` —
    which is what ``LlamaBlock`` below uses.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        # Weight only — no bias. Initialized to ones so the first forward is
        # the identity rescaling (pure RMS, no learned scale yet).
        self.weight = Parameter(np.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        # mean of squares along the last dim
        ms = (x * x).mean(axis=-1, keepdims=True)
        x_hat = x / (ms + self.eps).sqrt()
        return x_hat * self.weight
