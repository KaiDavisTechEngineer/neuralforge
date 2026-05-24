"""NeuralForge — a from-scratch deep learning framework built on NumPy.

Public API mirrors PyTorch closely so projects port over with minimal effort:

    import neuralforge as nf
    import neuralforge.nn as nn
    import neuralforge.optim as optim

    x = nf.randn(32, 784, requires_grad=False)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss = nn.CrossEntropyLoss()(model(x), labels)
    loss.backward(); opt.step()

Version 0.2 adds the modern LLM primitive set: RMSNorm, SwiGLU, RoPE,
Grouped-Query Attention with KV cache, the Lion optimizer, the WSD
learning-rate schedule, and an inference module with temperature/top-k/
top-p/min-p sampling.
"""
from neuralforge.tensor import (
    Tensor, tensor, zeros, ones, randn, arange, cat, stack,
)
from neuralforge import nn, optim, data, inference
from neuralforge.functional import gradcheck

__version__ = "0.2.0"
__all__ = [
    "Tensor", "tensor", "zeros", "ones", "randn", "arange", "cat", "stack",
    "nn", "optim", "data", "inference", "gradcheck",
]
