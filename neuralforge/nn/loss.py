"""Loss function modules.

Numerically stable implementations:
  - ``CrossEntropyLoss`` is computed as ``-mean(log_softmax(logits)[targets])``
    rather than separately computing softmax + log, which would overflow for
    large logits. This is the formulation PyTorch and JAX use.
  - ``BCEWithLogitsLoss`` similarly fuses sigmoid + log via ``log(1+exp(-|x|))``
    for stability.
"""
from __future__ import annotations

import numpy as np

from neuralforge.nn.module import Module
from neuralforge.tensor import Tensor


class MSELoss(Module):
    """Mean squared error: mean((pred - target)^2)."""

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if not isinstance(target, Tensor):
            target = Tensor(target)
        diff = pred - target
        return (diff * diff).mean()


class CrossEntropyLoss(Module):
    """Multi-class cross-entropy on raw logits.

    Inputs
    ------
    logits : Tensor of shape (N, C)  -- unnormalized scores
    target : 1-D array-like of integer class labels in [0, C)
    """

    def forward(self, logits: Tensor, target) -> Tensor:
        log_probs = logits.log_softmax(axis=-1)            # (N, C)
        target_arr = target.data.astype(np.int64) if isinstance(target, Tensor) else np.asarray(target, dtype=np.int64)
        N = logits.shape[0]
        # Gather log_probs[i, target[i]] for each i. We do this with an
        # explicit construction so the autograd traces it cleanly.
        idx = (np.arange(N), target_arr)
        nll = -log_probs[idx]                              # (N,)
        return nll.mean()


class BCEWithLogitsLoss(Module):
    """Binary cross-entropy on raw logits — numerically stable.

    Identity used:  log(1 + exp(-|x|)) + max(0, -x*sign) form,
    expanded out to  max(x,0) - x*y + log(1+exp(-|x|)).
    """

    def forward(self, logits: Tensor, target) -> Tensor:
        if not isinstance(target, Tensor):
            target = Tensor(target)
        # Use the Tensor primitives so this is differentiable end-to-end.
        # loss = max(x, 0) - x*y + log(1 + exp(-|x|))
        #      = relu(x) - x*y + log(1 + exp(-|x|))
        # We approximate |x| = relu(x) + relu(-x) to keep it autograd-friendly.
        abs_x = logits.relu() + (-logits).relu()
        log_term = ((-abs_x).exp() + 1.0).log()
        loss = logits.relu() - logits * target + log_term
        return loss.mean()
