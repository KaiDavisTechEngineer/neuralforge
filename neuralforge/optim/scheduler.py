"""Learning rate schedulers."""
from __future__ import annotations

import math


class _BaseScheduler:
    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.step_count = 0

    def step(self) -> None:
        self.step_count += 1
        self.optimizer.lr = self._compute_lr()

    def _compute_lr(self) -> float:
        raise NotImplementedError


class StepLR(_BaseScheduler):
    """Decay LR by ``gamma`` every ``step_size`` steps."""

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1) -> None:
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma = gamma

    def _compute_lr(self) -> float:
        return self.base_lr * (self.gamma ** (self.step_count // self.step_size))


class CosineAnnealingLR(_BaseScheduler):
    """Cosine annealing from ``base_lr`` down to ``eta_min`` over ``T_max`` steps."""

    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0) -> None:
        super().__init__(optimizer)
        self.T_max = T_max
        self.eta_min = eta_min

    def _compute_lr(self) -> float:
        progress = min(self.step_count, self.T_max) / self.T_max
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * progress))


class WarmupCosineSchedule(_BaseScheduler):
    """Linear warmup for ``warmup_steps`` followed by cosine decay.

    This is the standard schedule used in GPT-2/3 and BERT pretraining.
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 min_lr_ratio: float = 0.1) -> None:
        super().__init__(optimizer)
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio

    def _compute_lr(self) -> float:
        if self.step_count < self.warmup_steps:
            return self.base_lr * self.step_count / max(1, self.warmup_steps)
        # Cosine decay from base_lr to base_lr * min_lr_ratio.
        progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(progress, 1.0)
        cos = 0.5 * (1 + math.cos(math.pi * progress))
        return self.base_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * cos)


class WarmupStableDecay(_BaseScheduler):
    r"""Warmup-Stable-Decay schedule (Hu et al. 2024, *MiniCPM*).

    Three phases:

    1. **Warmup** for ``warmup_steps``: linear ramp from 0 to ``base_lr``.
    2. **Stable** for the middle ``total_steps − warmup_steps − decay_steps``
       steps: hold ``base_lr`` constant.
    3. **Decay** for the final ``decay_steps``: cosine decay (or linear, set
       via ``decay_type``) from ``base_lr`` down to ``base_lr * min_lr_ratio``.

    Why this beats cosine
    ---------------------
    The cosine schedule needs to know ``total_steps`` up front. If you decide
    mid-run to train longer, you cannot extend cleanly — the new tail of the
    schedule was already encoded into the early decay. With WSD you can keep
    training in the stable phase indefinitely and only commit to a total step
    count when you decide to start decaying. This is what makes continuous
    pretraining (e.g. on a streaming web corpus) tractable.

    Empirically (Hu et al. 2024 + several follow-ups including the OLMo and
    DCLM papers), WSD matches or slightly beats cosine on final loss while
    making the *intermediate* checkpoints more useful — the stable-phase
    checkpoints are good models in their own right, whereas cosine's
    mid-training checkpoints sit at unhelpful intermediate LRs.

    Parameters
    ----------
    optimizer
        Optimizer whose ``lr`` attribute will be updated.
    warmup_steps
        Linear warmup duration.
    total_steps
        Total schedule length. The stable phase runs from ``warmup_steps``
        until ``total_steps - decay_steps``.
    decay_steps
        Length of the final decay phase.
    min_lr_ratio
        End-of-decay LR as a fraction of ``base_lr``.
    decay_type
        ``"cosine"`` (default) or ``"linear"``.
    """

    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        total_steps: int,
        decay_steps: int,
        min_lr_ratio: float = 0.0,
        decay_type: str = "cosine",
    ) -> None:
        super().__init__(optimizer)
        if warmup_steps + decay_steps > total_steps:
            raise ValueError("warmup_steps + decay_steps must be <= total_steps")
        if decay_type not in {"cosine", "linear"}:
            raise ValueError("decay_type must be 'cosine' or 'linear'")
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.decay_steps = decay_steps
        self.min_lr_ratio = min_lr_ratio
        self.decay_type = decay_type
        self.stable_end = total_steps - decay_steps

    def _compute_lr(self) -> float:
        s = self.step_count
        if s < self.warmup_steps:
            return self.base_lr * s / max(1, self.warmup_steps)
        if s < self.stable_end:
            return self.base_lr
        # Decay phase.
        progress = (s - self.stable_end) / max(1, self.decay_steps)
        progress = min(progress, 1.0)
        if self.decay_type == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            factor = 1.0 - progress
        return self.base_lr * (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * factor)
