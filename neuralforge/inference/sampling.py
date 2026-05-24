"""Sampling strategies for autoregressive generation.

Every method here takes raw logits (shape ``(vocab,)`` or ``(B, vocab)``) and
either filters them (returns logits with disallowed tokens set to ``-inf``)
or samples directly.

The flagship modern combination is **temperature + min-p** (Nguyen 2024),
which behaves better than top-p across a wide range of temperatures and is
what llama.cpp and vLLM now ship by default. We provide all of:

- ``apply_temperature(logits, T)`` — divide logits by T before softmax.
- ``top_k_filter(logits, k)`` — keep only the k largest logits.
- ``top_p_filter(logits, p)`` — keep the smallest set whose softmax sum ≥ p
  (Holtzman et al. 2019, *nucleus sampling*).
- ``min_p_filter(logits, p)`` — keep tokens with probability ≥ p × p_max,
  where p_max is the max softmax probability (Nguyen 2024).
- ``sample_from_logits(logits, **kwargs)`` — combined pipeline.

All operate on plain numpy arrays and are independent of the autograd —
sampling is a post-forward step.
"""
from __future__ import annotations

import numpy as np


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale logits by ``1/T``.

    * ``T = 1.0`` is a no-op.
    * ``T → 0`` collapses to argmax.
    * ``T → ∞`` approaches a uniform distribution.
    """
    if temperature <= 0:
        # Caller wants greedy; return a one-hot pseudo-logit pattern.
        out = np.full_like(logits, -np.inf)
        idx = np.argmax(logits, axis=-1)
        if logits.ndim == 1:
            out[idx] = 0.0
        else:
            np.put_along_axis(out, idx[..., None], 0.0, axis=-1)
        return out
    return logits / temperature


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """Keep only the top-k logits; set the rest to -inf.

    Operates along the last axis. ``k <= 0`` is a no-op (no filtering).
    """
    if k <= 0:
        return logits
    if k >= logits.shape[-1]:
        return logits
    # The k-th largest value along the last axis.
    threshold = np.partition(logits, -k, axis=-1)[..., -k:].min(axis=-1, keepdims=True)
    return np.where(logits < threshold, -np.inf, logits)


def top_p_filter(logits: np.ndarray, p: float) -> np.ndarray:
    """Nucleus sampling (Holtzman et al. 2019).

    Sort logits descending, accumulate softmax probabilities, and keep the
    smallest prefix whose cumulative probability is ≥ ``p``. Everything else
    is masked to -inf.

    * ``p = 1.0`` is a no-op.
    * ``p = 0.0`` is greedy (only the argmax survives).
    """
    if p >= 1.0:
        return logits
    if p <= 0.0:
        return apply_temperature(logits, 0.0)  # greedy short-circuit

    # Work on a numerically stable softmax.
    sorted_idx = np.argsort(-logits, axis=-1)  # descending
    sorted_logits = np.take_along_axis(logits, sorted_idx, axis=-1)
    shifted = sorted_logits - sorted_logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    cumprob = np.cumsum(probs, axis=-1)

    # Mark the *first* position where cumprob exceeds p; keep everything ≤ it.
    keep = cumprob - probs < p  # equivalent: cumprob_before <= p
    # Always keep the top-1, even if its probability already exceeds p.
    keep[..., 0] = True

    # Scatter the keep mask back to original order.
    keep_mask = np.zeros_like(logits, dtype=bool)
    np.put_along_axis(keep_mask, sorted_idx, keep, axis=-1)
    return np.where(keep_mask, logits, -np.inf)


def min_p_filter(logits: np.ndarray, p: float) -> np.ndarray:
    """Min-p sampling (Nguyen 2024).

    Compute the softmax probability of the most likely token (``p_max``) and
    keep every token whose probability is at least ``p × p_max``. Everything
    else is masked to -inf.

    The key advantage over top-p: the threshold scales with the model's
    confidence. When the model is confident (high p_max), the threshold is
    high and few tokens survive — preserving quality. When the model is
    uncertain (low p_max, e.g. an open-ended creative prompt), the threshold
    is low and more tokens survive — preserving diversity. Top-p's fixed
    cumulative-mass threshold doesn't have this adaptive property.

    * ``p = 0.0`` is a no-op.
    * ``p = 1.0`` is greedy.
    """
    if p <= 0.0:
        return logits
    # Numerically stable softmax.
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    threshold = p * probs.max(axis=-1, keepdims=True)
    return np.where(probs >= threshold, logits, -np.inf)


def sample_from_logits(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply the standard sampling pipeline and draw one token per row.

    Pipeline order (matters!): temperature → top-k → min-p → top-p →
    categorical sample. Min-p is applied **before** top-p because they
    interact: min-p prunes low-confidence tail, then top-p caps cumulative
    mass on what's left.

    Returns an int array of shape ``logits.shape[:-1]``.
    """
    rng = rng if rng is not None else np.random.default_rng()

    z = apply_temperature(logits, temperature)
    if top_k > 0:
        z = top_k_filter(z, top_k)
    if min_p > 0.0:
        z = min_p_filter(z, min_p)
    if top_p < 1.0:
        z = top_p_filter(z, top_p)

    # Numerically stable softmax.
    z = z - z.max(axis=-1, keepdims=True)
    probs = np.exp(z)
    probs = probs / probs.sum(axis=-1, keepdims=True)

    if probs.ndim == 1:
        return rng.choice(probs.shape[-1], p=probs)
    # Batched: sample independently per row.
    flat_probs = probs.reshape(-1, probs.shape[-1])
    out = np.array([rng.choice(flat_probs.shape[-1], p=flat_probs[i])
                    for i in range(flat_probs.shape[0])])
    return out.reshape(probs.shape[:-1])
