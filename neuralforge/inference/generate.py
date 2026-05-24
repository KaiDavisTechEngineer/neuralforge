"""Autoregressive generation with a KV cache.

This is the inference-side companion to ``LlamaForCausalLM``. The model
accepts an optional ``cache`` argument; when present, only the new tokens
need to be embedded and run through the layers — the past K, V matrices
are kept in the cache and reused.

Without a KV cache the cost of generating N tokens after a prompt of P
tokens is O((P + N)² · D) — quadratic in the *sum* because every step
recomputes attention over the full sequence. With a cache it drops to
O((P + N) · D) per generated token — linear in the absolute position.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from neuralforge.tensor import Tensor
from neuralforge.inference.sampling import sample_from_logits


def generate(
    model,
    prompt_ids: np.ndarray,
    *,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    eos_id: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Run an autoregressive generation loop.

    Parameters
    ----------
    model
        A ``LlamaForCausalLM`` (or any module with ``init_cache()`` and a
        ``forward(ids, cache=...)`` signature returning logits).
    prompt_ids
        Integer array of shape ``(T_prompt,)`` or ``(B, T_prompt)``.
    max_new_tokens
        Hard cap on how many tokens to generate. The loop terminates earlier
        if ``eos_id`` is sampled.
    temperature, top_k, top_p, min_p
        Sampling controls — see ``sampling.py`` for details.
    eos_id
        Optional end-of-sequence token id. If sampled, generation stops.
    rng
        Optional ``np.random.Generator`` for reproducibility.

    Returns
    -------
    np.ndarray
        Integer array containing the prompt followed by the generated tokens.
    """
    prompt_ids = np.asarray(prompt_ids)
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids[None, :]  # (1, T_prompt)
    B, T_prompt = prompt_ids.shape
    if B != 1:
        raise NotImplementedError(
            "Batched generation isn't supported in this minimal loop; "
            "process each prompt sequentially."
        )

    model.eval() if hasattr(model, "eval") else None
    cache = model.init_cache()

    # Prefill: run the prompt through the model in one shot.
    logits = model(Tensor(prompt_ids.astype(np.float64)), causal=True, cache=cache)
    # Take the logits at the last prompt position to predict the next token.
    next_logits = logits.data[0, -1, :]

    generated = list(prompt_ids[0])

    for _ in range(max_new_tokens):
        next_id = int(sample_from_logits(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            rng=rng,
        ))
        generated.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break
        # Decode one token at a time, using the cache.
        step_ids = np.array([[next_id]], dtype=np.float64)
        logits = model(Tensor(step_ids), causal=True, cache=cache)
        next_logits = logits.data[0, -1, :]

    return np.array(generated)
