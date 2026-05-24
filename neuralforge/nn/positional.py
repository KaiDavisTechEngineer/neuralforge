r"""Rotary Position Embeddings (Su et al. 2021, *RoFormer*).

Used by GPT-NeoX, LLaMA 1/2/3, Mistral, Gemma, Qwen, DeepSeek, Falcon, and
essentially every open LLM released after 2022. RoPE has decisively replaced
both sinusoidal (Vaswani 2017) and learned positional embeddings.

The idea in one paragraph
--------------------------
Take a pair of features ``(x_0, x_1)`` and interpret them as the real and
imaginary parts of a complex number ``z = x_0 + i x_1``. Rotating ``z`` by
an angle ``mθ`` (where ``m`` is the token's position and ``θ`` is a
frequency that depends on which feature pair we're in) gives a new pair.
Applied to **Q and K**, this has a remarkable algebraic consequence: the
dot product ``q_m · k_n`` after rotation depends only on the *relative*
position ``m − n``, not on absolute positions. So a model trained with
RoPE generalizes naturally to relative offsets it never saw at training
time, with no learned position table required.

The frequency schedule is the same one Vaswani used for sinusoidal
embeddings:

.. math::
   \theta_i = \mathrm{base}^{-2i/d},\quad i \in [0, d/2)

with ``base = 10000`` by default. Modern long-context extensions
(``YaRN``, ``NTK-aware scaling``, ``LongRoPE``) change this schedule;
we keep the original here for clarity.

Implementation
--------------
We use the **half-rotation** convention (Llama style): the head dimension
is split into two halves ``[x_first, x_second]``, and the rotation is

.. code-block:: text

   x_first'  = x_first  * cos − x_second * sin
   x_second' = x_second * cos + x_first  * sin

This is mathematically equivalent to the paired-adjacent convention used
by the original paper, after a fixed permutation of the head dimensions.
It's the implementation HuggingFace ``transformers`` ships and what every
Llama checkpoint expects.
"""
from __future__ import annotations

import numpy as np

from neuralforge.nn.module import Module
from neuralforge.tensor import Tensor, cat


class RotaryEmbedding(Module):
    """Precomputes cos/sin tables and rotates (B, H, T, head_dim) tensors.

    Parameters
    ----------
    head_dim
        Per-head dimension. Must be even — RoPE rotates *pairs* of features.
    max_seq_len
        Maximum context length to precompute the table for.
    base
        Frequency base. 10,000 is the original value; larger bases (e.g.
        500,000 in Llama 3) extend the effective context length.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        # θ_i = base^(-2i/d), i ∈ [0, d/2)
        inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
        # positions × frequencies
        t = np.arange(max_seq_len, dtype=np.float64)
        freqs = np.outer(t, inv_freq)  # (max_seq_len, head_dim/2)
        # Store as plain numpy — these are constants, not parameters.
        self.cos_cached = np.cos(freqs)
        self.sin_cached = np.sin(freqs)

    def _slice(self, T: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
        if offset + T > self.max_seq_len:
            raise ValueError(
                f"RotaryEmbedding: requested positions {offset}..{offset+T} "
                f"exceed precomputed max_seq_len={self.max_seq_len}"
            )
        cos = self.cos_cached[offset:offset + T]  # (T, head_dim/2)
        sin = self.sin_cached[offset:offset + T]
        return cos, sin

    def apply(self, x: Tensor, offset: int = 0) -> Tensor:
        """Rotate the last dimension of ``x`` (shape ``(B, H, T, head_dim)``).

        Parameters
        ----------
        x
            Query or key tensor.
        offset
            Position offset — needed when generating with a KV cache so that
            new tokens get rotated by their *absolute* positions, not by
            positions starting from 0.
        """
        B, H, T, D = x.shape
        if D != self.head_dim:
            raise ValueError(
                f"RotaryEmbedding: last dim {D} != head_dim {self.head_dim}"
            )
        half = D // 2
        cos, sin = self._slice(T, offset)
        # Broadcast cos/sin to (1, 1, T, half) so they line up with (B, H, T, half).
        cos_t = Tensor(cos[None, None, :, :])
        sin_t = Tensor(sin[None, None, :, :])

        x_first = x[..., :half]
        x_second = x[..., half:]
        rot_first = x_first * cos_t - x_second * sin_t
        rot_second = x_second * cos_t + x_first * sin_t
        return cat([rot_first, rot_second], axis=-1)
