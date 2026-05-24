"""Llama-style transformer block: RMSNorm + Grouped-Query Attention with
RoPE and an optional KV cache + SwiGLU FFN.

This is the architecture that ships in production today (Llama 1/2/3,
Mistral, Mixtral, Gemma 1/2, Qwen 2, DeepSeek). Putting all four pieces
into one module makes it easy to compare against the classical
``TransformerBlock`` in ``attention.py`` and see exactly what changed.

What's different from a 2017-vintage transformer
------------------------------------------------

==========================  ==============================  ====================================
Component                   Vaswani (2017) / GPT-2          Llama (2023+)
==========================  ==============================  ====================================
Normalization               LayerNorm with learnable bias   RMSNorm, weight only
Position info               sinusoidal / learned PE         RoPE inside attention
Attention                   MHA (num_kv = num_heads)        GQA (num_kv < num_heads)
FFN                         ``Linear → GELU → Linear``      SwiGLU (three matrices, gated)
FFN dim multiplier          4.0                             ~8/3 (with three matrices)
Biases                      yes, everywhere                 no biases (cheaper, no quality loss)
==========================  ==============================  ====================================

Grouped-Query Attention (Ainslie et al. 2023)
---------------------------------------------
In classical multi-head attention there are ``H`` query heads and ``H``
key/value heads. GQA introduces a third number ``H_kv ≤ H`` such that:

* Q has ``H`` heads.
* K, V have ``H_kv`` heads.
* Q heads in group ``g`` share the same K, V head.

When ``H_kv == H`` this is just MHA. When ``H_kv == 1`` it becomes
Multi-Query Attention (Shazeer 2019). The intermediate case (e.g.
Llama 2-70B uses ``H_kv = 8``, ``H = 64``) gives a 4–8× smaller KV cache
with negligible quality loss — the headline finding of the GQA paper.

KV cache
--------
During autoregressive generation, the K and V tensors for tokens
``[0..t-1]`` don't change when we generate token ``t``. The KV cache
stores them and only computes K, V for the new token. The cost of
generating ``N`` tokens drops from ``O(N²)`` to ``O(N)`` matmuls.

Our cache API: ``forward()`` accepts an optional ``cache`` dict with keys
``'k'`` and ``'v'``. If present, the new K, V are concatenated onto the
cached ones, and the cache is updated in place. If absent, the call is a
plain prefill / training-time forward.
"""
from __future__ import annotations

import math
from typing import Optional, TypedDict

import numpy as np

from neuralforge.nn.module import Module
from neuralforge.nn.linear import Linear
from neuralforge.nn.normalization import RMSNorm
from neuralforge.nn.embedding import Embedding
from neuralforge.nn.ffn import SwiGLU
from neuralforge.nn.positional import RotaryEmbedding
from neuralforge.tensor import Tensor, cat


class KVCache(TypedDict, total=False):
    """Per-layer KV cache. Stored as Tensors so we can re-cat with autograd
    disabled at the leaves — see ``GroupedQueryAttention.forward``.
    """
    k: Tensor
    v: Tensor


class GroupedQueryAttention(Module):
    """Grouped-Query Attention with RoPE and an optional KV cache.

    Shape conventions
    -----------------
    Input ``x``: ``(B, T_new, D)``
    After projections and head reshape:
        Q: ``(B, H_q,  T_new,    head_dim)``
        K: ``(B, H_kv, T_total,  head_dim)``  # T_total = cache_len + T_new
        V: ``(B, H_kv, T_total,  head_dim)``
    After K, V repeat to match Q heads:
        K, V: ``(B, H_q, T_total, head_dim)``
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        max_seq_len: int = 4096,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads (GQA grouping)")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        # Number of Q heads per KV head.
        self.heads_per_group = num_heads // num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Biasless projections — Llama convention.
        self.q_proj = Linear(embed_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = Linear(embed_dim, embed_dim, bias=False)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    @staticmethod
    def _split_heads(x: Tensor, num_heads: int, head_dim: int) -> Tensor:
        # (B, T, num_heads * head_dim) → (B, num_heads, T, head_dim)
        B, T, _ = x.shape
        x = x.reshape(B, T, num_heads, head_dim)
        return x.transpose(0, 2, 1, 3)

    @staticmethod
    def _merge_heads(x: Tensor) -> Tensor:
        # (B, H, T, head_dim) → (B, T, H * head_dim)
        B, H, T, hd = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, H * hd)

    def _repeat_kv(self, x: Tensor) -> Tensor:
        """Expand K or V from H_kv heads to H_q heads by repeating each head
        ``heads_per_group`` times. Done with reshape + broadcast, no copy.
        """
        if self.heads_per_group == 1:
            return x  # MHA case, no expansion needed.
        B, H_kv, T, hd = x.shape
        # (B, H_kv, T, hd) → (B, H_kv, 1, T, hd) → broadcast → (B, H_kv, G, T, hd)
        x = x.reshape(B, H_kv, 1, T, hd)
        # Allocate the expanded version. We could broadcast but the downstream
        # matmul wants concrete shapes; use a tile via the data array.
        expanded = np.broadcast_to(x.data, (B, H_kv, self.heads_per_group, T, hd)).copy()
        # Wrap and route gradient back through the reshape we just did.
        if x.requires_grad:
            # Sum over the broadcast (group) axis on backward.
            def grad_fn(g: np.ndarray) -> None:
                # g: (B, H_kv, G, T, hd) → (B, H_kv, 1, T, hd)
                Tensor._accumulate(x, g.sum(axis=2, keepdims=True))
            out = Tensor(expanded, True, grad_fn, (x,))
        else:
            out = Tensor(expanded)
        return out.reshape(B, H_kv * self.heads_per_group, T, hd)

    def forward(
        self,
        x: Tensor,
        causal: bool = True,
        cache: Optional[KVCache] = None,
    ) -> Tensor:
        B, T_new, _ = x.shape

        q = self._split_heads(self.q_proj(x), self.num_heads, self.head_dim)
        k = self._split_heads(self.k_proj(x), self.num_kv_heads, self.head_dim)
        v = self._split_heads(self.v_proj(x), self.num_kv_heads, self.head_dim)

        # RoPE — applied to Q and K only (not V).
        offset = 0
        if cache is not None and "k" in cache:
            offset = cache["k"].shape[2]
        q = self.rope.apply(q, offset=offset)
        k = self.rope.apply(k, offset=offset)

        # KV cache concatenation.
        if cache is not None:
            if "k" in cache:
                k = cat([cache["k"], k], axis=2)
                v = cat([cache["v"], v], axis=2)
            cache["k"] = k
            cache["v"] = v

        T_total = k.shape[2]

        # Repeat K, V to match Q's head count for GQA.
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        # Scaled dot-product attention.
        # scores: (B, H, T_new, T_total)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale

        if causal:
            # Causal mask: a query at position (offset + i) can attend to keys
            # at positions [0, offset + i]. With a cache, queries see all cached
            # positions plus the prefix of new ones up to themselves.
            mask = np.zeros((T_new, T_total), dtype=np.float64)
            for i in range(T_new):
                # forbid keys strictly after this query's absolute position
                allowed_up_to = offset + i  # inclusive
                mask[i, allowed_up_to + 1:] = -1e9
            scores = scores + Tensor(mask[None, None, :, :])

        attn = scores.softmax(axis=-1)
        out = attn @ v  # (B, H, T_new, head_dim)
        out = self._merge_heads(out)
        return self.o_proj(out)


class LlamaBlock(Module):
    """One Llama-style decoder layer: pre-RMSNorm + GQA + residual,
    pre-RMSNorm + SwiGLU + residual.

    .. code-block:: text

       x ─►─ RMSNorm ─►─ GQA(+RoPE,+KV cache) ─┬─►─ RMSNorm ─►─ SwiGLU ─┬─►─ out
        ╰────────────────────────────────────►─┘─────────────────────►─┘
                              residual                  residual

    No dropout in modern Llama-style models — they rely on data scale and
    weight decay instead. (Adding dropout here as a parameter would be a
    50% bigger module for negligible gain at the scales these recipes
    target.)
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        ffn_hidden_dim: Optional[int] = None,
        max_seq_len: int = 4096,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim)
        self.attn = GroupedQueryAttention(
            embed_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
        )
        self.ffn_norm = RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, hidden_dim=ffn_hidden_dim)

    def forward(
        self,
        x: Tensor,
        causal: bool = True,
        cache: Optional[KVCache] = None,
    ) -> Tensor:
        x = x + self.attn(self.attn_norm(x), causal=causal, cache=cache)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LlamaForCausalLM(Module):
    """A small Llama-style decoder-only model for causal language modeling.

    Architecture:
        token_embedding(V → D)
        N × LlamaBlock(D, H, H_kv, ffn_hidden)
        RMSNorm(D)
        lm_head(D → V)  — weight-tied to the token embedding (Press & Wolf 2017)

    Parameters
    ----------
    vocab_size, embed_dim, num_layers, num_heads, num_kv_heads, max_seq_len :
        Standard transformer hyperparameters.
    tie_embeddings :
        If True (default), the output projection shares weights with the
        input embedding. Standard in small Llama-style models; matches
        Llama 1's 7B and is the right call when ``embed_dim`` is small.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        ffn_hidden_dim: Optional[int] = None,
        max_seq_len: int = 4096,
        rope_base: float = 10000.0,
        tie_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.tie_embeddings = tie_embeddings

        self.embed = Embedding(vocab_size, embed_dim)
        for i in range(num_layers):
            setattr(
                self,
                f"layer_{i}",
                LlamaBlock(
                    embed_dim,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    ffn_hidden_dim=ffn_hidden_dim,
                    max_seq_len=max_seq_len,
                    rope_base=rope_base,
                ),
            )
        self.final_norm = RMSNorm(embed_dim)
        if not tie_embeddings:
            self.lm_head = Linear(embed_dim, vocab_size, bias=False)

    def _layers(self):
        return [getattr(self, f"layer_{i}") for i in range(self.num_layers)]

    def init_cache(self, num_layers: Optional[int] = None) -> list[KVCache]:
        """Allocate an empty KV cache, one dict per layer."""
        n = num_layers if num_layers is not None else self.num_layers
        return [KVCache() for _ in range(n)]

    def forward(
        self,
        token_ids: Tensor,
        causal: bool = True,
        cache: Optional[list[KVCache]] = None,
    ) -> Tensor:
        """Forward pass returning logits of shape ``(B, T, vocab_size)``.

        Parameters
        ----------
        token_ids
            Integer token ids as a Tensor of shape ``(B, T)``. (Floats
            work too — Embedding casts internally.)
        cache
            Optional list of per-layer KV caches. If passed and non-empty,
            this is treated as a *decoding step*: only the new tokens are
            run through, and the cache is updated in place.
        """
        h = self.embed(token_ids)
        layers = self._layers()
        for i, layer in enumerate(layers):
            layer_cache = cache[i] if cache is not None else None
            h = layer(h, causal=causal, cache=layer_cache)
        h = self.final_norm(h)
        if self.tie_embeddings:
            # Weight-tied output projection: logits = h @ embed.weight.T
            return h @ self.embed.weight.transpose(1, 0)
        return self.lm_head(h)
