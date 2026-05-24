"""Multi-head self-attention and a complete transformer encoder block.

The implementation follows ``Attention is All You Need`` (Vaswani et al. 2017)
with the modern pre-norm placement (Xiong et al. 2020), which converges more
reliably than post-norm during training.

Shapes follow the convention used by HuggingFace transformers:
   batch_size (B) × sequence_length (T) × embedding_dim (D)
"""
from __future__ import annotations

import math
import numpy as np

from neuralforge.nn.module import Module
from neuralforge.nn.linear import Linear
from neuralforge.nn.normalization import LayerNorm
from neuralforge.nn.activations import GELU
from neuralforge.nn.dropout import Dropout
from neuralforge.tensor import Tensor


class MultiHeadAttention(Module):
    """Scaled-dot-product multi-head self-attention.

    Forward pass for input ``X`` of shape (B, T, D):
        Q = X @ W_q,  K = X @ W_k,  V = X @ W_v       (each (B, T, D))
        Reshape into (B, num_heads, T, head_dim).
        scores = Q @ K^T / sqrt(head_dim)              (B, H, T, T)
        attn  = softmax(scores + mask)                 (B, H, T, T)
        out   = attn @ V                               (B, H, T, head_dim)
        Reshape -> (B, T, D); project with W_o.

    The optional causal mask makes this a *decoder-style* self-attention
    suitable for autoregressive language modeling (each position attends
    only to itself and earlier positions).
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        # Three separate projections kept as separate Linear modules for clarity.
        # (Real impls fuse them into one (embed_dim, 3*embed_dim) matmul.)
        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(embed_dim, embed_dim)
        self.v_proj = Linear(embed_dim, embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)
        self.dropout = Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def _split_heads(self, x: Tensor) -> Tensor:
        # (B, T, D) -> (B, H, T, head_dim)
        B, T, D = x.shape
        x = x.reshape(B, T, self.num_heads, self.head_dim)
        return x.transpose(0, 2, 1, 3)

    def _merge_heads(self, x: Tensor) -> Tensor:
        # (B, H, T, head_dim) -> (B, T, D)
        B, H, T, hd = x.shape
        x = x.transpose(0, 2, 1, 3)
        return x.reshape(B, T, H * hd)

    def forward(self, x: Tensor, causal: bool = False) -> Tensor:
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        # scores = q @ k^T / sqrt(d_k)
        # (B, H, T, hd) @ (B, H, hd, T) -> (B, H, T, T)
        k_T = k.transpose(0, 1, 3, 2)
        scores = (q @ k_T) * self.scale

        if causal:
            T = x.shape[1]
            # Add -inf to upper triangle to mask future tokens.
            mask = np.triu(np.full((T, T), -1e9), k=1)
            scores = scores + Tensor(mask)

        attn = scores.softmax(axis=-1)
        attn = self.dropout(attn)

        out = attn @ v                       # (B, H, T, hd)
        out = self._merge_heads(out)         # (B, T, D)
        return self.out_proj(out)


class TransformerBlock(Module):
    r"""One encoder/decoder block with pre-norm residual connections.

      x -> LayerNorm -> Attention --+--> LayerNorm -> MLP --+--> output
       \__________________________/     \________________/
              residual                       residual

    Pre-norm (LayerNorm before each sublayer) is the modern default — it's
    what GPT-2/3 and Llama use, and trains more stably than post-norm at
    depth without warmup tricks.
    """

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int,
                 dropout: float = 0.1, causal: bool = False) -> None:
        super().__init__()
        self.causal = causal
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout=dropout)
        self.ln2 = LayerNorm(embed_dim)
        self.ff1 = Linear(embed_dim, ff_dim)
        self.act = GELU()
        self.ff2 = Linear(ff_dim, embed_dim)
        self.dropout = Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dropout(self.attn(self.ln1(x), causal=self.causal))
        x = x + self.dropout(self.ff2(self.act(self.ff1(self.ln2(x)))))
        return x
