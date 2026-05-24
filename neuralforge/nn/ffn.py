"""SwiGLU feed-forward network (Shazeer 2020; used in PaLM, LLaMA 1/2/3,
Mistral, Gemma).

The classical transformer FFN is::

    FFN(x) = act(x W_1 + b_1) W_2 + b_2

with ``act = ReLU`` (Vaswani 2017) or ``act = GELU`` (BERT, GPT-2). SwiGLU
replaces it with a *gated* variant::

    FFN(x) = ( SiLU(x W_gate)  *  (x W_up) )  W_down

There are now **three** projections instead of two, and the activation is
applied to a *gate* multiplied elementwise with an *up*-projected feature
vector. The intuition: SiLU(x W_gate) is a learned, smooth, per-feature
gating signal that modulates the linear up-projection. This is the same
GLU pattern as Dauphin's "Language Modeling with Gated Convolutional
Networks" (2017), with SiLU as the smooth activation.

**Hidden-dim convention.** To keep the parameter count comparable to the
classical 4D MLP after adding the third matrix, Llama-style models use
``hidden_dim ≈ 8/3 * embed_dim`` (rounded to a multiple of 64 for hardware
efficiency). Our default follows that convention.

**Why it wins ablations.** The original GLU paper (Dauphin 2017) and
Shazeer's 2020 "GLU Variants Improve Transformer" paper compare GeGLU,
SwiGLU, ReGLU, and several others across PILE pre-training. SwiGLU
consistently beats vanilla MLPs at matched parameter and FLOP counts.
Every major open LLM released after 2022 ships SwiGLU.
"""
from __future__ import annotations

from neuralforge.nn.module import Module
from neuralforge.nn.linear import Linear
from neuralforge.tensor import Tensor


def _default_hidden(embed_dim: int) -> int:
    """Compute hidden_dim ≈ (8/3) * embed_dim, rounded to a multiple of 64.

    This is the convention Llama uses to keep the parameter count of the
    3-matrix SwiGLU comparable to a classical 4D MLP, while still mapping
    cleanly onto GPU tile sizes.
    """
    target = int(8 * embed_dim / 3)
    return ((target + 63) // 64) * 64


class SwiGLU(Module):
    """Gated feed-forward block.

    Forward:
        gate = x @ W_gate                   # (B, T, hidden)
        up   = x @ W_up                     # (B, T, hidden)
        out  = (SiLU(gate) * up) @ W_down   # (B, T, embed_dim)

    All three matrices are biasless, matching the Llama/Mistral/Gemma
    convention. (Biases in the FFN cost parameters and have not been
    shown to help at scale.)
    """

    def __init__(self, embed_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = _default_hidden(embed_dim)
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.gate_proj = Linear(embed_dim, hidden_dim, bias=False)
        self.up_proj = Linear(embed_dim, hidden_dim, bias=False)
        self.down_proj = Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        # SiLU(gate) * up — elementwise. The gate squashes the up signal.
        gated = (gate * gate.sigmoid()) * up
        return self.down_proj(gated)
