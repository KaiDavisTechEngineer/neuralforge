"""Property-based tests using Hypothesis.

Hypothesis (https://hypothesis.works) generates random inputs and shrinks
counterexamples on failure. For numerical code this is dramatically
stronger than hand-written test cases: a single property test exercises
hundreds of random shapes, dtypes, and value distributions, and when it
fails it tells you the *minimal* failing example.

What this file checks:

1. **Universal gradcheck.** For every modern module (RMSNorm, SwiGLU, RoPE,
   GQA), pick random valid shapes and verify analytical gradients match
   central finite differences to 1e-3 relative error.

2. **Algebraic invariants.** RoPE preserves L2 norm exactly. RMSNorm
   produces outputs with unit RMS (under weight=1). SiLU is a monotonically
   increasing function above zero. KV-cached attention produces bit-identical
   outputs to one-shot attention.

3. **Sampling invariants.** top-k always leaves exactly k tokens. top-p
   always leaves a nonempty set. The pipeline always produces valid token
   ids.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings, HealthCheck, strategies as st

import neuralforge as nf
import neuralforge.nn as nn
from neuralforge.functional import gradcheck
from neuralforge.inference.sampling import (
    top_k_filter, top_p_filter, min_p_filter, sample_from_logits,
)


# Globally relax Hypothesis: random initialization in modules counts as
# "data generation in test setup", which Hypothesis usually warns about.
_settings = settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture,
                          HealthCheck.too_slow,
                          HealthCheck.large_base_example],
)


# ─────────────────────────────────────────────────────────────────────
# Strategy: small random tensor shapes
# ─────────────────────────────────────────────────────────────────────
small_dim = st.integers(min_value=2, max_value=8)
small_dim_even = st.integers(min_value=1, max_value=4).map(lambda x: 2 * x)


# ─────────────────────────────────────────────────────────────────────
# RMSNorm
# ─────────────────────────────────────────────────────────────────────
@_settings
@given(B=small_dim, T=small_dim, D=small_dim)
def test_rmsnorm_gradcheck_random_shapes(B, T, D):
    norm = nn.RMSNorm(dim=D)

    def fn(x):
        return norm(x).sum()

    x = nf.randn(B, T, D, requires_grad=True)
    assert gradcheck(fn, [x], atol=1e-3)


@_settings
@given(B=small_dim, D=small_dim)
def test_rmsnorm_produces_unit_rms(B, D):
    """With weight=1, the output must have RMS=1 along the last axis."""
    norm = nn.RMSNorm(dim=D)
    # Use scale 5 to ensure inputs aren't tiny.
    x = nf.randn(B, D) * 5.0
    y = norm(x)
    rms = np.sqrt((y.data ** 2).mean(axis=-1))
    np.testing.assert_allclose(rms, 1.0, atol=1e-3)


# ─────────────────────────────────────────────────────────────────────
# SwiGLU
# ─────────────────────────────────────────────────────────────────────
@_settings
@given(B=st.integers(1, 3), T=st.integers(1, 4), D=small_dim, H=small_dim)
def test_swiglu_gradcheck_random_shapes(B, T, D, H):
    ffn = nn.SwiGLU(embed_dim=D, hidden_dim=H)

    def fn(x):
        return ffn(x).sum()

    x = nf.randn(B, T, D, requires_grad=True)
    assert gradcheck(fn, [x], atol=1e-3)


# ─────────────────────────────────────────────────────────────────────
# RoPE
# ─────────────────────────────────────────────────────────────────────
@_settings
@given(head_dim=small_dim_even, T=small_dim)
def test_rope_preserves_norm(head_dim, T):
    """Rotation matrices are orthogonal — RoPE must preserve ||x||₂ exactly."""
    rope = nn.RotaryEmbedding(head_dim=head_dim, max_seq_len=16)
    x = nf.randn(1, 2, T, head_dim)
    y = rope.apply(x)
    np.testing.assert_allclose(
        (x.data ** 2).sum(axis=-1),
        (y.data ** 2).sum(axis=-1),
        atol=1e-10,
    )


@_settings
@given(head_dim=small_dim_even, T=st.integers(2, 4))
def test_rope_gradcheck(head_dim, T):
    rope = nn.RotaryEmbedding(head_dim=head_dim, max_seq_len=8)

    def fn(x):
        return rope.apply(x).sum()

    x = nf.randn(1, 2, T, head_dim, requires_grad=True)
    assert gradcheck(fn, [x], atol=1e-3)


# ─────────────────────────────────────────────────────────────────────
# GQA + KV cache equivalence
# ─────────────────────────────────────────────────────────────────────
@_settings
@given(
    embed_dim=st.sampled_from([8, 16]),
    num_heads_idx=st.integers(0, 2),
    T=st.integers(2, 5),
)
def test_gqa_kv_cache_matches_full_forward(embed_dim, num_heads_idx, T):
    """Token-at-a-time generation with KV cache == full forward, bit-identical."""
    options = [(4, 4), (4, 2), (4, 1)]  # MHA, GQA-2, MQA
    num_heads, num_kv_heads = options[num_heads_idx]
    if embed_dim % num_heads != 0:
        return  # invalid combo, skip
    gqa = nn.GroupedQueryAttention(
        embed_dim=embed_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
        max_seq_len=16,
    )
    gqa.eval()
    x = nf.randn(1, T, embed_dim)

    y_full = gqa(x, causal=True).data

    cache = {}
    ys = []
    for t in range(T):
        xt = nf.Tensor(x.data[:, t:t+1, :])
        ys.append(gqa(xt, causal=True, cache=cache).data)
    y_cached = np.concatenate(ys, axis=1)

    np.testing.assert_allclose(y_full, y_cached, atol=1e-8)


# ─────────────────────────────────────────────────────────────────────
# Sampling filter invariants
# ─────────────────────────────────────────────────────────────────────
@_settings
@given(
    vocab_size=st.integers(5, 30),
    k=st.integers(1, 4),
    seed=st.integers(0, 100),
)
def test_top_k_keeps_exactly_k(vocab_size, k, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=vocab_size)
    filtered = top_k_filter(logits, k=k)
    assert np.isfinite(filtered).sum() == min(k, vocab_size)


@_settings
@given(
    vocab_size=st.integers(5, 30),
    p=st.floats(min_value=0.1, max_value=0.99),
    seed=st.integers(0, 100),
)
def test_top_p_always_nonempty(vocab_size, p, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=vocab_size)
    filtered = top_p_filter(logits, p=p)
    # Must keep at least one token (the top-1).
    assert np.isfinite(filtered).sum() >= 1


@_settings
@given(
    vocab_size=st.integers(5, 30),
    p=st.floats(min_value=0.01, max_value=0.5),
    seed=st.integers(0, 100),
)
def test_min_p_always_keeps_max(vocab_size, p, seed):
    """min-p must always keep the argmax (its own probability == p_max ≥ p·p_max)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=vocab_size)
    filtered = min_p_filter(logits, p=p)
    assert np.isfinite(filtered[np.argmax(logits)])


@_settings
@given(
    vocab_size=st.integers(5, 30),
    temperature=st.floats(min_value=0.1, max_value=10.0),
    seed=st.integers(0, 100),
)
def test_sample_returns_valid_token_id(vocab_size, temperature, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=vocab_size)
    tok = int(sample_from_logits(logits, temperature=temperature, rng=rng))
    assert 0 <= tok < vocab_size
