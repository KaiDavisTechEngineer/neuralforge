"""Tests for the v0.2 modern transformer primitives.

Covers RMSNorm, SiLU/SwiGLU, RoPE, Grouped-Query Attention, KV cache
correctness, Lion optimizer convergence, the WSD scheduler, and the
modern sampling functions. The Llama-style forward/backward path is
also exercised end-to-end.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import neuralforge as nf
import neuralforge.nn as nn
import neuralforge.optim as optim
from neuralforge.functional import gradcheck
from neuralforge.inference.sampling import (
    apply_temperature, top_k_filter, top_p_filter, min_p_filter, sample_from_logits,
)


# ─────────────────────────────────────────────────────────────────────
# RMSNorm
# ─────────────────────────────────────────────────────────────────────
class TestRMSNorm:
    def test_forward_shape_and_scale(self):
        norm = nn.RMSNorm(dim=8)
        x = nf.randn(4, 8) * 5.0
        y = norm(x)
        assert y.shape == (4, 8)
        # With weight=1, RMSNorm should produce vectors with RMS ≈ 1.
        rms = np.sqrt((y.data ** 2).mean(axis=-1))
        np.testing.assert_allclose(rms, 1.0, atol=1e-3)

    def test_gradcheck(self):
        norm = nn.RMSNorm(dim=4)

        def fn(x):
            return norm(x).sum()

        x = nf.randn(3, 4, requires_grad=True)
        ok = gradcheck(fn, [x], atol=1e-3)
        assert ok

    def test_no_bias_parameter(self):
        norm = nn.RMSNorm(dim=8)
        # RMSNorm has weight only — no bias.
        names = [n for n, _ in norm.named_parameters()] if hasattr(norm, "named_parameters") else list(norm._parameters)
        assert "weight" in names
        assert "bias" not in names


# ─────────────────────────────────────────────────────────────────────
# SwiGLU FFN
# ─────────────────────────────────────────────────────────────────────
class TestSwiGLU:
    def test_default_hidden_dim_is_8_3_multiple_of_64(self):
        ffn = nn.SwiGLU(embed_dim=512)
        # 8/3 of 512 ≈ 1365, rounded up to 1408 (next multiple of 64).
        assert ffn.hidden_dim == 1408

    def test_three_projections_no_bias(self):
        ffn = nn.SwiGLU(embed_dim=32, hidden_dim=64)
        assert ffn.gate_proj.bias is None
        assert ffn.up_proj.bias is None
        assert ffn.down_proj.bias is None

    def test_forward_shape(self):
        ffn = nn.SwiGLU(embed_dim=32, hidden_dim=64)
        x = nf.randn(2, 5, 32)
        y = ffn(x)
        assert y.shape == (2, 5, 32)

    def test_gradcheck(self):
        ffn = nn.SwiGLU(embed_dim=8, hidden_dim=16)

        def fn(x):
            return ffn(x).sum()

        x = nf.randn(2, 3, 8, requires_grad=True)
        ok = gradcheck(fn, [x], atol=1e-3)
        assert ok


# ─────────────────────────────────────────────────────────────────────
# Rotary Position Embeddings
# ─────────────────────────────────────────────────────────────────────
class TestRoPE:
    def test_preserves_shape(self):
        rope = nn.RotaryEmbedding(head_dim=8, max_seq_len=32)
        q = nf.randn(2, 4, 6, 8)  # (B, H, T, head_dim)
        y = rope.apply(q)
        assert y.shape == q.shape

    def test_preserves_norm(self):
        """Rotations are orthogonal — they preserve ||q||."""
        rope = nn.RotaryEmbedding(head_dim=16, max_seq_len=32)
        q = nf.randn(1, 2, 8, 16)
        y = rope.apply(q)
        np.testing.assert_allclose(
            (q.data ** 2).sum(axis=-1),
            (y.data ** 2).sum(axis=-1),
            atol=1e-10,
        )

    def test_relative_position_invariance(self):
        """Core RoPE property: <RoPE(q,m), RoPE(k,n)> depends only on m-n.

        We check the dot product q_m · k_n at offsets (0, 1) and (5, 6).
        Both have relative position 1, so the values should match.
        """
        rope = nn.RotaryEmbedding(head_dim=16, max_seq_len=32)
        # Use the same q, k features at two different absolute positions.
        q_feat = nf.randn(1, 1, 1, 16)
        k_feat = nf.randn(1, 1, 1, 16)

        # Approach: rotate at offset 0 with T=2 (covers positions 0, 1).
        q_seq = nf.Tensor(np.concatenate([q_feat.data, q_feat.data], axis=2))
        k_seq = nf.Tensor(np.concatenate([k_feat.data, k_feat.data], axis=2))
        q_rot_01 = rope.apply(q_seq, offset=0)
        k_rot_01 = rope.apply(k_seq, offset=0)
        dot_01 = (q_rot_01.data[0, 0, 0] * k_rot_01.data[0, 0, 1]).sum()

        # Same pair at positions 5, 6 (offset=5, T=2 -- still positions 5, 6).
        q_rot_56 = rope.apply(q_seq, offset=5)
        k_rot_56 = rope.apply(k_seq, offset=5)
        dot_56 = (q_rot_56.data[0, 0, 0] * k_rot_56.data[0, 0, 1]).sum()

        # Both have relative position +1 → dot products should match.
        np.testing.assert_allclose(dot_01, dot_56, atol=1e-10)

    def test_gradcheck(self):
        rope = nn.RotaryEmbedding(head_dim=4, max_seq_len=8)

        def fn(x):
            return rope.apply(x).sum()

        x = nf.randn(1, 2, 3, 4, requires_grad=True)
        ok = gradcheck(fn, [x], atol=1e-3)
        assert ok


# ─────────────────────────────────────────────────────────────────────
# Grouped-Query Attention + KV cache
# ─────────────────────────────────────────────────────────────────────
class TestGQA:
    def test_mha_special_case(self):
        """When num_kv_heads == num_heads, GQA reduces to MHA."""
        gqa = nn.GroupedQueryAttention(embed_dim=16, num_heads=4, num_kv_heads=4)
        x = nf.randn(2, 5, 16)
        y = gqa(x, causal=True)
        assert y.shape == (2, 5, 16)

    def test_gqa_smaller_kv(self):
        """4 query heads, 2 KV heads — typical GQA grouping."""
        gqa = nn.GroupedQueryAttention(embed_dim=16, num_heads=4, num_kv_heads=2)
        x = nf.randn(2, 5, 16)
        y = gqa(x, causal=True)
        assert y.shape == (2, 5, 16)
        # KV projections are smaller than Q projection.
        assert gqa.q_proj.weight.shape == (16, 16)
        assert gqa.k_proj.weight.shape == (8, 16)  # num_kv_heads * head_dim x embed_dim
        assert gqa.v_proj.weight.shape == (8, 16)

    def test_mqa_extreme_case(self):
        """num_kv_heads == 1 is Multi-Query Attention."""
        mqa = nn.GroupedQueryAttention(embed_dim=16, num_heads=4, num_kv_heads=1)
        x = nf.randn(2, 5, 16)
        y = mqa(x, causal=True)
        assert y.shape == (2, 5, 16)
        assert mqa.heads_per_group == 4

    def test_kv_cache_equivalence(self):
        """Generating one token at a time with a KV cache must produce the same
        output as running the full sequence in one shot.
        """
        gqa = nn.GroupedQueryAttention(embed_dim=16, num_heads=4, num_kv_heads=2)
        gqa.eval()
        x = nf.randn(1, 6, 16)
        y_full = gqa(x, causal=True).data

        # Now run token-by-token with a cache.
        cache = {}
        ys = []
        for t in range(6):
            xt = nf.Tensor(x.data[:, t:t+1, :])
            yt = gqa(xt, causal=True, cache=cache)
            ys.append(yt.data)
        y_cached = np.concatenate(ys, axis=1)

        np.testing.assert_allclose(y_full, y_cached, atol=1e-8)

    def test_causal_mask_blocks_future(self):
        """A query at position t must not attend to keys at positions > t.

        Test: change the input at position 3, and check that output at
        positions 0..2 doesn't change.
        """
        gqa = nn.GroupedQueryAttention(embed_dim=8, num_heads=2, num_kv_heads=2)
        gqa.eval()
        x1 = nf.randn(1, 5, 8)
        x2 = nf.Tensor(x1.data.copy())
        x2.data[0, 3, :] += 100.0  # large perturbation at position 3

        y1 = gqa(x1, causal=True).data
        y2 = gqa(x2, causal=True).data

        # Positions 0, 1, 2 must be unchanged.
        np.testing.assert_allclose(y1[:, :3], y2[:, :3], atol=1e-10)
        # Positions 3, 4 should differ.
        assert not np.allclose(y1[:, 3:], y2[:, 3:])


# ─────────────────────────────────────────────────────────────────────
# Full LlamaForCausalLM end-to-end
# ─────────────────────────────────────────────────────────────────────
class TestLlama:
    def test_forward_shape(self):
        model = nn.LlamaForCausalLM(
            vocab_size=32, embed_dim=16, num_layers=2,
            num_heads=4, num_kv_heads=2, max_seq_len=32,
        )
        ids = nf.Tensor(np.random.randint(0, 32, size=(1, 7)).astype(np.float64))
        logits = model(ids)
        assert logits.shape == (1, 7, 32)

    def test_gradients_flow_to_every_parameter(self):
        model = nn.LlamaForCausalLM(
            vocab_size=16, embed_dim=8, num_layers=2,
            num_heads=2, num_kv_heads=1, max_seq_len=16,
        )
        ids = nf.Tensor(np.random.randint(0, 16, size=(1, 4)).astype(np.float64))
        loss = model(ids).sum()
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None, "every parameter should receive gradient"
            assert np.all(np.isfinite(p.grad)), "gradients must be finite"

    def test_can_overfit_tiny_sequence(self):
        """Sanity: a tiny model should be able to memorize a single 6-token
        sequence within 100 steps.
        """
        np.random.seed(0)
        model = nn.LlamaForCausalLM(
            vocab_size=8, embed_dim=16, num_layers=2,
            num_heads=4, num_kv_heads=2, max_seq_len=16,
        )
        loss_fn = nn.CrossEntropyLoss()
        opt = optim.AdamW(model.parameters(), lr=3e-3)

        target = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.float64)
        # Train to predict each token from the previous tokens (causal LM).
        input_ids = nf.Tensor(target[:, :-1])
        labels = target[0, 1:].astype(np.int64)

        first_loss = None
        for step in range(80):
            opt.zero_grad()
            logits = model(input_ids)
            # Reshape (B, T, V) -> (B*T, V) for loss.
            B, T, V = logits.shape
            logits_flat = logits.reshape(B * T, V)
            loss = loss_fn(logits_flat, nf.Tensor(labels))
            loss.backward()
            opt.step()
            if step == 0:
                first_loss = loss.data.item()
        final_loss = loss.data.item()
        assert final_loss < 0.5 * first_loss, (
            f"model failed to overfit: first={first_loss:.3f}, final={final_loss:.3f}"
        )


# ─────────────────────────────────────────────────────────────────────
# Lion optimizer
# ─────────────────────────────────────────────────────────────────────
class TestLion:
    def test_converges_on_quadratic(self):
        """Minimize f(w) = ||w - target||^2 — Lion should converge."""
        target = np.array([1.0, -2.0, 3.0])
        w = nf.Tensor(np.zeros(3), requires_grad=True)
        opt = optim.Lion([w], lr=1e-2)
        for _ in range(2000):
            opt.zero_grad()
            diff = w - nf.Tensor(target)
            loss = (diff * diff).sum()
            loss.backward()
            opt.step()
        np.testing.assert_allclose(w.data, target, atol=1e-2)

    def test_sign_based_update(self):
        """All update steps should have magnitude == lr (sign-based)."""
        w = nf.Tensor(np.array([10.0, -10.0, 0.5]), requires_grad=True)
        opt = optim.Lion([w], lr=0.1, betas=(0.9, 0.99))
        # Hand-set a known gradient.
        w_before = w.data.copy()
        w.grad = np.array([1.0, -1.0, 0.5])
        opt.step()
        delta = w.data - w_before
        # Without weight decay, every component of delta has magnitude lr.
        np.testing.assert_allclose(np.abs(delta), 0.1, atol=1e-10)


# ─────────────────────────────────────────────────────────────────────
# WSD scheduler
# ─────────────────────────────────────────────────────────────────────
class TestWSD:
    def test_three_phase_shape(self):
        class FakeOpt:
            lr = 1.0
        opt = FakeOpt()
        sched = optim.WarmupStableDecay(
            opt, warmup_steps=10, total_steps=100, decay_steps=20,
            min_lr_ratio=0.1, decay_type="cosine",
        )
        lrs = []
        for _ in range(100):
            sched.step()
            lrs.append(opt.lr)
        # Warmup: monotonically increasing.
        assert all(lrs[i] <= lrs[i + 1] for i in range(9))
        # Stable: roughly constant in [warmup..stable_end).
        stable = lrs[10:80]
        np.testing.assert_allclose(stable, 1.0, atol=1e-10)
        # Decay: monotonically decreasing.
        decay = lrs[80:]
        assert all(decay[i] >= decay[i + 1] for i in range(len(decay) - 1))
        # End hits min_lr_ratio.
        assert abs(decay[-1] - 0.1) < 1e-2

    def test_rejects_bad_config(self):
        class FakeOpt:
            lr = 1.0
        with pytest.raises(ValueError):
            optim.WarmupStableDecay(
                FakeOpt(), warmup_steps=50, total_steps=100, decay_steps=60,
            )


# ─────────────────────────────────────────────────────────────────────
# Sampling
# ─────────────────────────────────────────────────────────────────────
class TestSampling:
    def test_temperature_zero_is_greedy(self):
        logits = np.array([0.1, 0.2, 0.7, 0.0, 0.5])
        out = apply_temperature(logits, 0.0)
        # argmax is index 2; only index 2 has finite logit.
        assert np.argmax(out) == 2
        assert out[2] == 0.0
        assert all(np.isinf(out[i]) for i in [0, 1, 3, 4])

    def test_top_k_keeps_exactly_k(self):
        logits = np.array([0.1, 0.5, 0.2, 0.9, 0.3])
        out = top_k_filter(logits, k=2)
        assert np.sum(np.isfinite(out)) == 2
        # The two finite indices should be the top-2 by value.
        finite_idx = np.where(np.isfinite(out))[0]
        assert set(finite_idx) == {1, 3}

    def test_top_p_keeps_minimal_nucleus(self):
        # Probabilities: [0.7, 0.2, 0.1] (logits chosen to roughly produce that).
        logits = np.log(np.array([0.7, 0.2, 0.1]) + 1e-9)
        out = top_p_filter(logits, p=0.8)
        # 0.7 alone is < 0.8, so we need to include the next-best as well.
        finite = np.isfinite(out)
        assert finite.sum() == 2
        assert finite[0] and finite[1]
        assert not finite[2]

    def test_min_p_scales_with_confidence(self):
        # Confident distribution: p_max ≈ 0.9, threshold = 0.1 * 0.9 = 0.09.
        # Anything below ~0.09 prob gets filtered.
        logits_confident = np.array([5.0, 0.0, 0.0, 0.0])
        out = min_p_filter(logits_confident, p=0.1)
        # Index 0 is overwhelmingly preferred; the others have prob ~ 0.005,
        # which is below 0.1 * 0.985 = 0.0985 — they should be filtered out.
        assert np.isfinite(out[0])
        assert all(not np.isfinite(o) for o in out[1:])

        # Uncertain distribution: nearly uniform, no filtering should happen.
        logits_uncertain = np.array([0.01, 0.0, -0.01, 0.005])
        out2 = min_p_filter(logits_uncertain, p=0.1)
        assert all(np.isfinite(o) for o in out2)  # everything survives

    def test_sample_distribution_matches_temperature(self):
        """At high temperature the empirical distribution should be uniform."""
        rng = np.random.default_rng(0)
        logits = np.array([1.0, 2.0, 3.0, 4.0])
        counts = np.zeros(4)
        for _ in range(2000):
            tok = sample_from_logits(logits, temperature=100.0, rng=rng)
            counts[tok] += 1
        # Each ~500 with high-temp sampling.
        assert np.all(np.abs(counts - 500) < 100), counts


# ─────────────────────────────────────────────────────────────────────
# Tensor.cat / stack autograd
# ─────────────────────────────────────────────────────────────────────
class TestCat:
    def test_cat_forward(self):
        a = nf.randn(2, 3)
        b = nf.randn(2, 4)
        c = nf.cat([a, b], axis=1)
        assert c.shape == (2, 7)
        np.testing.assert_allclose(c.data[:, :3], a.data)
        np.testing.assert_allclose(c.data[:, 3:], b.data)

    def test_cat_gradcheck(self):
        a = nf.randn(2, 3, requires_grad=True)
        b = nf.randn(2, 4, requires_grad=True)

        def fn(x, y):
            return nf.cat([x, y], axis=1).sum()

        ok = gradcheck(fn, [a, b], atol=1e-3)
        assert ok

    def test_stack_creates_new_axis(self):
        a = nf.randn(3)
        b = nf.randn(3)
        c = nf.stack([a, b], axis=0)
        assert c.shape == (2, 3)
        np.testing.assert_allclose(c.data[0], a.data)
        np.testing.assert_allclose(c.data[1], b.data)
