# NeuralForge v0.2 — the modern LLM primitive set

This document is a technical deep-dive on the primitives added in v0.2. The
goal is not to repeat what you can find in the original papers, but to
explain *why* each one matters in 2026, what its predecessor got wrong, and
how this codebase implements it.

If you want to understand a modern decoder-only language model end-to-end,
read the seven sections in this order:

1. RMSNorm — why every modern LLM dropped LayerNorm
2. SwiGLU — gated FFNs and the 8/3 multiplier
3. RoPE — rotation as a position encoding
4. Grouped-Query Attention — KV-cache memory as a first-class concern
5. KV cache — what changes in `forward` for inference
6. Lion — what a sign-based optimizer buys you
7. WSD — why cosine is wrong for continuous pretraining

There is a final section on the sampling pipeline at inference time, where
the modern default has shifted from top-p to min-p.

---

## 1. RMSNorm (Zhang & Sennrich 2019)

LayerNorm normalizes each token's representation by subtracting the mean
and dividing by the standard deviation:

$$
\mathrm{LayerNorm}(x)_i = \gamma_i \cdot \frac{x_i - \mu(x)}{\sqrt{\sigma^2(x) + \epsilon}} + \beta_i
$$

RMSNorm drops the mean-centering entirely. Only the root-mean-square scale
is normalized away:

$$
\mathrm{RMSNorm}(x)_i = \gamma_i \cdot \frac{x_i}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \epsilon}}
$$

**Why this is correct, not just cheap.** The mean-centering in LayerNorm
was originally motivated by an analogy to BatchNorm's internal covariate
shift hypothesis. Zhang & Sennrich's contribution was to show empirically
that the *re-centering* is doing essentially no work — the *re-scaling*
is. Their 2019 paper trained machine translation models with both norms
on identical recipes and found RMSNorm matched or beat LayerNorm across
the board, while being faster.

Every major open LLM trained after 2022 picked RMSNorm: Llama 1/2/3,
Mistral, Mixtral, Gemma 1/2, Qwen 2, DeepSeek V2/V3. There is no longer
any serious argument for LayerNorm in new transformer architectures.

**Backward-pass savings.** LayerNorm's backward involves the gradients of
both the mean and the variance, which couple every output back to every
input through two reductions. RMSNorm's backward only has one reduction
(the sum of squares), saving a non-trivial fraction of FLOPs in the
attention-block backward, which is one of the two hottest paths in
transformer training.

**No bias parameter.** Modern LLMs also drop the learnable bias `β`. It
adds parameters and has no measurable effect at scale.

Our implementation lives in `neuralforge/nn/normalization.py`.

---

## 2. SwiGLU FFN (Shazeer 2020)

The classical transformer FFN is a 2-layer MLP:

$$
\mathrm{FFN}(x) = \phi(x W_1 + b_1) W_2 + b_2, \quad \phi \in \{\mathrm{ReLU}, \mathrm{GELU}\}
$$

SwiGLU is a gated variant with three matrices:

$$
\mathrm{SwiGLU}(x) = \big(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}
$$

where `SiLU(x) = x · σ(x)` and `⊙` is element-wise multiplication.

**Why "gated".** The intuition is the same as in Dauphin's 2017
gated-convolution paper: one branch produces a *signal* (`x W_up`), the
other produces a smooth, per-feature *gate* (`SiLU(x W_gate)`), and the
gate multiplicatively modulates the signal. This lets the network learn
not just *what* features to compute but also *how much* of each feature
to pass through at each position — a far richer transformation than a
single static nonlinearity.

**The 8/3 multiplier.** A classical FFN uses `hidden_dim = 4 · embed_dim`
with two matrices, so its parameter count is `2 · 4 · d² = 8 d²`. To
match this with three SwiGLU matrices we need `3 · m · d = 8 d²`, i.e.
`m = 8d/3`. We then round `m` up to a multiple of 64 for hardware
efficiency. This is the exact convention every Llama-style model uses.

**Why it wins ablations.** Shazeer's 2020 paper compares five GLU
variants (GeGLU, SwiGLU, ReGLU, GLU, Bilinear) head-to-head on T5
pretraining. SwiGLU wins on perplexity at matched parameter and FLOP
counts. The advantage is small but consistent — and it costs nothing
extra at inference time, which is why everyone shipping a model at
scale uses it.

Our implementation lives in `neuralforge/nn/ffn.py`.

---

## 3. Rotary Position Embeddings (Su et al. 2021)

**The problem.** Self-attention is permutation-equivariant: shuffling the
tokens shuffles the outputs identically. To learn anything about word
order you have to inject position information somewhere. The original
transformer added sinusoidal vectors directly to the token embeddings
(absolute position). BERT learned them. RoPE does it inside the attention
operation.

**The core idea.** Take a pair of features `(x_{2i}, x_{2i+1})` from a
query (or key) vector and interpret them as the real and imaginary parts
of a complex number `z = x_{2i} + i x_{2i+1}`. Now rotate that complex
number by an angle `m θ_i` where `m` is the token's position and `θ_i`
is a frequency depending on which feature pair you're in:

$$
\theta_i = \mathrm{base}^{-2i/d}, \quad i \in [0, d/2)
$$

The result is a new pair `(x'_{2i}, x'_{2i+1})`. Critically, the
rotation matrix is orthogonal — it preserves the norm of the vector
exactly. (Our test `test_rope_preserves_norm` checks this with
`assert_allclose(..., atol=1e-10)`.)

**The remarkable property.** Apply this rotation to both queries and
keys. Then the dot product `q_m · k_n` (after rotation) depends only on
the *relative* position `m − n`, not on absolute positions:

$$
\langle R_m q, R_n k \rangle = \langle R_{m-n} q, k \rangle
$$

This is what makes RoPE strictly better than absolute encodings: a
model trained at one context length generalizes to longer offsets it
never saw, because what it actually learned was a function of relative
position. (Our test `test_rope_relative_position_invariance` checks
this directly.)

**Long-context extensions.** Several follow-ups change the frequency
schedule to extend the effective context length:

- **NTK-aware scaling** (kaiokendev 2023): interpolate by changing the
  base.
- **YaRN** (Peng et al. 2023): mix a frequency-dependent stretch with
  attention temperature.
- **LongRoPE** (Ding et al. 2024): non-uniform scaling across frequency
  bands, used by Phi-3.

We keep the original `base = 10000` schedule; the extensions are
orthogonal to the implementation.

**Implementation detail — half-rotation convention.** The mathematics
above pairs adjacent features `(x_0, x_1), (x_2, x_3), …`. Real Llama
checkpoints use the *half-rotation* layout: split the head dim into two
halves, treat the first half as real parts and the second half as
imaginary parts. The two conventions are mathematically equivalent after
a fixed permutation of head dimensions. We use the half-rotation
convention to match HuggingFace and what every Llama checkpoint expects.

Our implementation lives in `neuralforge/nn/positional.py`.

---

## 4. Grouped-Query Attention (Ainslie et al. 2023)

**The setup.** In classical multi-head attention with `H` heads, the
attention block has three projections that each produce `H · d_head`
outputs: one for queries, one for keys, one for values. So K, V, Q all
have the same number of heads.

**The KV-cache problem.** At inference time we cache K and V across
generation steps (see Section 5). The cache size scales as
`batch · context · H · d_head`. For a 70B model at 4K context, this is
*tens of gigabytes* — often larger than the model weights themselves
on a serving GPU. Anything that shrinks the K, V dimensions is a
massive practical win.

**The idea.** Introduce a third number `H_kv ≤ H` such that K and V each
have `H_kv` heads (not `H`), and the `H` query heads are partitioned into
`H_kv` groups that each share a single (K, V) pair.

- `H_kv = H` recovers multi-head attention.
- `H_kv = 1` is multi-query attention (Shazeer 2019).
- `H_kv` somewhere in between is GQA.

For Llama 2-70B: `H = 64, H_kv = 8`. The KV cache is 8× smaller. Quality
loss vs full MHA is negligible — the Ainslie paper shows < 0.1 perplexity
delta with proper "uptraining".

**Why this isn't just memory.** Inference is memory-bandwidth bound for
LLMs, not compute bound. The bottleneck is loading K, V tensors from
HBM into the compute units. Shrinking K, V by 8× shrinks the bandwidth
demand by 8× too — so the wall-clock speedup is the same as the memory
saving.

**Implementation.** Our `GroupedQueryAttention` projects to the smaller
K, V dimensions, applies RoPE to the small K, then repeats K and V to
match Q's head count just before the matmul. The repeat is implemented
with `np.broadcast_to(...).copy()` for forward and a backward that sums
over the broadcast axis — the standard pattern for autograd through
broadcasting.

Our implementation lives in `neuralforge/nn/llama.py` (the
`_repeat_kv` method).

---

## 5. KV cache

**The cost of decoding without a cache.** Autoregressive generation
produces tokens one at a time. Naively, generating token `t` means
running a full forward pass on the entire sequence `[0..t-1]`. The
total cost over `N` generated tokens is:

$$
\sum_{t=1}^{N} O(t^2 d) = O(N^3 d / 3)
$$

(The `t²` comes from attention.) This is quadratic in N just to start
talking, which is absurd in practice.

**The cost with a cache.** Observe that when generating token `t`, the
keys and values for positions `[0..t-1]` were already computed at step
`t-1` and don't change. Cache them. Then step `t` only needs to:

1. Compute K, V for the *single* new token.
2. Concatenate onto the cached K, V.
3. Run attention with the new Q against the full cached K, V.

Per-step cost: `O(t · d)`. Total: `O(N² · d)`. Order-of-magnitude
improvement.

**API design.** Our `GroupedQueryAttention.forward` takes an optional
`cache` dict with keys `'k'` and `'v'`. If present, the new K, V are
concatenated onto the cached ones, the cache is updated *in place*, and
the rest of attention runs against the full cached sequence.

Causal mask correctness in this setting requires care: the query at
position `i` (out of `T_new` new positions) has *absolute* position
`offset + i` where `offset = cache_len`, and it can attend to all keys
at absolute positions `[0..offset + i]`. We construct the mask explicitly
in `GroupedQueryAttention.forward`.

**Test:** `test_kv_cache_equivalence` runs the full sequence two ways —
one-shot vs token-by-token with cache — and asserts bit-identical
outputs (`atol=1e-8`). This is the regression test you need to actually
trust a generation loop.

---

## 6. Lion (Chen et al. 2023)

Lion is a sign-based optimizer discovered by symbolic search over the
space of first-order update rules. It was the ICML 2023 best paper.

**The recipe** (compare to Adam: same shape, half the state):

```
m_0 = 0
for t = 1, 2, …:
    g_t    = ∇L(θ_{t-1})
    u_t    = sign(β₁ · m_{t-1} + (1 − β₁) · g_t)        # update direction
    θ_t    = θ_{t-1} − η · (u_t + λ · θ_{t-1})           # decoupled weight decay
    m_t    = β₂ · m_{t-1} + (1 − β₂) · g_t               # update memory (uses β₂!)
```

**The two state buffers Adam needs.** Adam tracks both first and second
moments of the gradient. Each is the same size as the parameter tensor.
For a 7B model in float32, that's 56 GB of optimizer state on top of the
28 GB of weights. Lion tracks only one EMA → 28 GB of optimizer state.
On a single 80GB H100 this can be the difference between fitting and
not fitting the model.

**Sign-based updates.** Every component of the update has magnitude
exactly `η` (modulo weight decay). Adam adaptively rescales each
parameter — Lion does not. In practice this means:

- Lion's optimal LR is ~3–10× smaller than AdamW's.
- Lion's optimal weight decay is ~3–5× larger.
- Lion is more sensitive to LR mis-tuning but, once tuned, often matches
  or beats AdamW on language modeling and vision.

**When to use it.** When optimizer state is a bottleneck — large models,
limited VRAM — Lion is usually the right call. It's especially nice for
fine-tuning, where extra LR sensitivity is offset by the smaller
optimizer state allowing larger batches.

**Implementation:** `neuralforge/optim/lion.py`. One EMA, three lines of
arithmetic, decoupled weight decay.

---

## 7. WSD: Warmup-Stable-Decay (Hu et al. 2024)

Cosine decay was the standard LR schedule for transformer pretraining
from GPT-2 onward. WSD is the schedule that replaces it for continuous
pretraining.

**Cosine's hidden assumption.** A cosine schedule from step 0 to step
`T_max` is determined by `T_max`. If you change your mind mid-run and
want to train longer, you can't extend cleanly — the schedule's middle
section was already at a lower LR than it would have been under the new
budget.

**WSD's three phases.**

1. **Warmup** (`warmup_steps`): linear ramp from 0 to peak LR.
2. **Stable** (the rest of the schedule minus the decay tail): hold
   peak LR constant.
3. **Decay** (`decay_steps`, typically 10–20% of total): cosine or
   linear decay from peak to `min_lr_ratio · peak`.

You commit to `decay_steps` only when you decide to stop. Until then,
checkpoints from the stable phase are themselves usable models, not
intermediate states of a decay that hasn't finished.

**Empirical results.** Hu et al. 2024 (MiniCPM), plus replications in
OLMo and DCLM, show WSD matches cosine on final loss while making
mid-training checkpoints dramatically more useful. The DCLM paper goes
further and shows the *stable-phase* checkpoint at any given training
budget is the best initialization for downstream fine-tuning — not the
fully-decayed final checkpoint.

**Implementation:** `neuralforge/optim/scheduler.py` (the
`WarmupStableDecay` class).

---

## 8. Sampling at inference — min-p is the new default

The standard generation pipeline takes raw logits and applies, in order:

1. **Temperature**: divide logits by `T`. Lower `T` → sharper distribution.
2. **Top-k**: keep only the k largest logits.
3. **Top-p (nucleus)** (Holtzman et al. 2019): keep the smallest set
   whose cumulative softmax probability is ≥ p.
4. **Min-p** (Nguyen 2024): keep tokens with probability ≥ p · p_max,
   where p_max is the probability of the argmax.

**Why min-p replaced top-p as the default.** Top-p uses a *fixed*
cumulative-mass threshold. This interacts badly with temperature: at
high temperature the distribution is flatter, so cumulative mass to
0.9 sweeps up most of the vocabulary, defeating the filter. At low
temperature it's redundant with the natural sharpness.

Min-p uses an *adaptive* threshold that scales with the model's
confidence. When the model is confident (sharp distribution, large
p_max), the threshold is high and few tokens survive — preserving
quality. When the model is uncertain (flat distribution, small p_max),
the threshold is low and more tokens survive — preserving diversity.

llama.cpp made min-p the default in 2024; vLLM followed; the major
inference servers all support it. For new code, the recommended setup
is `temperature ∈ [0.6, 1.0], min_p ∈ [0.03, 0.1]`, no top-p, no top-k.

**Implementation:** `neuralforge/inference/sampling.py`. The pipeline
ordering matters: temperature → top-k → min-p → top-p → categorical
sample. Min-p is applied *before* top-p because they're nested filters
on the same logit array, and applying min-p first reliably preserves
the high-probability core regardless of where top-p's threshold falls.

---

## Putting it together

The `LlamaForCausalLM` class in `neuralforge/nn/llama.py` composes all
of the above into one module:

```
token_embedding (V → D)
N × LlamaBlock:
    RMSNorm → GroupedQueryAttention(RoPE, optional KV cache) → residual
    RMSNorm → SwiGLU → residual
final RMSNorm
weight-tied LM head (logits = h @ embedding.weight.T)
```

The `examples/llama_micro.py` script wires this together with the Lion
optimizer, the WSD schedule, and min-p sampling at inference. It runs
end-to-end on a laptop CPU in under 30 seconds and demonstrates every
component working together.

---

## References

- Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019.
- Shazeer, *GLU Variants Improve Transformer*, 2020.
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023.
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*, 2019 (multi-query attention).
- Chen et al., *Symbolic Discovery of Optimization Algorithms*, ICML 2023 (Lion).
- Hu et al., *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*, 2024 (WSD).
- Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020 (nucleus / top-p).
- Nguyen, *Min P Sampling: Balancing Creativity and Coherence at High Temperature*, 2024.
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023.
- Touvron et al., *Llama 2: Open Foundation and Fine-Tuned Chat Models*, 2023.
- Jiang et al., *Mistral 7B*, 2023.
