# NeuralForge

**A from-scratch implementation of the primitives inside a modern LLM — RMSNorm, SwiGLU, RoPE, Grouped-Query Attention, KV cache, Lion, WSD — built on NumPy with full reverse-mode autograd.**

[![tests](https://img.shields.io/badge/tests-71%20passing-brightgreen)]() [![python](https://img.shields.io/badge/python-3.9%E2%80%933.12-blue)]() [![license](https://img.shields.io/badge/license-MIT-blue)]()

NeuralForge implements two things in one codebase:

1. **The core machinery of PyTorch** — automatic differentiation, Linear/Conv2d/MultiHeadAttention layers, SGD/Adam/AdamW, learning-rate schedules, datasets and data loaders — in clean, documented Python.
2. **The modern LLM stack** (v0.2) — every primitive inside Llama 3 / Mistral / Gemma: RMSNorm, SwiGLU, RoPE, Grouped-Query Attention with a working KV cache, the Lion optimizer, the Warmup-Stable-Decay schedule, and the modern min-p sampling default.

Every analytical gradient is verified against finite differences. The full test suite is **71 tests** — 31 of them specifically targeting the v0.2 modern primitives, plus 10 Hypothesis property-based tests that exercise random shapes and configurations.

```python
import numpy as np
import neuralforge as nf
import neuralforge.nn as nn
import neuralforge.optim as optim
import neuralforge.inference as inference

# A complete Llama-style decoder-only LM in 10 lines.
model = nn.LlamaForCausalLM(
    vocab_size=32_000,
    embed_dim=512,
    num_layers=8,
    num_heads=8,
    num_kv_heads=2,          # Grouped-Query Attention — 4 Q heads per KV head
    max_seq_len=2048,
    tie_embeddings=True,
)
opt = optim.Lion(model.parameters(), lr=3e-4, weight_decay=0.05)
sched = optim.WarmupStableDecay(opt, warmup_steps=2000,
                                total_steps=50_000, decay_steps=5_000)

# Inference with KV cache + min-p sampling (llama.cpp / vLLM default).
out = inference.generate(model, prompt_ids,
                          max_new_tokens=200,
                          temperature=0.7, min_p=0.05)
```

---

## What's in v0.2 — the modern primitive set

| Component | Why it's the modern default | Where in this repo |
|---|---|---|
| **RMSNorm** | Drop mean-centering; same quality, ~10–15% cheaper. Used in Llama 1/2/3, Mistral, Gemma, Qwen, DeepSeek. (Zhang & Sennrich 2019) | `nn/normalization.py::RMSNorm` |
| **SwiGLU** | Gated 3-matrix FFN. Consistently beats GeLU MLP at matched FLOPs. Used by PaLM, Llama, Mistral. (Shazeer 2020) | `nn/ffn.py::SwiGLU` |
| **RoPE** | Rotation-based positional embedding. Relative position falls out of the dot product. Used in every modern LLM. (Su 2021) | `nn/positional.py::RotaryEmbedding` |
| **Grouped-Query Attention** | Shrinks KV cache 4–8× with negligible quality loss. Memory-bandwidth bound inference becomes 4–8× faster. (Ainslie 2023) | `nn/llama.py::GroupedQueryAttention` |
| **KV cache** | Generation per-token cost drops from O(t²) to O(t). The cache equivalence test is bit-identical (`atol=1e-8`). | same |
| **Min-p sampling** | Adaptive-threshold replacement for top-p. The new default in llama.cpp and vLLM. (Nguyen 2024) | `inference/sampling.py::min_p_filter` |
| **Lion** | Half the optimizer state of Adam, sign-based updates. ICML 2023 best paper. (Chen 2023) | `optim/lion.py` |
| **WSD schedule** | Three-phase warmup-stable-decay. Better than cosine for continuous pretraining; doesn't require committing to total step count up front. (Hu 2024) | `optim/scheduler.py::WarmupStableDecay` |

For the full technical write-up — the math, the ablations, the lineage — see **[docs/modern.md](docs/modern.md)**.

---

## What's still in v0.1 (the foundation)

| | |
|---|---|
| **Autograd** | Reverse-mode automatic differentiation with broadcasting-correct gradients, topological sort, gradient accumulation. |
| **Layers** | Linear, Conv2d (im2col), LayerNorm, BatchNorm, MultiHeadAttention, TransformerBlock, Embedding, Dropout. |
| **Losses** | MSE, CrossEntropy, BCEWithLogits. |
| **Optimizers** | SGD (with momentum + Nesterov), Adam, AdamW. |
| **Schedules** | StepLR, CosineAnnealingLR, WarmupCosineSchedule. |
| **Data** | Dataset/DataLoader with batching, shuffling, drop-last. |
| **Verification** | `gradcheck` — central-difference verification of every analytical gradient. |

---

## Run it

```bash
git clone https://github.com/kaidavis/neuralforge.git
cd neuralforge

# Install with uv (recommended — 10–100× faster than pip):
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Or with classic pip:
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Tests (71 passing).
pytest

# The four examples:
python examples/mlp_spiral.py        # MLP on the spiral classification toy
python examples/cnn_stripes.py       # CNN on synthetic stripe images
python examples/tiny_transformer.py  # GPT-2-style char model (v0.1)
python examples/llama_micro.py       # Llama-style char model (v0.2 ★)
```

The `llama_micro.py` example trains a 3-layer GQA model (4 Q heads / 2 KV heads) for 400 steps with Lion + WSD, then generates with min-p sampling. End-to-end demonstration of the modern stack.

---

## Project tooling

- **uv** (Astral) — Rust-based pip-replacement, 10–100× faster.
- **ruff** — one binary replacing black + isort + flake8 + pylint + pyupgrade.
- **pyright** — Microsoft's static type checker (matches what VS Code's Pylance uses).
- **hypothesis** — property-based testing for the autograd.
- **pre-commit** — runs ruff and pyright automatically on every commit.

```bash
# One-time setup:
pre-commit install

# Manual checks:
ruff check .          # lint
ruff format .         # format
pyright neuralforge   # type-check
pytest --hypothesis-show-statistics
```

All tool config lives inline in `pyproject.toml` — no separate `.flake8`, `pyproject-fmt.toml`, or `mypy.ini` files cluttering the repo.

---

## Repository structure

```
neuralforge/
├── neuralforge/
│   ├── tensor.py          # Core Tensor + autograd (now with cat / stack)
│   ├── functional.py      # gradcheck
│   ├── nn/
│   │   ├── module.py      # Module / Parameter / Sequential
│   │   ├── linear.py      conv.py     embedding.py     dropout.py
│   │   ├── normalization.py     # LayerNorm, BatchNorm1d, RMSNorm
│   │   ├── activations.py       # ReLU, Tanh, Sigmoid, GELU, SiLU, Softmax
│   │   ├── attention.py         # classical MHA + TransformerBlock
│   │   ├── ffn.py               # SwiGLU                              ★ new
│   │   ├── positional.py        # RotaryEmbedding (RoPE)              ★ new
│   │   ├── llama.py             # GQA + LlamaBlock + LlamaForCausalLM ★ new
│   │   └── loss.py              # MSE, CrossEntropy, BCEWithLogits
│   ├── optim/
│   │   ├── sgd.py         adam.py
│   │   ├── lion.py              # Lion optimizer                      ★ new
│   │   └── scheduler.py         # + WarmupStableDecay                 ★ new
│   ├── inference/                                                     ★ new
│   │   ├── sampling.py          # temperature / top-k / top-p / min-p
│   │   └── generate.py          # autoregressive loop with KV cache
│   └── data/              # Dataset, DataLoader
├── examples/
│   ├── mlp_spiral.py      cnn_stripes.py     tiny_transformer.py
│   └── llama_micro.py     ★ v0.2 showcase
├── tests/
│   ├── test_tensor.py        test_layers_and_optim.py
│   ├── test_modern.py        ★ v0.2 unit tests (31)
│   └── test_hypothesis.py    ★ v0.2 property tests (10)
├── docs/
│   ├── architecture.md       # v0.1 framework architecture
│   └── modern.md             ★ deep-dive on every v0.2 primitive
├── .vscode/                  # launch configs and recommended extensions
├── .pre-commit-config.yaml   # ruff + pyright pre-commit hooks
├── pyproject.toml            # inline [tool.ruff] and [tool.pyright]
└── LICENSE
```

---

## Why this project exists

Modern ML engineering hires want to see that you can derive the math, write the code, debug the autograd, and ship the infrastructure. NeuralForge demonstrates all four:

- **The math.** Every operation has its backward derived by hand and verified with finite differences. RoPE's norm-preservation, GQA's KV-cache equivalence, and Lion's sign-update magnitude property are all explicit tests, not hopeful assertions.
- **The code.** ~1,800 lines of clean Python. Each module's docstring explains why the design is what it is and cites the paper that motivated it.
- **The systems thinking.** KV caches, GQA, Lion's halved optimizer state, RoPE's relative-position generalization — every one of these v0.2 choices is a memory or bandwidth optimization that matters at deployment scale, not just an architectural curiosity.
- **The infrastructure.** uv, ruff, pyright, hypothesis, pre-commit, full CI matrix across Python 3.9–3.12, inline tool config, no `.flake8` clutter.

---

## License

MIT. See `LICENSE`.
