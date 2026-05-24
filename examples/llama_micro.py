"""Train a micro Llama-style model on a tiny character corpus.

This is the v0.2 showcase: a complete Llama-style decoder-only language
model built from the modern primitive set — RMSNorm, RoPE, Grouped-Query
Attention, SwiGLU FFN, weight-tied input/output embeddings — trained with
the Lion optimizer and the WSD learning-rate schedule, then sampled at
inference time with the modern min-p sampler.

Compared to the older ``tiny_transformer.py`` (GPT-2 style: LayerNorm +
sinusoidal positions + MHA + GELU MLP + AdamW + cosine schedule), this
script swaps every single component for its 2024+ replacement. The point
is not that one trains better than the other at this scale — they're both
fine on a 200-character corpus — but that this script demonstrates the
full modern stack working together end-to-end.

Run::

    python examples/llama_micro.py

Runs in under 30 seconds on a laptop CPU.
"""
from __future__ import annotations

import numpy as np

import neuralforge as nf
import neuralforge.nn as nn
import neuralforge.optim as optim
import neuralforge.inference as inference


CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "the lazy dog naps under the warm sun. "
    "the fox watches the dog and laughs softly. "
    "the dog yawns. the sun sets. the night arrives. "
)


def encode(text: str, stoi: dict[str, int]) -> np.ndarray:
    return np.array([stoi[c] for c in text], dtype=np.int64)


def decode(ids: np.ndarray, itos: dict[int, str]) -> str:
    return "".join(itos[int(i)] for i in ids)


def make_batches(data_ids: np.ndarray, batch_size: int, seq_len: int,
                 rng: np.random.Generator):
    """Yield random (input, target) pairs where target is input shifted by 1."""
    while True:
        starts = rng.integers(0, len(data_ids) - seq_len - 1, size=batch_size)
        x = np.stack([data_ids[s:s + seq_len] for s in starts])
        y = np.stack([data_ids[s + 1:s + seq_len + 1] for s in starts])
        yield x.astype(np.float64), y.astype(np.int64)


def main() -> None:
    # ---------- corpus → vocab ----------------------------------------
    chars = sorted(set(CORPUS))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data_ids = encode(CORPUS * 50, stoi)  # repeat to give the trainer enough material
    print(f"corpus: {len(data_ids):,} chars, vocab={vocab_size}")

    # ---------- micro-Llama -------------------------------------------
    model = nn.LlamaForCausalLM(
        vocab_size=vocab_size,
        embed_dim=64,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,           # GQA: 4 query heads sharing 2 KV heads
        ffn_hidden_dim=128,       # explicit, since 8/3 of 64 rounds up to 192
        max_seq_len=128,
        rope_base=10000.0,
        tie_embeddings=True,      # weight-tied LM head, Llama-style
    )
    n_params = sum(p.data.size for p in model.parameters())
    print(f"micro-Llama: {n_params:,} parameters "
          f"(RMSNorm + RoPE + GQA + SwiGLU, weight-tied head)")

    # ---------- training: Lion + WSD ----------------------------------
    total_steps = 400
    opt = optim.Lion(model.parameters(), lr=3e-3, betas=(0.9, 0.99),
                     weight_decay=0.01)
    sched = optim.WarmupStableDecay(
        opt,
        warmup_steps=30,
        total_steps=total_steps,
        decay_steps=80,
        min_lr_ratio=0.1,
        decay_type="cosine",
    )
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(0)
    batches = make_batches(data_ids, batch_size=16, seq_len=32, rng=rng)

    print(f"training for {total_steps} steps with Lion + WSD")
    for step in range(1, total_steps + 1):
        x, y = next(batches)
        opt.zero_grad()
        logits = model(nf.Tensor(x), causal=True)
        B, T, V = logits.shape
        loss = loss_fn(logits.reshape(B * T, V), nf.Tensor(y.reshape(B * T)))
        loss.backward()
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            print(f"  step {step:4d}  loss={loss.data.item():.4f}  lr={opt.lr:.5f}")

    # ---------- sampling with KV cache + min-p ------------------------
    print("\nsampling with min-p (the modern default; Nguyen 2024)")
    model.eval()
    prompt = "the "
    prompt_ids = encode(prompt, stoi)
    out_ids = inference.generate(
        model,
        prompt_ids,
        max_new_tokens=80,
        temperature=0.7,
        min_p=0.05,         # llama.cpp / vLLM modern default
        rng=np.random.default_rng(0),
    )
    print(f"  prompt   : {prompt!r}")
    print(f"  generated: {decode(out_ids, itos)!r}")


if __name__ == "__main__":
    main()
