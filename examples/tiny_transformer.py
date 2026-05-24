"""Train a tiny character-level transformer to predict the next character.

This example builds an actual decoder-only transformer (the same
architecture family as GPT) and trains it to memorize a short corpus.
Watching the loss drop and seeing it generate plausible continuations
proves the attention machinery is correct end-to-end.

We use a small ASCII corpus so this runs on a laptop in seconds without
any external data downloads.
"""
from __future__ import annotations

import numpy as np

import neuralforge as nf
import neuralforge.nn as nn
import neuralforge.optim as optim


CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "the lazy dog naps under the warm sun. "
    "the fox watches the dog and laughs softly. "
    "the dog yawns. the sun sets. the night arrives. "
) * 10


class TinyGPT(nn.Module):
    """Decoder-only transformer for character-level language modeling."""

    def __init__(self, vocab_size: int, embed_dim: int = 64, num_heads: int = 4,
                 num_layers: int = 2, ff_dim: int = 128, max_len: int = 64,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        for i in range(num_layers):
            setattr(self, f"block_{i}",
                    nn.TransformerBlock(embed_dim, num_heads, ff_dim,
                                         dropout=dropout, causal=True))
        self._n_layers = num_layers
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)
        self.max_len = max_len

    def forward(self, idx):
        # idx: (B, T) integer tokens
        B, T = idx.shape if hasattr(idx, "shape") else (idx.data.shape if hasattr(idx, "data") else (None, None))
        if hasattr(idx, "data"):
            T = idx.data.shape[1]
            B = idx.data.shape[0]
        positions = np.tile(np.arange(T), (B, 1))
        x = self.token_emb(idx) + self.pos_emb(positions)
        for i in range(self._n_layers):
            x = getattr(self, f"block_{i}")(x)
        x = self.ln_f(x)
        return self.head(x)


def main() -> None:
    np.random.seed(0)

    # Build char vocabulary.
    chars = sorted(set(CORPUS))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    V = len(chars)
    print(f"Corpus: {len(CORPUS)} chars, vocab size {V}")

    data = np.array([stoi[c] for c in CORPUS], dtype=np.int64)

    # Hyperparameters
    block_size = 32
    batch_size = 16
    n_iters = 200

    model = TinyGPT(vocab_size=V, embed_dim=32, num_heads=4, num_layers=2,
                    ff_dim=64, max_len=block_size)
    print(f"Model: {model.num_parameters():,} parameters")

    opt = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()

    def get_batch():
        ix = np.random.randint(0, len(data) - block_size - 1, batch_size)
        x = np.stack([data[i:i+block_size] for i in ix])
        y = np.stack([data[i+1:i+block_size+1] for i in ix])
        return x, y

    for step in range(n_iters):
        x, y = get_batch()
        opt.zero_grad()
        logits = model(nf.tensor(x))  # (B, T, V)
        # Flatten for cross-entropy: (B*T, V) vs (B*T,)
        B, T, _ = logits.shape
        loss = crit(logits.reshape(B*T, V), y.reshape(-1))
        loss.backward()
        opt.step()

        if step % 20 == 0 or step == n_iters - 1:
            print(f"step {step:3d}  loss={loss.data.item():.4f}")

    # Greedy generation.
    print("\nGreedy generation from 'the':")
    model.eval()
    context = np.array([[stoi[c] for c in "the "]])
    for _ in range(60):
        ctx_input = context[:, -block_size:]
        logits = model(nf.tensor(ctx_input)).data        # (1, T, V)
        next_id = int(np.argmax(logits[0, -1]))
        context = np.concatenate([context, [[next_id]]], axis=1)
    print("  " + "".join(itos[int(i)] for i in context[0]))


if __name__ == "__main__":
    main()
