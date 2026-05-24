"""Train an MLP on the classic 3-class spiral dataset.

This dataset is a standard benchmark for non-linear classifiers — three
interleaving spiral arms that no linear model can separate. A small
2-hidden-layer ReLU MLP nails it.
"""
from __future__ import annotations

import numpy as np

import neuralforge as nf
import neuralforge.nn as nn
import neuralforge.optim as optim


def make_spiral_dataset(n_per_class: int = 100, n_classes: int = 3, seed: int = 0):
    """Generate a 2D spiral dataset with n_classes interleaving arms."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_per_class * n_classes, 2))
    y = np.zeros(n_per_class * n_classes, dtype=np.int64)
    for j in range(n_classes):
        ix = slice(n_per_class * j, n_per_class * (j + 1))
        r = np.linspace(0.0, 1, n_per_class)
        t = np.linspace(j * 4, (j + 1) * 4, n_per_class) + rng.standard_normal(n_per_class) * 0.2
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = j
    return X, y


def main() -> None:
    np.random.seed(42)
    X, y = make_spiral_dataset(n_per_class=100, n_classes=3)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]}-D features, 3 classes")

    model = nn.Sequential(
        nn.Linear(2, 100), nn.ReLU(),
        nn.Linear(100, 100), nn.ReLU(),
        nn.Linear(100, 3),
    )
    print(f"Model: {model.num_parameters():,} parameters")

    opt = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    x_t = nf.tensor(X)
    for epoch in range(300):
        opt.zero_grad()
        logits = model(x_t)
        loss = crit(logits, y)
        loss.backward()
        opt.step()

        if epoch % 50 == 0 or epoch == 299:
            preds = logits.data.argmax(axis=1)
            acc = (preds == y).mean()
            print(f"epoch {epoch:3d}  loss={loss.data.item():.4f}  acc={acc*100:.1f}%")

    print("\nDone. The model has learned a non-linearly separable boundary.")


if __name__ == "__main__":
    main()
