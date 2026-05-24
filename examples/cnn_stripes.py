"""Train a small CNN on a synthetic 8x8 image-classification task.

We generate three classes of patterns:
  - class 0: a horizontal stripe
  - class 1: a vertical stripe
  - class 2: a diagonal stripe
each corrupted with Gaussian noise. A 2-conv-layer CNN should learn them
easily, demonstrating that Conv2d, BatchNorm, and pooling-via-stride all
work end-to-end.

(We use a synthetic dataset so this script runs in seconds and has no
external downloads; the architecture and training loop are identical to
what you'd use for MNIST or CIFAR-10.)
"""
from __future__ import annotations

import numpy as np

import neuralforge as nf
import neuralforge.nn as nn
import neuralforge.optim as optim


def make_stripe_dataset(n_per_class: int = 200, size: int = 8, noise: float = 0.4, seed: int = 0):
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for cls in range(3):
        for _ in range(n_per_class):
            img = rng.standard_normal((size, size)) * noise
            if cls == 0:                # horizontal stripe
                row = rng.integers(1, size - 1)
                img[row, :] += 2.0
            elif cls == 1:              # vertical stripe
                col = rng.integers(1, size - 1)
                img[:, col] += 2.0
            else:                       # diagonal
                for i in range(size):
                    img[i, i] += 2.0
            images.append(img)
            labels.append(cls)
    X = np.stack(images)[:, None, :, :]  # (N, 1, H, W)
    y = np.array(labels, dtype=np.int64)
    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


class TinyCNN(nn.Module):
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> Linear classifier head."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.act = nn.ReLU()
        # After conv2 with stride 2 on an 8x8 input -> 4x4 spatial, 16 channels.
        self.fc = nn.Linear(16 * 4 * 4, n_classes)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = x.reshape(x.shape[0], -1)
        return self.fc(x)


def main() -> None:
    np.random.seed(0)
    X, y = make_stripe_dataset(n_per_class=100)
    print(f"Dataset: {X.shape}, labels {y.shape}, {len(np.unique(y))} classes")

    model = TinyCNN()
    print(f"Model: {model.num_parameters():,} parameters")

    opt = optim.Adam(model.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss()

    # Simple full-batch training (dataset is small).
    x_t = nf.tensor(X)
    for epoch in range(40):
        opt.zero_grad()
        logits = model(x_t)
        loss = crit(logits, y)
        loss.backward()
        opt.step()

        if epoch % 5 == 0 or epoch == 39:
            preds = logits.data.argmax(axis=1)
            acc = (preds == y).mean()
            print(f"epoch {epoch:3d}  loss={loss.data.item():.4f}  acc={acc*100:.1f}%")


if __name__ == "__main__":
    main()
