"""Simple Dataset / DataLoader for batching and shuffling."""
from __future__ import annotations

from typing import Iterator, Tuple
import numpy as np


class Dataset:
    """Abstract dataset interface — subclasses implement __len__ and __getitem__."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        raise NotImplementedError


class TensorDataset(Dataset):
    """Wraps parallel arrays so each ``__getitem__`` returns one (x, y) pair."""

    def __init__(self, *arrays: np.ndarray) -> None:
        assert all(a.shape[0] == arrays[0].shape[0] for a in arrays), \
            "All input arrays must have the same first dimension."
        self.arrays = arrays

    def __len__(self) -> int:
        return self.arrays[0].shape[0]

    def __getitem__(self, idx):
        return tuple(a[idx] for a in self.arrays)


class DataLoader:
    """Iterable that yields mini-batches with optional shuffling.

    Mirrors the PyTorch DataLoader interface closely enough that most
    training scripts can be ported with no changes.
    """

    def __init__(self, dataset: Dataset, batch_size: int = 32,
                 shuffle: bool = True, drop_last: bool = False) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self) -> Iterator:
        n = len(self.dataset)
        order = np.random.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            end = start + self.batch_size
            if end > n and self.drop_last:
                break
            batch_idx = order[start:end]
            yield self.dataset[batch_idx]

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
