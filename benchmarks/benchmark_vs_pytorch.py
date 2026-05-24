"""Benchmark NeuralForge against PyTorch on equivalent workloads.

Run with:  python benchmarks/benchmark_vs_pytorch.py

Requires:  pip install torch  (optional — script gracefully skips if absent)

The intent is not to *beat* PyTorch (PyTorch has decades of C++/CUDA work
behind it and we are pure-Python NumPy). The intent is to demonstrate
that the *numerical results* agree to high precision, which is the real
correctness bar for a framework.
"""
from __future__ import annotations

import time
import numpy as np

import neuralforge as nf
import neuralforge.nn as nn

try:
    import torch
    import torch.nn as tnn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def time_it(fn, n_warmup: int = 3, n_iter: int = 10) -> float:
    for _ in range(n_warmup):
        fn()
    start = time.perf_counter()
    for _ in range(n_iter):
        fn()
    return (time.perf_counter() - start) / n_iter


def bench_linear() -> None:
    print("\n=== Linear layer forward+backward (batch=64, in=512, out=256) ===")
    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((64, 512))

    # NeuralForge
    layer = nn.Linear(512, 256)
    def run_nf():
        x = nf.tensor(x_np, requires_grad=True)
        out = layer(x).sum()
        out.backward()
    nf_time = time_it(run_nf)
    print(f"  NeuralForge: {nf_time*1000:.2f} ms/iter")

    if HAS_TORCH:
        torch.manual_seed(0)
        tlayer = tnn.Linear(512, 256)
        # Copy weights for fair numerical comparison.
        with torch.no_grad():
            tlayer.weight.copy_(torch.from_numpy(layer.weight.data))
            tlayer.bias.copy_(torch.from_numpy(layer.bias.data))
        x_t = torch.from_numpy(x_np).requires_grad_(True)
        def run_torch():
            x = x_t.clone().detach().requires_grad_(True)
            out = tlayer(x).sum()
            out.backward()
        t_time = time_it(run_torch)
        print(f"  PyTorch    : {t_time*1000:.2f} ms/iter")
        print(f"  Slowdown   : {nf_time/t_time:.1f}x")

        # Numerical agreement.
        x = nf.tensor(x_np); y_nf = layer(x).data
        with torch.no_grad():
            y_t = tlayer(torch.from_numpy(x_np)).numpy()
        max_diff = np.abs(y_nf - y_t).max()
        print(f"  Max abs forward-output difference: {max_diff:.2e}")


def bench_conv() -> None:
    print("\n=== Conv2d forward+backward (batch=4, 3->16, 8x8 input, kernel=3) ===")
    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((4, 3, 8, 8))

    layer = nn.Conv2d(3, 16, kernel_size=3, padding=1)
    def run_nf():
        x = nf.tensor(x_np, requires_grad=True)
        out = layer(x).sum()
        out.backward()
    nf_time = time_it(run_nf, n_iter=5)
    print(f"  NeuralForge: {nf_time*1000:.2f} ms/iter")

    if HAS_TORCH:
        tlayer = tnn.Conv2d(3, 16, kernel_size=3, padding=1)
        with torch.no_grad():
            tlayer.weight.copy_(torch.from_numpy(layer.weight.data))
            tlayer.bias.copy_(torch.from_numpy(layer.bias.data))
        def run_torch():
            x = torch.from_numpy(x_np).requires_grad_(True)
            out = tlayer(x).sum()
            out.backward()
        t_time = time_it(run_torch, n_iter=5)
        print(f"  PyTorch    : {t_time*1000:.2f} ms/iter")
        print(f"  Slowdown   : {nf_time/t_time:.1f}x")

        y_nf = layer(nf.tensor(x_np)).data
        with torch.no_grad():
            y_t = tlayer(torch.from_numpy(x_np)).numpy()
        max_diff = np.abs(y_nf - y_t).max()
        print(f"  Max abs forward-output difference: {max_diff:.2e}")


if __name__ == "__main__":
    bench_linear()
    bench_conv()
    if not HAS_TORCH:
        print("\n(PyTorch not installed — install with `pip install torch` for comparisons.)")
