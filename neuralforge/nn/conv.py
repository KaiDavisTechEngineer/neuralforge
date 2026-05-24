"""2D convolution layer implemented via im2col.

Why im2col?
-----------
A naive Conv2D implementation uses 6 nested loops (batch, out_channels,
out_height, out_width, kernel_h, kernel_w) and is unusably slow in pure
Python. The im2col trick reshapes the input so that convolution becomes
a single matrix multiplication — which NumPy executes at BLAS speed.
This is the same trick used by Caffe, cuDNN's IMPLICIT_GEMM algorithm,
and many CPU inference engines.
"""
from __future__ import annotations

import math
import numpy as np

from neuralforge.nn.module import Module, Parameter
from neuralforge.tensor import Tensor


def _im2col(x: np.ndarray, kh: int, kw: int, stride: int, pad: int) -> np.ndarray:
    """Convert (N, C, H, W) input into a (N, C*kh*kw, out_h*out_w) matrix.

    Each column of the output contains every input value that contributes
    to one spatial location of the output feature map.
    """
    n, c, h, w = x.shape
    out_h = (h + 2 * pad - kh) // stride + 1
    out_w = (w + 2 * pad - kw) // stride + 1
    if pad > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.zeros((n, c, kh, kw, out_h, out_w))
    for i in range(kh):
        i_max = i + stride * out_h
        for j in range(kw):
            j_max = j + stride * out_w
            cols[:, :, i, j, :, :] = x[:, :, i:i_max:stride, j:j_max:stride]
    # (N, C, kh, kw, out_h, out_w) -> (N, C*kh*kw, out_h*out_w)
    return cols.transpose(0, 1, 2, 3, 4, 5).reshape(n, c * kh * kw, out_h * out_w)


def _col2im(cols: np.ndarray, x_shape, kh, kw, stride, pad):
    """Inverse of im2col — used during backward to accumulate input gradients."""
    n, c, h, w = x_shape
    out_h = (h + 2 * pad - kh) // stride + 1
    out_w = (w + 2 * pad - kw) // stride + 1
    cols = cols.reshape(n, c, kh, kw, out_h, out_w)
    padded = np.zeros((n, c, h + 2 * pad, w + 2 * pad))
    for i in range(kh):
        i_max = i + stride * out_h
        for j in range(kw):
            j_max = j + stride * out_w
            padded[:, :, i:i_max:stride, j:j_max:stride] += cols[:, :, i, j, :, :]
    return padded[:, :, pad:pad + h, pad:pad + w] if pad > 0 else padded


class Conv2d(Module):
    """2D convolution: y = conv(x, weight) + bias.

    Parameters
    ----------
    in_channels, out_channels : int
        Channel counts.
    kernel_size : int or (int, int)
        Spatial extent of the kernel.
    stride : int
        Stride for each spatial dim (same in both).
    padding : int
        Zero-padding added to all four sides of the input.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size,
                 stride: int = 1, padding: int = 0, bias: bool = True) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kh = kw = kernel_size
        else:
            kh, kw = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kh, kw
        self.stride = stride
        self.padding = padding

        # Kaiming init suited to ReLU networks.
        fan_in = in_channels * kh * kw
        bound = math.sqrt(6.0 / fan_in)
        self.weight = Parameter(
            np.random.uniform(-bound, bound, (out_channels, in_channels, kh, kw))
        )
        if bias:
            self.bias = Parameter(np.zeros(out_channels))
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        # Forward is a custom op since im2col logic is non-trivial — define
        # the grad_fn manually rather than composing many small Tensor ops.
        x_data = x.data
        w_data = self.weight.data
        b_data = self.bias.data if self.bias is not None else None
        n = x_data.shape[0]
        out_h = (x_data.shape[2] + 2 * self.padding - self.kh) // self.stride + 1
        out_w = (x_data.shape[3] + 2 * self.padding - self.kw) // self.stride + 1

        cols = _im2col(x_data, self.kh, self.kw, self.stride, self.padding)
        # cols: (N, C*kh*kw, out_h*out_w);  weight reshaped: (out_C, C*kh*kw)
        w_flat = w_data.reshape(self.out_channels, -1)
        # Result: (N, out_C, out_h*out_w) -> (N, out_C, out_h, out_w)
        out = np.einsum("nij,oi->noj", cols, w_flat).reshape(n, self.out_channels, out_h, out_w)
        if b_data is not None:
            out = out + b_data.reshape(1, -1, 1, 1)

        requires = x.requires_grad or self.weight.requires_grad
        parents = tuple(p for p in (x, self.weight, self.bias) if p is not None and p.requires_grad)

        # Capture references for backward.
        x_ref, w_ref, b_ref = x, self.weight, self.bias
        x_shape = x_data.shape
        kh, kw, stride, pad = self.kh, self.kw, self.stride, self.padding
        out_C = self.out_channels

        def grad_fn(g: np.ndarray) -> None:
            # g: (N, out_C, out_h, out_w)
            g_flat = g.reshape(n, out_C, -1)  # (N, out_C, out_h*out_w)
            # dW: sum over batch of  g_flat @ cols^T
            dw = np.einsum("noj,nij->oi", g_flat, cols).reshape(w_data.shape)
            Tensor._accumulate(w_ref, dw)
            if b_ref is not None:
                Tensor._accumulate(b_ref, g.sum(axis=(0, 2, 3)))
            # dX: spread g back through cols, then col2im.
            dcols = np.einsum("noj,oi->nij", g_flat, w_flat)
            dx = _col2im(dcols, x_shape, kh, kw, stride, pad)
            Tensor._accumulate(x_ref, dx)

        return Tensor(out, requires, grad_fn if requires else None, parents)

    def __repr__(self) -> str:
        return (f"Conv2d({self.in_channels}, {self.out_channels}, "
                f"kernel_size=({self.kh}, {self.kw}), stride={self.stride}, "
                f"padding={self.padding})")
