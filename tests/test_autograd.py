"""Numerical gradient-check tests for every non-trivial op and layer.

These tests perturb each parameter by ±epsilon and compare the resulting
finite-difference gradient against the analytical backward. This is the
single most important test suite — if these pass, the autograd is correct.
"""
import numpy as np
import pytest

import neuralforge as nf
import neuralforge.nn as nn


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)


def test_gradcheck_basic_arith():
    x = nf.tensor(np.random.randn(3, 4), requires_grad=True)
    y = nf.tensor(np.random.randn(3, 4), requires_grad=True)
    nf.gradcheck(lambda x, y: ((x + y) * (x - y)).sum(), [x, y])


def test_gradcheck_division():
    x = nf.tensor(np.random.randn(3, 3) + 2.0, requires_grad=True)  # away from 0
    y = nf.tensor(np.random.randn(3, 3) + 2.0, requires_grad=True)
    nf.gradcheck(lambda x, y: (x / y).sum(), [x, y])


def test_gradcheck_exp_log():
    x = nf.tensor(np.random.rand(4) + 0.5, requires_grad=True)
    nf.gradcheck(lambda x: x.exp().log().sum(), [x])


def test_gradcheck_power():
    x = nf.tensor(np.random.rand(3, 2) + 0.5, requires_grad=True)
    nf.gradcheck(lambda x: (x ** 3).sum(), [x])


def test_gradcheck_relu():
    x = nf.tensor(np.random.randn(5), requires_grad=True)
    nf.gradcheck(lambda x: x.relu().sum(), [x])


def test_gradcheck_tanh():
    x = nf.tensor(np.random.randn(4), requires_grad=True)
    nf.gradcheck(lambda x: x.tanh().sum(), [x])


def test_gradcheck_sigmoid():
    x = nf.tensor(np.random.randn(4), requires_grad=True)
    nf.gradcheck(lambda x: x.sigmoid().sum(), [x])


def test_gradcheck_softmax():
    x = nf.tensor(np.random.randn(3, 4), requires_grad=True)
    nf.gradcheck(lambda x: x.softmax(axis=-1).sum(), [x])


def test_gradcheck_linear_layer():
    layer = nn.Linear(4, 3)
    x = nf.tensor(np.random.randn(2, 4), requires_grad=True)
    nf.gradcheck(lambda x: layer(x).sum(), [x])


def test_gradcheck_layernorm():
    ln = nn.LayerNorm(6)
    x = nf.tensor(np.random.randn(2, 6), requires_grad=True)
    nf.gradcheck(lambda x: ln(x).sum(), [x])


def test_gradcheck_cross_entropy():
    logits = nf.tensor(np.random.randn(3, 4), requires_grad=True)
    labels = np.array([0, 2, 1])
    nf.gradcheck(lambda l: nn.CrossEntropyLoss()(l, labels), [logits])


def test_gradcheck_conv2d():
    conv = nn.Conv2d(2, 3, kernel_size=3, padding=1)
    x = nf.tensor(np.random.randn(1, 2, 5, 5), requires_grad=True)
    nf.gradcheck(lambda x: conv(x).sum(), [x], eps=1e-5, atol=1e-3, rtol=1e-2)


def test_gradcheck_attention():
    mha = nn.MultiHeadAttention(embed_dim=8, num_heads=2)
    mha.eval()
    x = nf.tensor(np.random.randn(2, 3, 8), requires_grad=True)
    nf.gradcheck(lambda x: mha(x).sum(), [x], eps=1e-5, atol=1e-3, rtol=1e-2)
