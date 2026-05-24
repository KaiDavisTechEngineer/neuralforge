"""Tests for the core Tensor class and autograd engine."""
import numpy as np
import pytest

import neuralforge as nf


def test_add_and_sub_grad():
    x = nf.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = nf.tensor([4.0, 5.0, 6.0], requires_grad=True)
    z = (x + y - x * 2).sum()
    z.backward()
    np.testing.assert_allclose(x.grad, [-1, -1, -1])
    np.testing.assert_allclose(y.grad, [1, 1, 1])


def test_broadcasting_grad():
    # Adding a (1, 3) bias to a (4, 3) matrix should produce a bias gradient
    # that's the sum-over-batch of the upstream gradient.
    x = nf.tensor(np.ones((4, 3)), requires_grad=True)
    b = nf.tensor(np.zeros((1, 3)), requires_grad=True)
    out = (x + b).sum()
    out.backward()
    np.testing.assert_allclose(b.grad, np.array([[4.0, 4.0, 4.0]]))


def test_matmul_grad():
    A = nf.tensor(np.random.randn(3, 4), requires_grad=True)
    B = nf.tensor(np.random.randn(4, 5), requires_grad=True)
    out = (A @ B).sum()
    out.backward()
    # dA = upstream_grad @ B^T = ones((3,5)) @ B^T = row-sums of B replicated
    np.testing.assert_allclose(A.grad, np.ones((3, 5)) @ B.data.T)
    np.testing.assert_allclose(B.grad, A.data.T @ np.ones((3, 5)))


def test_relu_grad():
    x = nf.tensor([-2.0, -1.0, 0.5, 3.0], requires_grad=True)
    y = x.relu().sum()
    y.backward()
    np.testing.assert_allclose(x.grad, [0, 0, 1, 1])


def test_chain_rule():
    # f(x) = sin-like via tanh; d/dx tanh(x) = 1 - tanh(x)^2
    x = nf.tensor([0.5, 1.0, 1.5], requires_grad=True)
    y = x.tanh().sum()
    y.backward()
    expected = 1 - np.tanh(x.data) ** 2
    np.testing.assert_allclose(x.grad, expected, atol=1e-12)


def test_gradient_accumulation():
    # Calling backward twice without zeroing should accumulate.
    x = nf.tensor([1.0, 2.0], requires_grad=True)
    (x * 3).sum().backward()
    (x * 5).sum().backward()
    np.testing.assert_allclose(x.grad, [8, 8])


def test_zero_grad():
    x = nf.tensor([1.0, 2.0], requires_grad=True)
    (x * 3).sum().backward()
    x.zero_grad()
    assert x.grad is None


def test_detach_severs_graph():
    x = nf.tensor([1.0, 2.0], requires_grad=True)
    y = x.detach()
    assert not y.requires_grad
    # y has no grad_fn, so .sum().backward() should fail.
    with pytest.raises(RuntimeError):
        y.sum().backward()


def test_softmax_sums_to_one():
    x = nf.tensor(np.random.randn(5, 4))
    p = x.softmax(axis=-1)
    np.testing.assert_allclose(p.data.sum(axis=-1), np.ones(5), atol=1e-12)


def test_log_softmax_equivalent_to_log_then_softmax():
    x = nf.tensor(np.random.randn(3, 5))
    a = x.log_softmax(axis=-1).data
    b = np.log(x.softmax(axis=-1).data)
    np.testing.assert_allclose(a, b, atol=1e-10)
