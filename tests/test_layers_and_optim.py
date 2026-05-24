"""End-to-end tests: train a small network and verify the loss actually decreases."""
import numpy as np
import pytest

import neuralforge as nf
import neuralforge.nn as nn
import neuralforge.optim as optim


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(42)


def test_mlp_learns_xor():
    """An MLP with one hidden layer should learn XOR — the canonical
    proof that we can fit a non-linearly-separable function."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([0, 1, 1, 0])

    model = nn.Sequential(
        nn.Linear(2, 16), nn.Tanh(),
        nn.Linear(16, 2),
    )
    opt = optim.Adam(model.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()

    x_t = nf.tensor(X)
    final_loss = None
    for step in range(500):
        opt.zero_grad()
        loss = crit(model(x_t), y)
        loss.backward()
        opt.step()
        final_loss = loss.data.item()

    assert final_loss < 0.05, f"XOR not learned (final loss {final_loss})"
    preds = model(x_t).data.argmax(axis=-1)
    np.testing.assert_array_equal(preds, y)


def test_sgd_decreases_loss():
    """Plain SGD on a quadratic should march the loss downward monotonically."""
    x = nf.tensor(np.random.randn(5), requires_grad=True)
    opt = optim.SGD([x], lr=0.1)
    losses = []
    for _ in range(50):
        opt.zero_grad()
        loss = (x * x).sum()
        loss.backward()
        opt.step()
        losses.append(loss.data.item())
    assert losses[-1] < losses[0] * 0.01


def test_adam_decreases_loss():
    x = nf.tensor(np.random.randn(5), requires_grad=True)
    opt = optim.Adam([x], lr=0.1)
    initial = (x * x).sum().data.item()
    for _ in range(100):
        opt.zero_grad()
        loss = (x * x).sum()
        loss.backward()
        opt.step()
    assert loss.data.item() < initial * 0.01


def test_parameter_collection():
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 5),
    )
    params = list(model.parameters())
    # 2 Linear layers x (weight + bias) = 4 parameters
    assert len(params) == 4
    expected_total = (10 * 20 + 20) + (20 * 5 + 5)
    assert sum(p.size for p in params) == expected_total


def test_train_eval_mode_dropout():
    """Dropout should be a no-op in eval mode."""
    drop = nn.Dropout(p=0.5)
    x = nf.tensor(np.ones((100, 100)))
    drop.eval()
    out_eval = drop(x)
    np.testing.assert_array_equal(out_eval.data, x.data)
    # In train mode, some elements should be zeroed.
    drop.train()
    out_train = drop(x)
    assert (out_train.data == 0).any()


def test_batchnorm_running_stats():
    """BatchNorm in eval mode should use running statistics, not batch stats."""
    bn = nn.BatchNorm1d(3)
    # Pass several batches in train mode to accumulate running stats.
    for _ in range(20):
        x = nf.tensor(np.random.randn(8, 3) * 2 + 5)  # mean ~5, var ~4
        _ = bn(x)
    # Running mean should be near 5, running var near 4.
    assert np.allclose(bn.running_mean, 5, atol=1.0)
    assert np.allclose(bn.running_var, 4, atol=2.0)


def test_layernorm_normalizes():
    ln = nn.LayerNorm(8)
    x = nf.tensor(np.random.randn(4, 8) * 10 + 50)
    out = ln(x)
    # After layer norm, mean over last dim should be ~0, std ~1 (before scale/shift).
    # With gamma=1, beta=0, output should be ~normalized.
    np.testing.assert_allclose(out.data.mean(axis=-1), np.zeros(4), atol=1e-6)
    np.testing.assert_allclose(out.data.std(axis=-1), np.ones(4), atol=1e-2)
