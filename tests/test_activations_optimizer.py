"""Activations and optimizers: exact values, derivatives, Adam arithmetic."""

import math

import pytest

from deep_learning_fa.activations import (
    get_activation,
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
)
from deep_learning_fa.optimizer import Adam, SGD, zeros_like


def test_relu_values_and_derivative():
    assert relu(2.5) == 2.5
    assert relu(-1.0) == 0.0
    assert relu(0.0) == 0.0
    assert relu_derivative(0.1) == 1.0
    assert relu_derivative(-0.1) == 0.0


def test_tanh_values_and_derivative():
    assert tanh(0.0) == 0.0
    assert tanh(10.0) == pytest.approx(1.0)
    assert tanh_derivative(0.0) == 1.0
    z = 0.7
    numeric = (tanh(z + 1e-6) - tanh(z - 1e-6)) / 2e-6
    assert tanh_derivative(z) == pytest.approx(numeric, abs=1e-6)


def test_sigmoid_values_derivative_and_stability():
    assert sigmoid(0.0) == 0.5
    assert sigmoid_derivative(0.0) == 0.25
    assert sigmoid(1000.0) == 1.0  # no overflow
    assert sigmoid(-1000.0) == 0.0
    z = -1.3
    numeric = (sigmoid(z + 1e-6) - sigmoid(z - 1e-6)) / 2e-6
    assert sigmoid_derivative(z) == pytest.approx(numeric, abs=1e-6)


def test_unknown_activation_rejected():
    with pytest.raises(ValueError):
        get_activation("gelu")


def test_zeros_like_shapes():
    assert zeros_like([1.0, 2.0]) == [0.0, 0.0]
    assert zeros_like([[1.0], [2.0, 3.0]]) == [[0.0], [0.0, 0.0]]


def test_sgd_step_exact():
    params = [[1.0, 2.0]]
    SGD(lr=0.1).step(params, [[0.5, -1.0]])
    assert params == [[0.95, 2.1]]


def test_sgd_momentum_accumulates():
    params = [[1.0]]
    opt = SGD(lr=0.1, momentum=0.9)
    opt.step(params, [[1.0]])   # v=1.0  -> p=0.9
    opt.step(params, [[1.0]])   # v=1.9  -> p=0.71
    assert params[0][0] == pytest.approx(0.71)


def test_adam_first_step_is_lr_times_sign():
    # At t=1 bias correction makes m_hat=g and v_hat=g^2, so the update is
    # lr * g / (|g| + eps) ~= lr * sign(g), independent of |g|.
    params = [[1.0, 1.0]]
    Adam(lr=0.01).step(params, [[0.5, -2.0]])
    assert params[0][0] == pytest.approx(0.99, abs=1e-6)
    assert params[0][1] == pytest.approx(1.01, abs=1e-6)


def test_adam_step_matches_hand_computation():
    # Two steps with a constant gradient, computed by hand from the formula.
    lr, b1, b2, eps, g = 0.01, 0.9, 0.999, 1e-8, 0.3
    m = v = 0.0
    expected = 1.0
    for t in (1, 2):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        expected -= lr * m_hat / (math.sqrt(v_hat) + eps)
    params = [[1.0]]
    opt = Adam(lr=lr, beta1=b1, beta2=b2, eps=eps)
    opt.step(params, [[g]])
    opt.step(params, [[g]])
    assert params[0][0] == pytest.approx(expected, rel=1e-12)
    assert opt.t == 2


def test_adam_rejects_bad_hyperparameters():
    with pytest.raises(ValueError):
        Adam(lr=0.0)
    with pytest.raises(ValueError):
        Adam(beta1=1.0)
    with pytest.raises(ValueError):
        SGD(lr=-0.1)
