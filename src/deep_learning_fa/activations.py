"""Activation functions and their derivatives (scalar, stdlib only).

Each activation is a pair ``(f, f')`` where the derivative is expressed in
terms of the *pre-activation* value ``z`` (the convention the backprop code
in :mod:`.nn` uses).  Keeping them scalar and explicit is deliberate: this is
a teaching implementation, so every formula is visible.
"""

from __future__ import annotations

import math
from typing import Callable

Activation = tuple[Callable[[float], float], Callable[[float], float]]


def relu(z: float) -> float:
    """Rectified linear unit: ``max(0, z)``."""
    return z if z > 0.0 else 0.0


def relu_derivative(z: float) -> float:
    """Derivative of ReLU (subgradient 0 at the kink ``z == 0``)."""
    return 1.0 if z > 0.0 else 0.0


def tanh(z: float) -> float:
    """Hyperbolic tangent, range (-1, 1)."""
    return math.tanh(z)


def tanh_derivative(z: float) -> float:
    """Derivative of tanh: ``1 - tanh(z)^2``."""
    t = math.tanh(z)
    return 1.0 - t * t


def sigmoid(z: float) -> float:
    """Logistic sigmoid, numerically stable for large ``|z|``."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def sigmoid_derivative(z: float) -> float:
    """Derivative of the sigmoid: ``s(z) * (1 - s(z))``."""
    s = sigmoid(z)
    return s * (1.0 - s)


ACTIVATIONS: dict[str, Activation] = {
    "relu": (relu, relu_derivative),
    "tanh": (tanh, tanh_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
}


def get_activation(name: str) -> Activation:
    """Look up an activation by name, raising ``ValueError`` if unknown."""
    try:
        return ACTIVATIONS[name]
    except KeyError:
        known = ", ".join(sorted(ACTIVATIONS))
        raise ValueError(f"unknown activation {name!r}; choose one of: {known}") from None
