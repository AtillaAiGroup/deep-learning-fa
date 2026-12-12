"""Optimizers operating on nested lists of floats (stdlib only).

Parameters and gradients are represented as a list of arrays, where each
array is either a flat ``list[float]`` (biases) or a ``list[list[float]]``
(weight matrices).  Both optimizers mutate the parameters in place.
"""

from __future__ import annotations

import math
from typing import Union

Array = Union[list[float], list[list[float]]]


def zeros_like(array: Array) -> Array:
    """Return a zero array with the same shape as ``array``."""
    if array and isinstance(array[0], list):
        return [[0.0] * len(row) for row in array]  # type: ignore[union-attr]
    return [0.0] * len(array)


class SGD:
    """Plain (mini-batch) stochastic gradient descent, optional momentum."""

    def __init__(self, lr: float = 0.05, momentum: float = 0.0) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.lr = lr
        self.momentum = momentum
        self._velocity: list[Array] | None = None

    def step(self, params: list[Array], grads: list[Array]) -> None:
        """Apply one SGD update in place: ``p -= lr * grad`` (with momentum)."""
        if self._velocity is None:
            self._velocity = [zeros_like(p) for p in params]
        for param, grad, velocity in zip(params, grads, self._velocity):
            self._update(param, grad, velocity)

    def _update(self, param: Array, grad: Array, velocity: Array) -> None:
        if param and isinstance(param[0], list):
            for p_row, g_row, v_row in zip(param, grad, velocity):  # type: ignore[arg-type]
                self._update(p_row, g_row, v_row)  # type: ignore[arg-type]
            return
        for i in range(len(param)):
            velocity[i] = self.momentum * velocity[i] + grad[i]  # type: ignore[index]
            param[i] -= self.lr * velocity[i]  # type: ignore[index]


class Adam:
    """Adam optimizer (Kingma & Ba, 2015) with bias correction.

    Per parameter element, at step ``t`` (starting at 1)::

        m = beta1*m + (1-beta1)*g
        v = beta2*v + (1-beta2)*g^2
        m_hat = m / (1 - beta1^t);  v_hat = v / (1 - beta2^t)
        p -= lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(
        self,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self._m: list[Array] | None = None
        self._v: list[Array] | None = None

    def step(self, params: list[Array], grads: list[Array]) -> None:
        """Apply one Adam update in place."""
        if self._m is None or self._v is None:
            self._m = [zeros_like(p) for p in params]
            self._v = [zeros_like(p) for p in params]
        self.t += 1
        bias_correction1 = 1.0 - self.beta1**self.t
        bias_correction2 = 1.0 - self.beta2**self.t
        for param, grad, m, v in zip(params, grads, self._m, self._v):
            self._update(param, grad, m, v, bias_correction1, bias_correction2)

    def _update(
        self,
        param: Array,
        grad: Array,
        m: Array,
        v: Array,
        bias_correction1: float,
        bias_correction2: float,
    ) -> None:
        if param and isinstance(param[0], list):
            for p_row, g_row, m_row, v_row in zip(param, grad, m, v):  # type: ignore[arg-type]
                self._update(p_row, g_row, m_row, v_row, bias_correction1, bias_correction2)  # type: ignore[arg-type]
            return
        for i in range(len(param)):
            g = grad[i]  # type: ignore[index]
            m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * g  # type: ignore[index]
            v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * g * g  # type: ignore[index]
            m_hat = m[i] / bias_correction1  # type: ignore[index]
            v_hat = v[i] / bias_correction2  # type: ignore[index]
            param[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)  # type: ignore[index]
