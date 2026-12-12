"""Numerical gradient checking: backprop vs central finite differences.

For every parameter ``p`` the numerical derivative is
``(L(p+eps) - L(p-eps)) / (2*eps)`` and the relative error is
``|analytic - numeric| / max(|analytic|, |numeric|, 1e-8)``.  A correct
backprop implementation on a small network gives a max relative error
around 1e-7..1e-9 with ``eps=1e-5``; anything near 1e-2 or above means a
bug.  (Avoid ReLU exactly at the kink when checking: a pre-activation of
precisely 0 has no derivative, so use tanh/sigmoid or a generic seed.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .nn import MLP


@dataclass
class GradientCheckResult:
    """Outcome of :func:`gradient_check`."""

    max_relative_error: float
    mean_relative_error: float
    parameters_checked: int
    eps: float

    @property
    def passed(self) -> bool:
        """True when the max relative error is below 1e-5."""
        return self.max_relative_error < 1e-5

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "max_relative_error": self.max_relative_error,
            "mean_relative_error": self.mean_relative_error,
            "parameters_checked": self.parameters_checked,
            "eps": self.eps,
            "passed": self.passed,
        }


def gradient_check(
    model: MLP,
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    eps: float = 1e-5,
) -> GradientCheckResult:
    """Compare analytic gradients with central finite differences.

    The model's parameters are restored exactly after each perturbation.
    Cost is two loss evaluations per parameter, so use a small network.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    _, analytic = model.loss_and_gradients(X, y)
    errors: list[float] = []

    def check_array(param: object, grad: object) -> None:
        assert isinstance(param, list) and isinstance(grad, list)
        for i in range(len(param)):
            if isinstance(param[i], list):
                check_array(param[i], grad[i])
                continue
            original = param[i]
            param[i] = original + eps
            loss_plus = model.loss(X, y)
            param[i] = original - eps
            loss_minus = model.loss(X, y)
            param[i] = original
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            denominator = max(abs(grad[i]), abs(numeric), 1e-8)
            errors.append(abs(grad[i] - numeric) / denominator)

    for param, grad in zip(model.parameters(), analytic):
        check_array(param, grad)

    return GradientCheckResult(
        max_relative_error=max(errors) if errors else 0.0,
        mean_relative_error=sum(errors) / len(errors) if errors else 0.0,
        parameters_checked=len(errors),
        eps=eps,
    )
