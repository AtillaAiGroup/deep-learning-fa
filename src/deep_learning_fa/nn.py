"""A multilayer perceptron (MLP) classifier from scratch.

Pure standard-library Python: weights are nested lists, the forward pass is
explicit loops, and gradients come from hand-written backpropagation of the
softmax cross-entropy loss.  This is a *teaching* implementation — clear
rather than fast.  AtillAI's production systems use PyTorch
(https://atillai.ir); nothing here is meant to compete with it.

Layout convention: ``weights[l][i][j]`` connects unit ``i`` of layer ``l``
to unit ``j`` of layer ``l + 1``; ``biases[l][j]`` is the bias of unit ``j``
in layer ``l + 1``.  Hidden layers use the chosen activation; the output
layer is softmax, trained with mean cross-entropy.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .activations import get_activation
from .optimizer import Adam, Array, SGD

Vector = list[float]
Matrix = list[list[float]]


@dataclass
class EpochRecord:
    """Training/validation metrics for one epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float | None = None
    val_accuracy: float | None = None

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_accuracy": self.train_accuracy,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
        }


@dataclass
class History:
    """Per-epoch records returned by :meth:`MLP.fit`."""

    records: list[EpochRecord] = field(default_factory=list)

    @property
    def train_losses(self) -> list[float]:
        return [r.train_loss for r in self.records]

    @property
    def val_losses(self) -> list[float]:
        return [r.val_loss for r in self.records if r.val_loss is not None]

    def to_dict(self) -> dict[str, list[dict[str, float | int | None]]]:
        return {"epochs": [r.to_dict() for r in self.records]}

    def to_json(self, **kwargs: object) -> str:
        return json.dumps(self.to_dict(), **kwargs)  # type: ignore[arg-type]


def softmax(logits: Sequence[float]) -> Vector:
    """Numerically stable softmax."""
    peak = max(logits)
    exps = [math.exp(z - peak) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


class MLP:
    """Fully-connected classifier trained by mini-batch gradient descent.

    >>> model = MLP([2, 8, 2], activation="tanh", seed=0)
    >>> history = model.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1], epochs=5)
    >>> len(history.records)
    5
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        activation: str = "relu",
        seed: int = 42,
    ) -> None:
        sizes = list(layer_sizes)
        if len(sizes) < 2 or any(s <= 0 for s in sizes):
            raise ValueError("layer_sizes must hold at least two positive sizes")
        self.layer_sizes = sizes
        self.activation_name = activation
        self._activation, self._activation_derivative = get_activation(activation)
        rng = random.Random(seed)
        self.weights: list[Matrix] = []
        self.biases: list[Vector] = []
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            # He initialisation for ReLU, Xavier/Glorot otherwise.
            scale = math.sqrt(2.0 / fan_in) if activation == "relu" else math.sqrt(1.0 / fan_in)
            self.weights.append(
                [[rng.gauss(0.0, scale) for _ in range(fan_out)] for _ in range(fan_in)]
            )
            self.biases.append([0.0] * fan_out)

    # ------------------------------------------------------------------ #
    # Forward pass / inference
    # ------------------------------------------------------------------ #
    def _forward(self, x: Sequence[float]) -> tuple[list[Vector], list[Vector]]:
        """Return ``(pre_activations, activations)`` for every layer.

        ``activations[0]`` is the input; the last activation is the softmax
        probability vector.
        """
        if len(x) != self.layer_sizes[0]:
            raise ValueError(
                f"expected input of length {self.layer_sizes[0]}, got {len(x)}"
            )
        pre_activations: list[Vector] = []
        activations: list[Vector] = [list(x)]
        last = len(self.weights) - 1
        for layer, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            previous = activations[-1]
            z = [
                biases[j] + sum(previous[i] * weights[i][j] for i in range(len(previous)))
                for j in range(len(biases))
            ]
            pre_activations.append(z)
            if layer == last:
                activations.append(softmax(z))
            else:
                activations.append([self._activation(value) for value in z])
        return pre_activations, activations

    def predict_proba_one(self, x: Sequence[float]) -> Vector:
        """Class probabilities for a single sample."""
        return self._forward(x)[1][-1]

    def predict_proba(self, X: Iterable[Sequence[float]]) -> list[Vector]:
        """Class probabilities for each row of ``X``."""
        return [self.predict_proba_one(x) for x in X]

    def predict_one(self, x: Sequence[float]) -> int:
        """Predicted class index for a single sample."""
        probabilities = self.predict_proba_one(x)
        return max(range(len(probabilities)), key=lambda i: probabilities[i])

    def predict(self, X: Iterable[Sequence[float]]) -> list[int]:
        """Predicted class indices for each row of ``X``."""
        return [self.predict_one(x) for x in X]

    def loss(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> float:
        """Mean softmax cross-entropy over the dataset."""
        self._check_dataset(X, y)
        total = 0.0
        for x, label in zip(X, y):
            probability = max(self.predict_proba_one(x)[label], 1e-12)
            total -= math.log(probability)
        return total / len(X)

    def accuracy(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> float:
        """Fraction of correctly classified samples."""
        self._check_dataset(X, y)
        correct = sum(1 for x, label in zip(X, y) if self.predict_one(x) == label)
        return correct / len(X)

    # ------------------------------------------------------------------ #
    # Backpropagation
    # ------------------------------------------------------------------ #
    def loss_and_gradients(
        self, X: Sequence[Sequence[float]], y: Sequence[int]
    ) -> tuple[float, list[Array]]:
        """Mean loss and its gradients w.r.t. every parameter.

        Gradients are returned in the same flat order as :meth:`parameters`:
        ``[W0, b0, W1, b1, ...]``.  This is the function the gradient
        checker (:mod:`.gradcheck`) verifies against numerical derivatives.
        """
        self._check_dataset(X, y)
        grad_weights: list[Matrix] = [
            [[0.0] * len(row) for row in weights] for weights in self.weights
        ]
        grad_biases: list[Vector] = [[0.0] * len(biases) for biases in self.biases]
        total_loss = 0.0

        for x, label in zip(X, y):
            pre_activations, activations = self._forward(x)
            probabilities = activations[-1]
            total_loss -= math.log(max(probabilities[label], 1e-12))

            # dL/dz at the output: softmax + cross-entropy collapses to p - onehot.
            delta = list(probabilities)
            delta[label] -= 1.0

            for layer in range(len(self.weights) - 1, -1, -1):
                previous = activations[layer]
                for i, value in enumerate(previous):
                    grad_row = grad_weights[layer][i]
                    for j, d in enumerate(delta):
                        grad_row[j] += value * d
                for j, d in enumerate(delta):
                    grad_biases[layer][j] += d
                if layer > 0:
                    weights = self.weights[layer]
                    z_previous = pre_activations[layer - 1]
                    delta = [
                        sum(weights[i][j] * delta[j] for j in range(len(delta)))
                        * self._activation_derivative(z_previous[i])
                        for i in range(len(previous))
                    ]

        n = len(X)
        gradients: list[Array] = []
        for grad_w, grad_b in zip(grad_weights, grad_biases):
            gradients.append([[value / n for value in row] for row in grad_w])
            gradients.append([value / n for value in grad_b])
        return total_loss / n, gradients

    def parameters(self) -> list[Array]:
        """All parameter arrays in gradient order: ``[W0, b0, W1, b1, ...]``.

        The returned lists are the model's own arrays (mutating them mutates
        the model), which is exactly what the optimizers rely on.
        """
        params: list[Array] = []
        for weights, biases in zip(self.weights, self.biases):
            params.append(weights)
            params.append(biases)
        return params

    def parameter_count(self) -> int:
        """Total number of trainable scalars."""
        return sum(len(row) for w in self.weights for row in w) + sum(
            len(b) for b in self.biases
        )

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        *,
        X_val: Sequence[Sequence[float]] | None = None,
        y_val: Sequence[int] | None = None,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 0.01,
        optimizer: str = "adam",
        seed: int = 42,
    ) -> History:
        """Train with mini-batches; return per-epoch train/val history.

        The shuffle order is driven by ``seed`` alone, so two runs with the
        same seed, data and hyper-parameters reproduce bit-for-bit.
        """
        self._check_dataset(X, y)
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must be given together")
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if optimizer == "adam":
            opt: Adam | SGD = Adam(lr=lr)
        elif optimizer == "sgd":
            opt = SGD(lr=lr)
        else:
            raise ValueError(f"unknown optimizer {optimizer!r}; choose 'adam' or 'sgd'")

        rng = random.Random(seed)
        indices = list(range(len(X)))
        history = History()
        for epoch in range(1, epochs + 1):
            rng.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                batch = indices[start : start + batch_size]
                _, gradients = self.loss_and_gradients(
                    [X[i] for i in batch], [y[i] for i in batch]
                )
                opt.step(self.parameters(), gradients)
            record = EpochRecord(
                epoch=epoch,
                train_loss=self.loss(X, y),
                train_accuracy=self.accuracy(X, y),
            )
            if X_val is not None and y_val is not None:
                record.val_loss = self.loss(X_val, y_val)
                record.val_accuracy = self.accuracy(X_val, y_val)
            history.records.append(record)
        return history

    # ------------------------------------------------------------------ #
    # Serialisation (plain JSON, human-readable)
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, object]:
        return {
            "format": "deep-learning-fa/mlp",
            "version": 1,
            "layer_sizes": self.layer_sizes,
            "activation": self.activation_name,
            "weights": self.weights,
            "biases": self.biases,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "MLP":
        if payload.get("format") != "deep-learning-fa/mlp":
            raise ValueError("not a deep-learning-fa MLP file")
        model = cls(
            [int(s) for s in payload["layer_sizes"]],  # type: ignore[union-attr]
            activation=str(payload["activation"]),
            seed=0,
        )
        weights = payload["weights"]
        biases = payload["biases"]
        if not isinstance(weights, list) or not isinstance(biases, list):
            raise ValueError("corrupt weights/biases in model file")
        model.weights = [[[float(v) for v in row] for row in w] for w in weights]
        model.biases = [[float(v) for v in b] for b in biases]
        expected = list(zip(model.layer_sizes, model.layer_sizes[1:]))
        actual = [(len(w), len(w[0]) if w else 0) for w in model.weights]
        if actual != expected or [len(b) for b in model.biases] != model.layer_sizes[1:]:
            raise ValueError("weight shapes do not match layer_sizes")
        return model

    def save(self, path: str | Path) -> None:
        """Save weights as JSON (exact float round-trip)."""
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "MLP":
        """Load a model saved with :meth:`save`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("model file must contain a JSON object")
        return cls.from_dict(payload)

    # ------------------------------------------------------------------ #
    def _check_dataset(
        self, X: Sequence[Sequence[float]], y: Sequence[int]
    ) -> None:
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equally long")
        n_classes = self.layer_sizes[-1]
        for label in y:
            if not 0 <= label < n_classes:
                raise ValueError(f"label {label} outside [0, {n_classes})")
