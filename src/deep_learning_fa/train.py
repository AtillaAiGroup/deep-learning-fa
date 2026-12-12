"""Shared training pipeline used by the CLI and the web UI."""

from __future__ import annotations

from dataclasses import dataclass

from .data import load_dataset, train_test_split
from .nn import History, MLP


@dataclass
class TrainResult:
    """Everything one training run produced (all numbers measured, seeded)."""

    dataset: str
    seed: int
    layer_sizes: list[int]
    activation: str
    optimizer: str
    epochs: int
    initial_train_loss: float
    final_train_loss: float
    final_train_accuracy: float
    final_val_loss: float
    final_val_accuracy: float
    n_train: int
    n_val: int
    history: History
    model: MLP

    def summary_dict(self) -> dict[str, object]:
        """JSON-serialisable summary (without the model/history objects)."""
        return {
            "dataset": self.dataset,
            "synthetic": True,
            "seed": self.seed,
            "layer_sizes": self.layer_sizes,
            "activation": self.activation,
            "optimizer": self.optimizer,
            "epochs": self.epochs,
            "parameters": self.model.parameter_count(),
            "n_train": self.n_train,
            "n_val": self.n_val,
            "initial_train_loss": self.initial_train_loss,
            "final_train_loss": self.final_train_loss,
            "final_train_accuracy": self.final_train_accuracy,
            "final_val_loss": self.final_val_loss,
            "final_val_accuracy": self.final_val_accuracy,
        }


def train_dataset(
    dataset: str = "moons",
    *,
    hidden: int = 16,
    epochs: int = 60,
    lr: float = 0.01,
    batch_size: int = 32,
    activation: str = "relu",
    optimizer: str = "adam",
    seed: int = 42,
) -> TrainResult:
    """Train an MLP on a named SYNTHETIC dataset with a held-out split.

    The same ``seed`` drives data generation, the split, weight
    initialisation and batch shuffling, so a run is exactly reproducible.
    """
    if hidden <= 0:
        raise ValueError("hidden must be positive")
    X, y, n_features, n_classes = load_dataset(dataset, seed=seed)
    X_train, y_train, X_val, y_val = train_test_split(X, y, seed=seed)
    model = MLP([n_features, hidden, n_classes], activation=activation, seed=seed)
    initial_loss = model.loss(X_train, y_train)
    history = model.fit(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        optimizer=optimizer,
        seed=seed,
    )
    last = history.records[-1]
    return TrainResult(
        dataset=dataset,
        seed=seed,
        layer_sizes=model.layer_sizes,
        activation=activation,
        optimizer=optimizer,
        epochs=epochs,
        initial_train_loss=initial_loss,
        final_train_loss=last.train_loss,
        final_train_accuracy=last.train_accuracy,
        final_val_loss=last.val_loss if last.val_loss is not None else float("nan"),
        final_val_accuracy=(
            last.val_accuracy if last.val_accuracy is not None else float("nan")
        ),
        n_train=len(X_train),
        n_val=len(X_val),
        history=history,
        model=model,
    )
