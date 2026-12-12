"""Library-usage example: train on synthetic two-moons and check gradients.

Run from the repo root after ``pip install -e .`` (or with
``PYTHONPATH=src``):  ``python examples/train_moons.py``
"""

from deep_learning_fa import MLP, gradient_check, make_moons, train_test_split

X, y = make_moons(n_samples=400, noise=0.15, seed=42)  # SYNTHETIC
X_train, y_train, X_val, y_val = train_test_split(X, y, seed=42)

model = MLP([2, 16, 2], activation="relu", seed=42)
print(f"initial train loss: {model.loss(X_train, y_train):.4f}")

history = model.fit(
    X_train, y_train, X_val=X_val, y_val=y_val,
    epochs=60, batch_size=32, lr=0.01, optimizer="adam", seed=42,
)
last = history.records[-1]
print(f"final train loss:   {last.train_loss:.4f}  accuracy: {last.train_accuracy:.3f}")
print(f"validation loss:    {last.val_loss:.4f}  accuracy: {last.val_accuracy:.3f}")

check = gradient_check(MLP([2, 5, 2], activation="tanh", seed=42), X[:8], y[:8])
print(f"gradient check max relative error: {check.max_relative_error:.3e} "
      f"({'PASS' if check.passed else 'FAIL'})")
