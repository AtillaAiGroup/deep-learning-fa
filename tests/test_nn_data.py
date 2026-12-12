"""MLP, backprop (gradient check), training, persistence, synthetic data."""

import json
import math

import pytest

from deep_learning_fa import MLP, gradient_check, softmax
from deep_learning_fa.data import (
    digit_template,
    load_dataset,
    make_moons,
    make_persian_digits,
    make_xor,
    train_test_split,
)
from deep_learning_fa.train import train_dataset


def test_softmax_sums_to_one_and_is_stable():
    probs = softmax([1000.0, 1001.0, 999.0])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[1] > probs[0] > probs[2]


def test_mlp_rejects_bad_architecture_and_input():
    with pytest.raises(ValueError):
        MLP([2])
    with pytest.raises(ValueError):
        MLP([2, 0, 2])
    model = MLP([2, 4, 2], seed=0)
    with pytest.raises(ValueError):
        model.predict_one([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        model.loss([[0.0, 0.0]], [5])


def test_predict_proba_rows_sum_to_one():
    model = MLP([2, 6, 3], activation="tanh", seed=1)
    for row in model.predict_proba([[0.0, 0.0], [1.0, -1.0]]):
        assert len(row) == 3
        assert sum(row) == pytest.approx(1.0)
        assert all(0.0 <= p <= 1.0 for p in row)


def test_parameter_count():
    # 2x16 + 16 + 16x2 + 2 = 82
    assert MLP([2, 16, 2], seed=0).parameter_count() == 82


@pytest.mark.parametrize("activation", ["tanh", "sigmoid", "relu"])
def test_gradient_check_matches_numerical(activation):
    X, y = make_moons(n_samples=40, seed=3)
    model = MLP([2, 5, 2], activation=activation, seed=3)
    result = gradient_check(model, X[:8], y[:8])
    assert result.parameters_checked == model.parameter_count()
    assert result.max_relative_error < 1e-5
    assert result.passed


def test_gradient_check_deeper_network():
    X, y = make_xor(n_samples=40, seed=5)
    model = MLP([2, 6, 4, 2], activation="tanh", seed=5)
    result = gradient_check(model, X[:6], y[:6])
    assert result.max_relative_error < 1e-5


def test_gradient_check_restores_parameters():
    X, y = make_moons(n_samples=20, seed=0)
    model = MLP([2, 4, 2], activation="tanh", seed=0)
    before = json.dumps(model.to_dict())
    gradient_check(model, X[:4], y[:4])
    assert json.dumps(model.to_dict()) == before


def test_loss_decreases_on_moons():
    result = train_dataset("moons", hidden=16, epochs=40, seed=42)
    assert result.final_train_loss < result.initial_train_loss
    assert result.history.train_losses[-1] < result.history.train_losses[0]
    assert result.final_val_accuracy >= 0.9


def test_training_is_reproducible_with_seed():
    first = train_dataset("moons", hidden=8, epochs=15, seed=7)
    second = train_dataset("moons", hidden=8, epochs=15, seed=7)
    assert first.history.train_losses == second.history.train_losses
    assert first.model.to_dict() == second.model.to_dict()
    other = train_dataset("moons", hidden=8, epochs=15, seed=8)
    assert other.history.train_losses != first.history.train_losses


def test_sgd_optimizer_also_learns_xor():
    result = train_dataset(
        "xor", hidden=16, epochs=60, lr=0.1, optimizer="sgd",
        activation="tanh", seed=42,
    )
    assert result.final_train_loss < result.initial_train_loss
    assert result.final_val_accuracy >= 0.9


def test_history_records_validation_each_epoch():
    result = train_dataset("moons", hidden=8, epochs=5, seed=1)
    assert len(result.history.records) == 5
    assert all(r.val_loss is not None for r in result.history.records)
    payload = json.loads(result.history.to_json())
    assert payload["epochs"][0]["epoch"] == 1
    assert set(payload["epochs"][0]) == {
        "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
    }


def test_save_load_weights_json_round_trip(tmp_path):
    result = train_dataset("moons", hidden=8, epochs=10, seed=2)
    path = tmp_path / "weights.json"
    result.model.save(path)
    loaded = MLP.load(path)
    assert loaded.layer_sizes == result.model.layer_sizes
    assert loaded.activation_name == result.model.activation_name
    X, _ = make_moons(n_samples=10, seed=9)
    assert loaded.predict(X) == result.model.predict(X)
    assert loaded.predict_proba(X) == result.model.predict_proba(X)


def test_load_rejects_foreign_or_corrupt_files(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format": "something-else"}), encoding="utf-8")
    with pytest.raises(ValueError):
        MLP.load(path)
    payload = MLP([2, 3, 2], seed=0).to_dict()
    payload["weights"] = [[[0.0]]]  # shape mismatch
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        MLP.load(path)


def test_moons_shape_balance_and_seed():
    X, y = make_moons(n_samples=200, seed=42)
    assert len(X) == len(y) == 200
    assert all(len(row) == 2 for row in X)
    assert y.count(0) == y.count(1) == 100
    assert make_moons(n_samples=200, seed=42) == (X, y)


def test_xor_labels_follow_quadrants_without_noise():
    X, y = make_xor(n_samples=40, noise=0.0, seed=0)
    for (a, b), label in zip(X, y):
        assert label == (1 if (a > 0) != (b > 0) else 0)


def test_persian_digit_templates_are_distinct():
    templates = [digit_template(label) for label in range(10)]
    assert all(len(t) == 64 for t in templates)
    assert all(set(t) <= {0.0, 1.0} for t in templates)
    assert len({tuple(t) for t in templates}) == 10
    with pytest.raises(ValueError):
        digit_template(10)


def test_persian_digits_dataset_shape_and_noise():
    X, y = make_persian_digits(n_per_class=5, flip_probability=0.0, seed=0)
    assert len(X) == 50 and all(len(row) == 64 for row in X)
    assert sorted(set(y)) == list(range(10))
    for row, label in zip(X, y):  # zero noise -> exact templates
        assert row == digit_template(label)


def test_train_test_split_sizes_and_disjointness():
    X, y = make_moons(n_samples=100, seed=0)
    X_train, y_train, X_test, y_test = train_test_split(X, y, test_ratio=0.25, seed=0)
    assert len(X_train) == len(y_train) == 75
    assert len(X_test) == len(y_test) == 25
    assert sorted(map(tuple, X_train + X_test)) == sorted(map(tuple, X))


def test_load_dataset_metadata_and_unknown():
    assert load_dataset("moons")[2:] == (2, 2)
    assert load_dataset("digits")[2:] == (64, 10)
    with pytest.raises(ValueError):
        load_dataset("mnist")  # deliberately not a real dataset


def test_digits_model_learns_templates():
    # Small/fast configuration; templates are synthetic and separable.
    result = train_dataset("digits", hidden=16, epochs=8, seed=42)
    assert result.final_train_loss < result.initial_train_loss
    assert result.final_val_accuracy >= 0.8
    assert math.isfinite(result.final_val_loss)
