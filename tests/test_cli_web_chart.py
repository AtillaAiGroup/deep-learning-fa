"""CLI smoke tests, web UI/API, and curve rendering."""

import json
import threading
import urllib.request

import pytest

from deep_learning_fa.chart import loss_curve_svg, loss_curve_text
from deep_learning_fa.cli import main
from deep_learning_fa.nn import EpochRecord, History
from deep_learning_fa.web import make_server, render_page


def _history() -> History:
    return History(records=[
        EpochRecord(epoch=1, train_loss=0.69, train_accuracy=0.5,
                    val_loss=0.70, val_accuracy=0.5),
        EpochRecord(epoch=2, train_loss=0.40, train_accuracy=0.8,
                    val_loss=0.45, val_accuracy=0.75),
        EpochRecord(epoch=3, train_loss=0.20, train_accuracy=0.95,
                    val_loss=0.30, val_accuracy=0.9),
    ])


def test_loss_curve_svg_contains_both_series():
    svg = loss_curve_svg(_history())
    assert svg.startswith("<svg")
    assert svg.count("<polyline") == 2
    assert "train loss" in svg and "validation loss" in svg


def test_loss_curve_text_and_empty_history():
    text = loss_curve_text(_history())
    assert "0.6900 -> 0.2000" in text
    with pytest.raises(ValueError):
        loss_curve_svg(History())
    with pytest.raises(ValueError):
        loss_curve_text(History())


def test_cli_demo_text(capsys):
    assert main(["demo", "--epochs", "10"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out
    assert "Gradient check" in out and "PASS" in out
    assert "validation accuracy" in out


def test_cli_demo_json(capsys):
    assert main(["demo", "--epochs", "5", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic"] is True
    assert payload["gradient_check"]["passed"] is True
    assert len(payload["history"]) == 5


def test_cli_train_save_curve_history_and_evaluate(tmp_path, capsys):
    weights = tmp_path / "w.json"
    curve = tmp_path / "curve.svg"
    history = tmp_path / "history.json"
    assert main([
        "train", "--dataset", "xor", "--epochs", "15",
        "--save", str(weights), "--curve", str(curve),
        "--history-json", str(history),
    ]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out
    assert json.loads(weights.read_text(encoding="utf-8"))["format"] == \
        "deep-learning-fa/mlp"
    assert "<svg" in curve.read_text(encoding="utf-8")
    assert len(json.loads(history.read_text(encoding="utf-8"))["epochs"]) == 15

    assert main(["evaluate", str(weights), "--dataset", "xor",
                 "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic"] is True
    assert 0.0 <= payload["accuracy"] <= 1.0


def test_cli_gradcheck(capsys):
    assert main(["gradcheck", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["max_relative_error"] < 1e-5


def test_cli_evaluate_rejects_feature_mismatch(tmp_path, capsys):
    weights = tmp_path / "w.json"
    assert main(["train", "--dataset", "moons", "--epochs", "2",
                 "--save", str(weights)]) == 0
    capsys.readouterr()
    assert main(["evaluate", str(weights), "--dataset", "digits"]) == 1
    assert "error:" in capsys.readouterr().err


def test_web_page_is_persian_rtl_without_training():
    page = render_page()
    assert 'lang="fa" dir="rtl"' in page
    assert "شبکهٔ عصبی از صفر" in page
    assert "atillai.ir" in page
    assert "مصنوعی" in page  # synthetic-data honesty note


def test_web_page_trains_and_shows_curve():
    page = render_page({
        "dataset": "xor", "activation": "relu", "hidden": 8,
        "epochs": 10, "seed": 42, "lr": 0.01, "_train": True,
    })
    assert "نتیجهٔ آموزش" in page
    assert "<svg" in page
    assert "دقت اعتبارسنجی" in page


def test_web_server_endpoints():
    server = make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert json.loads(resp.read()) == {"status": "ok"}
        url = f"http://127.0.0.1:{port}/api/train?dataset=xor&epochs=5&hidden=8"
        with urllib.request.urlopen(url) as resp:
            payload = json.loads(resp.read())
        assert payload["synthetic"] is True
        assert len(payload["history"]) == 5
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert 'dir="rtl"' in resp.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()
