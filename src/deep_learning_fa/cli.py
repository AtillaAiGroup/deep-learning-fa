"""Command-line interface: ``atillai-dl``.

Subcommands: ``demo`` (seeded two-moons run + gradient check), ``train``
(any synthetic dataset, optional weights/curve/history files),
``gradcheck`` (backprop vs numerical derivatives), ``evaluate`` (score a
saved model on a synthetic dataset) and ``serve`` (Persian RTL web UI).

All datasets are SYNTHETIC and every printed number is measured from the
run itself; the same seed reproduces a run exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chart import loss_curve_svg, loss_curve_text
from .data import DATASETS, load_dataset, train_test_split
from .gradcheck import gradient_check
from .nn import MLP
from .train import TrainResult, train_dataset
from .web import serve


def _print_result(result: TrainResult, *, show_curve: bool = True) -> None:
    print(f"Dataset: {result.dataset} (SYNTHETIC, seed={result.seed})")
    print(
        f"Architecture: {'x'.join(str(s) for s in result.layer_sizes)} "
        f"activation={result.activation} optimizer={result.optimizer} "
        f"parameters={result.model.parameter_count()}"
    )
    print(f"Samples: train={result.n_train} validation={result.n_val}")
    print(f"Initial train loss: {result.initial_train_loss:.4f}")
    print(
        f"After {result.epochs} epochs: "
        f"train loss={result.final_train_loss:.4f} "
        f"train accuracy={result.final_train_accuracy:.3f} | "
        f"validation loss={result.final_val_loss:.4f} "
        f"validation accuracy={result.final_val_accuracy:.3f}"
    )
    if show_curve:
        print(loss_curve_text(result.history))


def _cmd_demo(args: argparse.Namespace) -> int:
    result = train_dataset("moons", hidden=16, epochs=args.epochs, seed=args.seed)
    # A small tanh network for the gradient check (smooth everywhere).
    X, y, _, _ = load_dataset("moons", seed=args.seed)
    check_model = MLP([2, 5, 2], activation="tanh", seed=args.seed)
    check = gradient_check(check_model, X[:8], y[:8])
    if args.format == "json":
        payload = result.summary_dict()
        payload["gradient_check"] = check.to_dict()
        payload["history"] = result.history.to_dict()["epochs"]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    _print_result(result)
    print(
        f"\nGradient check (tanh 2x5x2, {check.parameters_checked} parameters): "
        f"max relative error={check.max_relative_error:.3e} "
        f"({'PASS' if check.passed else 'FAIL'})"
    )
    print("\n(Educational from-scratch demo on synthetic data; "
          "production AtillAI systems use PyTorch — https://atillai.ir)")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    result = train_dataset(
        args.dataset,
        hidden=args.hidden,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        activation=args.activation,
        optimizer=args.optimizer,
        seed=args.seed,
    )
    if args.save:
        result.model.save(args.save)
    if args.curve:
        Path(args.curve).write_text(loss_curve_svg(result.history), encoding="utf-8")
    if args.history_json:
        Path(args.history_json).write_text(
            result.history.to_json(indent=2), encoding="utf-8"
        )
    if args.format == "json":
        payload = result.summary_dict()
        payload["history"] = result.history.to_dict()["epochs"]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    _print_result(result)
    for label, path in (("Weights", args.save), ("Loss curve (SVG)", args.curve),
                        ("History (JSON)", args.history_json)):
        if path:
            print(f"{label} -> {path}")
    return 0


def _cmd_gradcheck(args: argparse.Namespace) -> int:
    X, y, n_features, n_classes = load_dataset(args.dataset, seed=args.seed)
    model = MLP(
        [n_features, args.hidden, n_classes],
        activation=args.activation,
        seed=args.seed,
    )
    result = gradient_check(model, X[: args.samples], y[: args.samples], eps=args.eps)
    if args.format == "json":
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(
            f"Gradient check: {args.activation} "
            f"{'x'.join(str(s) for s in model.layer_sizes)}, "
            f"{result.parameters_checked} parameters, eps={result.eps:g}"
        )
        print(f"max relative error:  {result.max_relative_error:.3e}")
        print(f"mean relative error: {result.mean_relative_error:.3e}")
        print("PASS" if result.passed else "FAIL")
    return 0 if result.passed else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    model = MLP.load(args.weights)
    X, y, n_features, _ = load_dataset(args.dataset, seed=args.seed)
    if model.layer_sizes[0] != n_features:
        raise ValueError(
            f"model expects {model.layer_sizes[0]} features, "
            f"dataset {args.dataset!r} has {n_features}"
        )
    _, _, X_val, y_val = train_test_split(X, y, seed=args.seed)
    payload = {
        "dataset": args.dataset,
        "synthetic": True,
        "split": "validation",
        "samples": len(X_val),
        "loss": model.loss(X_val, y_val),
        "accuracy": model.accuracy(X_val, y_val),
    }
    if args.format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"{args.dataset} validation split (SYNTHETIC, n={payload['samples']}): "
            f"loss={payload['loss']:.4f} accuracy={payload['accuracy']:.3f}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    serve(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atillai-dl",
        description="Neural network from scratch (MLP + backprop + Adam) on "
                    "synthetic data. Production systems: https://atillai.ir",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="seeded two-moons demo + gradient check")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--format", choices=("text", "json"), default="text")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("train", help="train on a synthetic dataset")
    p.add_argument("--dataset", choices=DATASETS, default="moons")
    p.add_argument("--hidden", type=int, default=16, help="hidden units")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--activation", choices=("relu", "tanh", "sigmoid"), default="relu")
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save", metavar="PATH", help="save weights as JSON")
    p.add_argument("--curve", metavar="PATH", help="write loss-curve SVG")
    p.add_argument("--history-json", metavar="PATH", help="write per-epoch history JSON")
    p.add_argument("--format", choices=("text", "json"), default="text")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("gradcheck", help="verify backprop vs numerical gradients")
    p.add_argument("--dataset", choices=DATASETS, default="moons")
    p.add_argument("--hidden", type=int, default=5)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--activation", choices=("relu", "tanh", "sigmoid"), default="tanh")
    p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--format", choices=("text", "json"), default="text")
    p.set_defaults(func=_cmd_gradcheck)

    p = sub.add_parser("evaluate", help="evaluate saved weights on a synthetic dataset")
    p.add_argument("weights", help="weights JSON saved by `train --save`")
    p.add_argument("--dataset", choices=DATASETS, default="moons")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--format", choices=("text", "json"), default="text")
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("serve", help="start the Persian RTL web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
