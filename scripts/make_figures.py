#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from a real training run.

Style: dark "lab console" — deep navy, neon orange/cyan, monospace accents.
The figures train the bundled MLP on the synthetic two-moons demo
(seed 42, the README configuration) in this process and plot its actual
decision surface, history and gradient-check error.  Nothing is hard-coded.

Usage (matplotlib is a figures-only dependency, not a runtime one):
    pip install -e ".[figures]"
    python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch

from deep_learning_fa import MLP, gradient_check, load_dataset, train_dataset
from deep_learning_fa.data import train_test_split

OUT = ROOT / "docs" / "assets"
BG, PANEL, ORANGE, CYAN, TEXT, MUTED, GRID = (
    "#0b1026", "#141b3d", "#ff8c42", "#38e1ff", "#eef1ff", "#93a0c9", "#26305e")


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "text.color": TEXT, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none",
        "figure.facecolor": BG, "axes.facecolor": PANEL,
        "savefig.facecolor": BG,
    })


def results(run, grad) -> None:
    X, y, _, _ = load_dataset("moons", seed=42)
    _, _, X_val, y_val = train_test_split(X, y, seed=42)
    hist = run.history.records

    fig = plt.figure(figsize=(12, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.85],
                          left=0.05, right=0.98, top=0.79, bottom=0.15,
                          wspace=0.28)
    fig.text(0.045, 0.93, "Two moons, learned from scratch — measured run",
             fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.045, 0.875,
             f"MLP {'×'.join(map(str, run.layer_sizes))} · ReLU · Adam · "
             f"{run.epochs} epochs · seed 42 · SYNTHETIC data · "
             f"val accuracy {run.final_val_accuracy:.3f}",
             fontsize=9.5, color=MUTED, family="monospace")

    # --- decision surface of the trained model + held-out points ---
    ax = fig.add_subplot(gs[0])
    xs = np.linspace(-1.45, 2.45, 88)
    ys = np.linspace(-1.15, 1.65, 74)
    prob = np.array([[run.model.predict_proba_one([float(a), float(b)])[1]
                      for a in xs] for b in ys])
    cmap = LinearSegmentedColormap.from_list("neon", [CYAN, BG, ORANGE])
    ax.imshow(prob, extent=[xs[0], xs[-1], ys[0], ys[-1]], origin="lower",
              cmap=cmap, vmin=0, vmax=1, aspect="auto",
              interpolation="bilinear", alpha=0.9)
    ax.contour(xs, ys, prob, levels=[0.5], colors="white", linewidths=1.4)
    for cls, colour in ((0, CYAN), (1, ORANGE)):
        pts = [(a, b) for (a, b), t in zip(X_val, y_val) if t == cls]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22,
                   c=colour, edgecolors="white", linewidths=0.5, zorder=5)
    ax.set_title("Decision surface + validation points", fontsize=11,
                 loc="left", fontweight="bold")
    ax.set_xlabel("x₁", fontsize=10); ax.set_ylabel("x₂", fontsize=10)
    ax.tick_params(labelsize=8.5)

    # --- loss / accuracy history ---
    ax = fig.add_subplot(gs[1])
    ep = [r.epoch for r in hist]
    ax.plot(ep, [r.train_loss for r in hist], color=ORANGE, lw=2.2,
            label="train loss")
    ax.plot(ep, [r.val_loss for r in hist], color=CYAN, lw=2.2,
            label="validation loss")
    ax.set_xlabel("epoch", fontsize=9.5); ax.set_ylabel("cross-entropy")
    ax.set_title(f"Loss {run.initial_train_loss:.3f} → "
                 f"{run.final_train_loss:.3f} (train)", fontsize=11,
                 loc="left", fontweight="bold")
    ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5)
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for t in leg.get_texts():
        t.set_color(TEXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # --- accuracy + gradient check, as console readouts ---
    ax = fig.add_subplot(gs[2]); ax.set_axis_off()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    readouts = [
        ("train accuracy", f"{run.final_train_accuracy:.3f}", ORANGE),
        ("validation accuracy", f"{run.final_val_accuracy:.3f}", CYAN),
        ("parameters", str(run.model.parameter_count()), TEXT),
        ("gradient check", f"{grad.max_relative_error:.2e}", "#7dff9a"),
        ("gradcheck verdict",
         "PASS" if grad.passed else "FAIL", "#7dff9a" if grad.passed else "#ff6b6b"),
    ]
    ax.text(0.02, 0.99, "Run readouts", fontsize=11, fontweight="bold",
            va="top")
    for i, (label, value, colour) in enumerate(readouts):
        y0 = 0.86 - i * 0.185
        ax.add_patch(FancyBboxPatch(
            (0.02, y0 - 0.075), 0.96, 0.15,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            fc=PANEL, ec=GRID, lw=1.2))
        ax.text(0.07, y0, label, va="center", fontsize=9.5, color=MUTED,
                family="monospace")
        ax.text(0.93, y0, value, va="center", ha="right", fontsize=13,
                fontweight="bold", color=colour, family="monospace")

    fig.savefig(OUT / "results.svg")
    plt.close(fig)


def architecture(run) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.9))
    ax.set_axis_off(); ax.set_xlim(0, 12); ax.set_ylim(0, 3.9)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    ax.text(0.15, 3.62, "The network that produced the figure above",
            fontsize=15, fontweight="bold")
    ax.text(0.15, 3.28, "Hand-written backpropagation in pure Python — "
            "no NumPy, no PyTorch. Hidden layer drawn in full (16 units).",
            fontsize=9.5, color=MUTED)

    layers = [(2, 2.2, CYAN, "input\nx₁, x₂"),
              (16, 6.0, ORANGE, "hidden · ReLU\n16 units"),
              (2, 9.8, "#7dff9a", "softmax\nclass 0 / 1")]
    positions = []
    for n, x, colour, _ in layers:
        ys = np.linspace(0.75, 2.75, n) if n > 2 else [1.35, 2.15]
        positions.append([(x, float(y)) for y in ys])
    for left, right in zip(positions, positions[1:]):
        for a in left:
            for b in right:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=GRID, lw=0.45,
                        alpha=0.55, zorder=1)
    for (n, x, colour, label), pts in zip(layers, positions):
        for px, py in pts:
            ax.add_patch(Circle((px, py), 0.055 if n > 2 else 0.115,
                                fc=BG, ec=colour, lw=1.8, zorder=3))
        ax.text(x, 0.42, label, ha="center", va="center", fontsize=9.5,
                color=colour, family="monospace")
    ax.text(4.1, 2.95, "He init", ha="center", fontsize=9, color=MUTED,
            family="monospace")
    ax.text(7.9, 2.95, "cross-entropy → Adam (mini-batch 32)", ha="center",
            fontsize=9, color=MUTED, family="monospace")
    ax.text(11.85, 3.62, f"{run.model.parameter_count()} parameters",
            ha="right", fontsize=11, fontweight="bold", color=ORANGE,
            family="monospace")
    fig.savefig(OUT / "architecture.svg")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    run = train_dataset("moons", hidden=16, epochs=60, seed=42)
    X, y, _, _ = load_dataset('moons', seed=42)  # same check as the CLI demo
    grad = gradient_check(MLP([2, 5, 2], activation='tanh', seed=42), X[:8], y[:8])
    results(run, grad)
    architecture(run)
    print(f"train_loss={run.final_train_loss:.4f} val_acc="
          f"{run.final_val_accuracy:.3f} gradcheck={grad.max_relative_error:.2e} "
          f"passed={grad.passed}")
    print(f"wrote {OUT}/results.svg and {OUT}/architecture.svg")


if __name__ == "__main__":
    main()
