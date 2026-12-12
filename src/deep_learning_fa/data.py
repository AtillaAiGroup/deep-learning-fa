"""Clearly-labelled SYNTHETIC datasets, generated programmatically.

Nothing here is real data:

- :func:`make_moons` — the classic two-moons toy problem.
- :func:`make_xor` — four Gaussian blobs in XOR arrangement.
- :func:`make_persian_digits` — 8x8 pixel patterns drawn from hand-made
  templates *inspired by* the shapes of Persian digits ۰۱۲۳۴۵۶۷۸۹, with
  pixel-flip noise.  These are **not** scans or samples of anyone's
  handwriting and must never be presented as a real digit dataset.

Every generator is seeded, so demos and tests are exactly reproducible.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

PERSIAN_DIGIT_GLYPHS = "۰۱۲۳۴۵۶۷۸۹"

# Hand-drawn 8x8 templates ('#' = ink).  Stylised shapes only — see module
# docstring.  Each template is deliberately distinct so the toy task is
# learnable, not because it models real handwriting.
_DIGIT_TEMPLATES: list[list[str]] = [
    # ۰ — small diamond
    ["........", "...##...", "..#..#..", "..#..#..",
     "..#..#..", "...##...", "........", "........"],
    # ۱ — vertical stroke
    ["...#....", "...#....", "...#....", "...#....",
     "...#....", "...#....", "...#....", "...#...."],
    # ۲ — two teeth over a bowl
    ["........", ".#.#.#..", ".#.#.#..", ".#####..",
     "..#.#...", "..###...", "........", "........"],
    # ۳ — three teeth over a bowl
    ["........", "#.#.#.#.", "#.#.#.#.", "#######.",
     ".#.#.#..", "..###...", "........", "........"],
    # ۴ — loop with a descending tail
    ["...##...", "..#..#..", "..#..#..", "...##...",
     "....#...", "....#...", "...#....", "..#....."],
    # ۵ — loop on a stem
    ["...##...", "..#..#..", "...##...", "....#...",
     "....#...", "....#...", "....#...", "....#..."],
    # ۶ — hook rising to the right
    ["......#.", ".....#..", "....#...", "...#....",
     "..##....", ".#..#...", ".#..#...", "..##...."],
    # ۷ — V shape
    ["#......#", ".#....#.", "..#..#..", "...##...",
     "...#....", "...#....", "...#....", "...#...."],
    # ۸ — inverted V (caret) over a stem
    ["...#....", "..#.#...", ".#...#..", "#.....#.",
     "...#....", "...#....", "...#....", "...#...."],
    # ۹ — loop with a tail sweeping left
    ["...##...", "..#..#..", "..#..#..", "...##...",
     "....#...", "...#....", "..#.....", ".#......"],
]


def digit_template(label: int) -> list[float]:
    """The clean 64-pixel template for a Persian digit label (0-9)."""
    if not 0 <= label <= 9:
        raise ValueError("label must be in [0, 9]")
    return [1.0 if ch == "#" else 0.0 for row in _DIGIT_TEMPLATES[label] for ch in row]


def make_moons(
    n_samples: int = 400, noise: float = 0.15, seed: int = 42
) -> tuple[list[list[float]], list[int]]:
    """Two interleaving half-moons (SYNTHETIC), shuffled, seeded."""
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[int] = []
    for i in range(n_samples):
        label = i % 2
        angle = math.pi * rng.random()
        if label == 0:
            point = [math.cos(angle), math.sin(angle)]
        else:
            point = [1.0 - math.cos(angle), 0.5 - math.sin(angle)]
        X.append([point[0] + rng.gauss(0.0, noise), point[1] + rng.gauss(0.0, noise)])
        y.append(label)
    order = list(range(n_samples))
    rng.shuffle(order)
    return [X[i] for i in order], [y[i] for i in order]


def make_xor(
    n_samples: int = 400, noise: float = 0.35, seed: int = 42
) -> tuple[list[list[float]], list[int]]:
    """Four Gaussian blobs at (±1, ±1) labelled by XOR (SYNTHETIC)."""
    if n_samples < 4:
        raise ValueError("n_samples must be at least 4")
    rng = random.Random(seed)
    centers = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
    X: list[list[float]] = []
    y: list[int] = []
    for i in range(n_samples):
        cx, cy = centers[i % 4]
        X.append([cx + rng.gauss(0.0, noise), cy + rng.gauss(0.0, noise)])
        y.append(1 if (cx > 0) != (cy > 0) else 0)
    order = list(range(n_samples))
    rng.shuffle(order)
    return [X[i] for i in order], [y[i] for i in order]


def make_persian_digits(
    n_per_class: int = 60, flip_probability: float = 0.05, seed: int = 42
) -> tuple[list[list[float]], list[int]]:
    """Noisy 8x8 Persian-digit-*like* patterns (SYNTHETIC templates).

    Each sample is a hand-drawn template (see :data:`_DIGIT_TEMPLATES`)
    with every pixel independently flipped with ``flip_probability``.
    Returns ``10 * n_per_class`` samples of 64 features in [0, 1].
    """
    if n_per_class < 1:
        raise ValueError("n_per_class must be positive")
    if not 0.0 <= flip_probability <= 1.0:
        raise ValueError("flip_probability must be in [0, 1]")
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[int] = []
    for label in range(10):
        template = digit_template(label)
        for _ in range(n_per_class):
            X.append(
                [
                    1.0 - pixel if rng.random() < flip_probability else pixel
                    for pixel in template
                ]
            )
            y.append(label)
    order = list(range(len(X)))
    rng.shuffle(order)
    return [X[i] for i in order], [y[i] for i in order]


def train_test_split(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    """Seeded shuffle split into ``(X_train, y_train, X_test, y_test)``."""
    if len(X) != len(y) or len(X) < 2:
        raise ValueError("X and y must be equally long with at least 2 samples")
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be in (0, 1)")
    rng = random.Random(seed)
    order = list(range(len(X)))
    rng.shuffle(order)
    n_test = max(1, round(len(X) * test_ratio))
    test_idx, train_idx = order[:n_test], order[n_test:]
    return (
        [list(X[i]) for i in train_idx],
        [y[i] for i in train_idx],
        [list(X[i]) for i in test_idx],
        [y[i] for i in test_idx],
    )


DATASETS = ("moons", "xor", "digits")


def load_dataset(
    name: str, seed: int = 42
) -> tuple[list[list[float]], list[int], int, int]:
    """Load a named synthetic dataset: ``(X, y, n_features, n_classes)``."""
    if name == "moons":
        X, y = make_moons(seed=seed)
        return X, y, 2, 2
    if name == "xor":
        X, y = make_xor(seed=seed)
        return X, y, 2, 2
    if name == "digits":
        X, y = make_persian_digits(seed=seed)
        return X, y, 64, 10
    raise ValueError(f"unknown dataset {name!r}; choose one of: {', '.join(DATASETS)}")
