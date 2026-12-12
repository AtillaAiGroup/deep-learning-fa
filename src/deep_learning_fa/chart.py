"""Training-curve rendering as a dependency-free SVG string.

Used by the CLI (``--curve curve.svg``) and inlined into the web UI.
"""

from __future__ import annotations

import html

from .nn import History

_TRAIN_COLOUR = "#f97316"  # AtillAI orange
_VAL_COLOUR = "#2563eb"


def _polyline(values: list[float], x0: float, y0: float, width: float, height: float,
              y_max: float) -> str:
    if len(values) == 1:
        values = values * 2
    points = []
    for i, value in enumerate(values):
        x = x0 + width * i / (len(values) - 1)
        y = y0 + height * (1.0 - min(value, y_max) / y_max)
        points.append(f"{x:.1f},{y:.1f}")
    return " ".join(points)


def loss_curve_svg(
    history: History,
    *,
    width: int = 640,
    height: int = 360,
    title: str = "Training / validation loss",
) -> str:
    """Render train (orange) and validation (blue) loss curves as SVG."""
    records = history.records
    if not records:
        raise ValueError("history is empty; train the model first")
    train = history.train_losses
    val = history.val_losses
    y_max = max(train + val) * 1.05 or 1.0

    left, right, top, bottom = 56.0, 16.0, 36.0, 40.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.0f}" y="22" text-anchor="middle" '
        f'font-family="sans-serif" font-size="15" fill="#1f2937">'
        f"{html.escape(title)}</text>",
        # axes
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#d1d5db"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" '
        f'y2="{top + plot_h}" stroke="#d1d5db"/>',
        # y-axis labels: 0 and max
        f'<text x="{left - 6}" y="{top + plot_h + 4:.0f}" text-anchor="end" '
        f'font-family="sans-serif" font-size="11" fill="#6b7280">0</text>',
        f'<text x="{left - 6}" y="{top + 4:.0f}" text-anchor="end" '
        f'font-family="sans-serif" font-size="11" fill="#6b7280">{y_max:.2f}</text>',
        f'<text x="{left + plot_w / 2:.0f}" y="{height - 8}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="11" fill="#6b7280">'
        f"epoch (1..{len(records)})</text>",
        f'<polyline fill="none" stroke="{_TRAIN_COLOUR}" stroke-width="2" '
        f'points="{_polyline(train, left, top, plot_w, plot_h, y_max)}"/>',
    ]
    if val:
        parts.append(
            f'<polyline fill="none" stroke="{_VAL_COLOUR}" stroke-width="2" '
            f'points="{_polyline(val, left, top, plot_w, plot_h, y_max)}"/>'
        )
    legend_x = left + 10
    parts.append(
        f'<line x1="{legend_x}" y1="{top + 10}" x2="{legend_x + 22}" y2="{top + 10}" '
        f'stroke="{_TRAIN_COLOUR}" stroke-width="2"/>'
        f'<text x="{legend_x + 28}" y="{top + 14}" font-family="sans-serif" '
        f'font-size="12" fill="#1f2937">train loss</text>'
    )
    if val:
        parts.append(
            f'<line x1="{legend_x}" y1="{top + 30}" x2="{legend_x + 22}" y2="{top + 30}" '
            f'stroke="{_VAL_COLOUR}" stroke-width="2"/>'
            f'<text x="{legend_x + 28}" y="{top + 34}" font-family="sans-serif" '
            f'font-size="12" fill="#1f2937">validation loss</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def loss_curve_text(history: History, *, rows: int = 10, cols: int = 60) -> str:
    """A tiny ASCII plot of the train loss, for terminal output."""
    values = history.train_losses
    if not values:
        raise ValueError("history is empty; train the model first")
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    grid = [[" "] * cols for _ in range(rows)]
    for col in range(cols):
        index = round(col * (len(values) - 1) / max(cols - 1, 1))
        level = (values[index] - low) / span
        row = rows - 1 - round(level * (rows - 1))
        grid[row][col] = "*"
    lines = [f"train loss {high:.4f} -> {values[-1]:.4f} (min {low:.4f})"]
    lines += ["|" + "".join(row) for row in grid]
    lines.append("+" + "-" * cols + f"  epochs 1..{len(values)}")
    return "\n".join(lines)
