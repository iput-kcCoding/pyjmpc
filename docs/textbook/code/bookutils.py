"""Shared helpers of the scripts of the book: figure style and stored results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parents[1]
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTE = "#22303c", "#6b7780"
WIDTH = 6.3  # text width [inch]

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "font.size": 8,
        "font.family": "sans-serif",
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, YELLOW]),
        "axes.edgecolor": "#b4bbc0",
        "axes.labelcolor": INK,
        "axes.titlesize": 8,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e9eb",
        "grid.linewidth": 0.6,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "lines.linewidth": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
    }
)


def save(figure, name: str) -> None:
    """Write a figure as PDF into the folder of the book."""
    figure.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def record(name: str, **values) -> None:
    """Store and print the numbers that the text quotes."""

    def plain(value):
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [plain(v) for v in value]
        return value.item() if isinstance(value, np.generic) else value

    text = json.dumps(plain(values), indent=1)
    (ROOT / "results" / f"{name}.json").write_text(text + "\n")
    print(name, text)


def table(name: str, rows: list[list[str]]) -> None:
    """Write the body of a LaTeX table."""
    lines = [" & ".join(row) + r" \\" for row in rows]
    (ROOT / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n")


def overview(controller, result, columns: int = 3, height: float = 1.35):
    """
    Draw every output and every input in its own panel.

    Setpoints are dashed grey and limits are dotted orange.
    """
    model = controller.model
    controlled = list(controller.controlled_outputs)
    panels = [("y", i) for i in range(model.n_outputs)]
    panels += [("u", i) for i in range(model.n_inputs)]
    rows = -(-len(panels) // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(WIDTH, height * rows + 0.3), sharex=True, squeeze=False
    )
    measured = list(model.measured_outputs)
    manipulated = list(model.manipulated_inputs)
    for axis, (kind, i) in zip(axes.flat, panels, strict=False):
        if kind == "y":
            is_measured = i in measured
            series = (
                result.plant_output[:, measured.index(i)]
                if is_measured
                else result.model_output[:, i]
            )
            label = result.output_labels[i] + ("" if is_measured else ", predicted")
            axis.plot(result.time, series, color=BLUE)
            if i in controlled:
                r = result.setpoint[:, controlled.index(i)]
                axis.step(result.time, r, where="post", color=MUTE, ls="--", lw=0.9)
            limits = np.asarray(controller.y_limits)[i] + model.y_op[i]
        else:
            axis.step(result.time[1:], result.u[1:, i], where="pre", color=GREEN)
            label = result.input_labels[i]
            limits = np.array([-np.inf, np.inf])
            if i in manipulated:
                limits = controller.u_limits[manipulated.index(i), :2] + model.u_op[i]
        low, high = axis.get_ylim()
        span = high - low
        for limit in limits:
            if low - 0.6 * span < limit < high + 0.6 * span:
                axis.axhline(limit, color=ORANGE, ls=":", lw=1.1)
        axis.set_title(label)
    for axis in list(axes.flat)[len(panels) :]:
        axis.set_visible(False)
    for column in range(columns):
        visible = [a for a in axes[:, column] if a.get_visible()]
        if visible:
            visible[-1].set_xlabel(f"Time [{result.time_unit}]")
            visible[-1].tick_params(labelbottom=True)
    figure.align_ylabels()
    figure.tight_layout(pad=0.5)
    return figure
