from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from pyjmpc.plotting.style import COLOURS, INK, LIMIT, STYLE
from pyjmpc.simulation import SimulationResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from pyjmpc.controller import ModelPredictiveController


def _limits(axes: Axes, values, time: np.ndarray) -> None:
    """Draw finite limits as thin lines, but only those near the data."""
    low, high = axes.get_ylim()
    margin = 0.35 * (high - low)
    for value in values:
        if np.isfinite(value) and low - margin <= value <= high + margin:
            axes.plot(time[[0, -1]], [value] * 2, color=LIMIT, ls=":", lw=1.2)


def plot_result(
    controller: ModelPredictiveController,
    result: SimulationResult,
    detail: bool = False,
    show_model: bool = False,
) -> Figure:
    """
    Plot outputs and inputs, one panel for each signal.

    Parameters
    ----------
    controller : :class:`ModelPredictiveController`
        Supplies the limits.
    result : :class:`SimulationResult`
        The simulation to show.
    detail : bool, optional
        Add the input changes and the solver iterations.
    show_model : bool, optional
        Add the outputs of the internal model. Unmeasured outputs always show it.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    model = controller.model
    time = result.time
    n_out, manipulated = model.n_outputs, model.manipulated_inputs
    input_panels = model.n_inputs + (manipulated.size + 1 if detail else 0)
    rows = max(n_out, input_panels)
    with plt.rc_context(STYLE):
        figure, grid = plt.subplots(
            rows, 2, figsize=(8.4, 1.0 + 1.35 * rows), sharex=True, squeeze=False
        )
        for i in range(n_out):
            axes = grid[i, 0]
            label = result.output_labels[i]
            measured = i in result.measured_outputs
            if measured:
                axes.plot(time, result[label], color=COLOURS[0], label="plant")
            if show_model or not measured:
                axes.plot(
                    time,
                    result[f"Model: {label}"],
                    color=COLOURS[1],
                    lw=1.3,
                    ls="--" if measured else "-",
                    label="model",
                )
            if i in result.controlled_outputs:
                axes.step(
                    time,
                    result[f"Setpoint: {label}"],
                    where="post",
                    color=INK,
                    lw=1,
                    ls="--",
                    label="setpoint",
                )
            _limits(axes, controller.y_limits[i] + model.y_op[i], time)
            axes.set_title(label)
            axes.legend(loc="best", ncols=3)
        limits = np.full((model.n_inputs, 2), np.nan)
        limits[manipulated] = (
            controller.u_limits[:, :2] + model.u_op[manipulated][:, None]
        )
        # Row k + 1 of u is the input that acts from sample k on
        for i in range(model.n_inputs):
            axes = grid[i, 1]
            colour = COLOURS[2] if i in manipulated else COLOURS[3]
            axes.step(time[:-1], result.u[1:, i], where="post", color=colour)
            _limits(axes, limits[i], time)
            suffix = "" if i in manipulated else " (measured disturbance)"
            axes.set_title(result.input_labels[i] + suffix)
        used = model.n_inputs
        if detail:
            for j, i in enumerate(manipulated):
                axes = grid[used + j, 1]
                axes.step(time[:-1], result.du[1:, j], where="post", color=COLOURS[2])
                bound = controller.u_limits[j, 2]
                _limits(axes, (-bound, bound), time)
                axes.set_title(f"Change of {result.input_labels[i]}")
            used += manipulated.size
            axes = grid[used, 1]
            axes.step(time[:-1], result.iterations[1:], where="post", color=COLOURS[6])
            axes.set_title("QP iterations")
            used += 1
        for axes in [*grid[n_out:, 0], *grid[used:, 1]]:
            axes.set_visible(False)
        for column, last in ((0, n_out), (1, used)):
            grid[last - 1, column].set_xlabel(f"Time [{result.time_unit}]")
            grid[last - 1, column].tick_params(labelbottom=True)
    return figure


def plot_timing(result: SimulationResult) -> Figure:
    """
    Plot the time and the solver iterations of each sample.

    Parameters
    ----------
    result : :class:`SimulationResult`
        The simulation to show.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context(STYLE):
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
        top.step(result.time[1:], 1e6 * result.solve_time[1:], color=COLOURS[0], lw=1)
        top.set_title(f"Time per controller update [us], mode {result.mode!r}")
        top.set_ylim(bottom=0)
        bottom.step(result.time[1:], result.iterations[1:], color=COLOURS[6], lw=1)
        bottom.set_title("QP iterations")
        bottom.set_xlabel(f"Time [{result.time_unit}]")
    return figure


def compare_results(results: Mapping[str, SimulationResult]) -> Figure:
    """
    Overlay several simulations of the same system.

    Parameters
    ----------
    results : mapping
        Name and result of each simulation, at most seven.

    Returns
    -------
    matplotlib.figure.Figure
        One panel for each measured output and each input.
    """
    import matplotlib.pyplot as plt

    first = next(iter(results.values()))
    outputs = [first.output_labels[i] for i in first.measured_outputs]
    labels = outputs + first.input_labels
    with plt.rc_context(STYLE):
        figure, grid = plt.subplots(
            len(labels),
            1,
            figsize=(7, 1 + 1.45 * len(labels)),
            sharex=True,
            squeeze=False,
        )
        for axes, label in zip(grid[:, 0], labels, strict=True):
            for colour, (name, result) in zip(COLOURS, results.items(), strict=False):
                if label in outputs:
                    axes.plot(result.time, result[label], color=colour, label=name)
                else:
                    axes.step(
                        result.time[:-1],
                        result[label][1:],
                        where="post",
                        color=colour,
                        label=name,
                    )
            if f"Setpoint: {label}" in first.keys():
                axes.step(
                    first.time,
                    first[f"Setpoint: {label}"],
                    where="post",
                    color=INK,
                    lw=1,
                    ls="--",
                    label="setpoint",
                )
            axes.set_title(label)
        grid[0, 0].legend(loc="best", ncols=3)
        grid[-1, 0].set_xlabel(f"Time [{result.time_unit}]")
    return figure
