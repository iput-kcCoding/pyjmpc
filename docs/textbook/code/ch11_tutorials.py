"""Chapters 11 to 14: figures and numbers of the examples of jMPC."""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from bookutils import BLUE, INK, MUTE, ORANGE, WIDTH, overview, record, save, table

from pyjmpc.examples import EXAMPLES, documentation, linear, nonlinear
from pyjmpc.models import StateSpace
from pyjmpc.simulation import Simulation

FIGURES = {
    "linear/oscillatory-siso": 2, "linear/rossiter-mimo": 2, "linear/cessna": 2,
    "linear/helicopter": 3, "linear/wood-berry": 2, "linear/quadruple-tank": 3,
    "linear/quadcopter": 4, "nonlinear/helicopter": 3, "nonlinear/quadruple-tank": 3,
    "nonlinear/inverted-pendulum": 3, "nonlinear/reactor": 3, "nonlinear/distillation": 3,
    "documentation/quadruple-tank-disturbed": 3, "documentation/servo": 3,
    "documentation/servo-untuned": 3, "documentation/helicopter-nonlinear": 3,
    "documentation/reactor": 3, "documentation/distillation": 3,
    "embedded/laboratory-helicopter": 3,
}


def examples() -> None:
    """One figure for each example and one table for all."""
    rows, values = [], {}
    for name, columns in FIGURES.items():
        simulation = EXAMPLES[name]()
        result = simulation.solve()
        figure = overview(simulation.controller, result, columns)
        save(figure, "ex_" + name.replace("/", "_").replace("-", "_"))
        s = result.summary()
        c = simulation.controller
        active, total = s["Samples with active constraints"], s["QP iterations in total"]
        values[name] = s
        rows.append([rf"\code{{{name}}}", str(c.model.n_states), f"{c.sample_time:g}",
                     str(c.prediction_horizon), str(c.n_variables), str(c.n_constraints),
                     f"{active}/{s['Samples']}", str(s["QP iterations per sample, maximum"]),
                     str(s["QP failures"])])
        del total
    table("examples", rows)
    record("ch11_examples", **values)


def variants() -> None:
    """Changes of the examples that the text discusses."""
    values = {}
    # Wood-Berry: horizon shorter and longer than the dead time
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    for N, colour in ((3, ORANGE), (12, BLUE)):
        simulation = linear.wood_berry()
        c = simulation.controller.with_changes(prediction_horizon=N, control_horizon=min(5, N), constraints=None)
        result = Simulation(c, simulation.plant, 60, [1, 0.5]).solve()
        for i in range(2):
            axes[i].plot(result.time, result.plant_output[:, i], color=colour, label=f"$N_p={N}$")
        values[f"wood-berry radius Np={N}"] = float(np.abs(c.closed_loop_poles()).max())
    for i, (axis, r) in enumerate(zip(axes, (1, 0.5), strict=True)):
        axis.axhline(r, color=MUTE, ls="--", lw=0.9)
        axis.set(xlabel="Time [min]", title=("Distillate", "Bottoms")[i] + " methanol")
    axes[0].legend()
    figure.tight_layout(pad=0.5)
    save(figure, "wood_berry_horizon")

    # Column: feedforward from the measured disturbances
    simulation = nonlinear.distillation_column()
    informed = simulation.solve()
    d = simulation.measured_disturbance

    class Blind:
        """Hide the disturbance measurement from the controller."""

        def __getattr__(self, name):
            return getattr(simulation.controller, name)

        def step(self, y, setpoint, disturbance=None):
            return simulation.controller.step(y, setpoint, None)

    blind = simulation.solve(controller=Blind())
    window = slice(50, 200)
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1))
    axes[0].step(informed.time[window], d[window, 1], where="post", color=INK)
    axes[0].set(title="Feed mole fraction", xlabel="Time [min]")
    for result, colour, label in ((blind, ORANGE, "not used"), (informed, BLUE, "used")):
        error = result.plant_output[:, 0] - result.setpoint[:, 0]
        axes[1].plot(result.time[window], 1e3 * error[window], color=colour, label=label)
        axes[2].step(result.time[window], result.u[window, 2], where="post", color=colour)
        for part, event in ((slice(75, 139), "composition"), (slice(140, 201), "flow rate")):
            values[f"column {event}, measurement {label}"] = {
                "largest error": float(np.abs(error[part]).max()),
                "sum of errors": float(np.abs(error[part]).sum())}
    axes[1].set(title="Error of the product [$10^{-3}$]", xlabel="Time [min]")
    axes[1].legend(title="measurement", title_fontsize=7.5)
    axes[2].set(title="Reflux ratio", xlabel="Time [min]")
    figure.tight_layout(pad=0.5)
    save(figure, "feedforward")

    # Linear tanks: the operating point of the model does not fit the linear plant
    simulation = linear.quadruple_tank()
    old = simulation.controller
    absolute = StateSpace(old.model.A, old.model.B, old.model.C, sample_time=3)
    absolute = absolute.with_unmeasured_outputs([2, 3])
    repaired = Simulation(old.with_changes(model=absolute), simulation.plant, 250,
                          simulation.setpoint).solve()
    first = simulation.solve()
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1))
    for result, colour, label in ((first, ORANGE, "with operating point"), (repaired, BLUE, "without")):
        axes[0].plot(result.time, result.plant_output[:, 0], color=colour, label=label)
        axes[1].plot(result.time, result.model_output[:, 2], color=colour)
        axes[2].plot(result.time, result.plant_state[:, 2], color=colour)
        values[f"linear tanks, {label}"] = {
            "level 1": float(result.plant_output[90, 0]), "predicted level 3": float(result.model_output[90, 2]),
            "level 3 of the plant": float(result.plant_state[90, 2])}
    axes[0].step(first.time, first.setpoint[:, 0], where="post", color=MUTE, ls="--", lw=0.9)
    axes[1].axhline(10, color=ORANGE, ls=":", lw=1)
    axes[0].set(title="Level 1 [cm]", xlabel="Time [s]")
    axes[1].set(title="Level 3 [cm], predicted", xlabel="Time [s]", ylim=(0, 11))
    axes[2].set(title="Level 3 [cm], plant", xlabel="Time [s]", ylim=(0, 11))
    axes[0].legend(loc="lower right")
    figure.tight_layout(pad=0.5)
    save(figure, "tank_operating_point")

    # Pendulum: horizon and precision
    rows = []
    for N in (15, 20, 30, 40, 60):
        cells = [str(N)]
        for single in (False, True):
            simulation = nonlinear.inverted_pendulum()
            c = simulation.controller
            options = type(c.options)(**{**c.options.__dict__, "single_precision": single})
            simulation.controller = c.with_changes(options=options, prediction_horizon=N)
            with np.errstate(all="ignore"):
                result = simulation.solve()
            condition = np.linalg.cond(simulation.controller.H.astype(float))
            failures = int((result.status < 0).sum())
            values[f"pendulum Np={N} single={single}"] = {"condition": condition, "failures": failures}
            if not single:
                exponent = int(np.floor(np.log10(condition)))
                cells.append(rf"${condition / 10**exponent:.1f}\times10^{{{exponent}}}$")
            cells.append(str(failures))
        rows.append(cells)
    table("pendulum", rows)

    # Helicopter: linear and nonlinear plant with the same controller
    a, b = documentation.helicopter().solve(), documentation.helicopter(True).solve()
    values["helicopter linear plant, largest pitch [rad]"] = float(np.abs(a.plant_output[:, 2]).max())
    values["helicopter nonlinear plant, largest pitch [rad]"] = float(np.abs(b.plant_output[:, 2]).max())
    # Servo: torque that the model predicts, for both tunings
    for tuned in (False, True):
        simulation = documentation.servomechanism(tuned)
        result = simulation.solve()
        y = result.plant_output[:, 0]
        after = y[51:]
        settle = np.nonzero(np.abs(after - 1) > 0.02)[0]
        values[f"servo tuned={tuned}"] = {
            "overshoot": float(after.max() - 1), "settling samples 2 %": int(settle.max() + 1),
            "largest torque": float(np.abs(result.model_output[:, 1]).max()),
            "largest voltage": float(np.abs(result.u).max())}
    # Reactor: rate limit
    for limit in (np.inf, 20):
        result = nonlinear.stirred_tank_reactor(limit).solve()
        values[f"reactor rate limit {limit}"] = {
            "largest jacket step": float(np.abs(result.du).max()),
            "largest overshoot": float((result.plant_output[51:199, 1] - 375).max()),
            "lowest jacket": float(result.u[:, 2].min()), "highest jacket": float(result.u[:, 2].max())}
    # Column: hard and soft limit of the feed tray
    for soft in (True, False):
        result = nonlinear.distillation_column(soft).solve()
        values[f"column soft={soft}"] = {
            "largest feed tray": float(result.plant_output[1:, 1].max()),
            "failures": int((result.status < 0).sum())}
    # Tanks: levels of the steady states
    plant_result = nonlinear.quadruple_tank().solve()
    values["tanks final error [cm]"] = np.abs(plant_result.plant_output[95, :2] - 15)
    # Quadcopter: control horizon as 30 single moves
    c = linear.quadcopter().controller
    values["quadcopter variables"] = [c.n_variables, c.with_changes(control_horizon=30).n_variables]
    record("ch11_variants", **values)


if __name__ == "__main__":
    for part in sys.argv[1:] or ("examples", "variants"):
        globals()[part]()
