"""Chapters 9 and 10: poles, tuning, single precision and timing."""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from bookutils import BLUE, GREEN, INK, MUTE, ORANGE, WIDTH, record, save, table

from pyjmpc.codegen import generate_code
from pyjmpc.examples import EXAMPLES, linear, nonlinear
from pyjmpc.models import NonlinearModel, StateSpace
from pyjmpc.simulation import Simulation


def number(value: float) -> str:
    return f"{value:.3f}"


def poles() -> None:
    """Size and poles of all examples."""
    rows, values = [], {}
    skip = ("no-estimator", "disturbed", "untuned", "helicopter-nonlinear")
    for name, build in EXAMPLES.items():
        if name.endswith(skip):
            continue
        simulation = build()
        c = simulation.controller
        plant = simulation.plant
        if isinstance(plant, NonlinearModel):
            loop = np.abs(c.closed_loop_poles()).max()
        else:
            loop = np.abs(c.closed_loop_poles(plant)).max()
        own = np.abs(c.controller_poles()).max()
        model = np.abs(np.linalg.eigvals(c.model.A)).max()
        values[name] = [model, own, loop]
        rows.append([rf"\code{{{name}}}", number(model), number(own), number(loop)])
    table("poles", rows)
    record("ch09_poles", model__controller__closed_loop=values)


def tuning() -> None:
    """Spectral radius of the closed loop over horizon and weight."""
    model = linear.oscillatory_siso().controller.model
    base = linear.oscillatory_siso().controller
    horizons = np.arange(2, 31)
    weights = np.logspace(-2, 1, 31)
    radius = np.array([[np.abs(base.with_changes(
        prediction_horizon=int(N), control_horizon=1 if N < 3 else 3, input_weights=[w],
        output_weights=[1], constraints=None).closed_loop_poles()).max()
        for N in horizons] for w in weights])
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), width_ratios=(1.15, 1))
    levels = [0, 0.8, 0.85, 0.9, 0.95, 1.0]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#0e3f7a", "#e7f0fc"])
    image = axes[0].contourf(horizons, weights, np.minimum(radius, 1.5), levels=levels, cmap=cmap)
    axes[0].contour(horizons, weights, radius, levels=[1.0], colors=ORANGE, linewidths=1.4)
    axes[0].set(yscale="log", xlabel="Prediction horizon $N_p$", ylabel="Input weight",
                title="Largest pole magnitude, $N_c=3$")
    axes[0].text(2.6, 2.2, "unstable", color=INK, fontsize=7.5)
    figure.colorbar(image, ax=axes[0], ticks=levels[1:])
    axes[0].grid(False)
    for N, colour in ((5, ORANGE), (8, BLUE), (20, GREEN)):
        c = base.with_changes(prediction_horizon=N, control_horizon=3, input_weights=[1],
                              output_weights=[1], constraints=None)
        result = Simulation(c, model, 120, 1.0).solve()
        axes[1].plot(result.time, result.plant_output[:, 0], color=colour, label=f"$N_p={N}$")
    axes[1].axhline(1, color=MUTE, ls="--", lw=0.9)
    axes[1].set(xlabel="Time [s]", title="Step response, weight 1", ylim=(-1, 4))
    axes[1].legend(ncol=3, loc="upper left", columnspacing=1)
    figure.tight_layout(pad=0.5)
    save(figure, "tuning")
    record("ch09_tuning", unstable_share=float((radius >= 1).mean()),
           largest_unstable_horizon=int(horizons[(radius >= 1).any(axis=0)].max()))


def replay() -> None:
    """Rounding errors of an unstable controller that replays measurements."""
    simulation = nonlinear.stirred_tank_reactor()
    controller = simulation.controller
    result = simulation.solve()
    measured = result.plant_output
    rng = np.random.default_rng(0)

    def run(noise):
        controller.reset()
        u = []
        for k in range(200):
            y = measured[k] + noise * rng.standard_normal(2)
            u.append(controller.step(y, simulation.setpoint[k], simulation.measured_disturbance[k]).u[0])
        return np.array(u)

    exact = result.u[1:201, 2]
    error = np.abs(run(1e-12) - exact)
    noise = 1e-12 * rng.standard_normal((350, 2))
    closed = Simulation(controller, simulation.plant, 350, simulation.setpoint,
                        measured_disturbance=simulation.measured_disturbance,
                        output_disturbance=noise).solve()
    loop = np.abs(closed.u[1:201, 2] - exact)
    figure, axis = plt.subplots(figsize=(0.62 * WIDTH, 2.1))
    axis.semilogy(np.maximum(error, 1e-15), color=ORANGE, label="replay of recorded measurements")
    axis.semilogy(np.maximum(loop, 1e-15), color=BLUE, label="closed loop")
    axis.set(xlabel="Sample", title="Change of the input [K] by noise of $10^{-12}$ K", ylim=(1e-15, 1e8))
    axis.legend(loc="upper right")
    figure.tight_layout(pad=0.5)
    save(figure, "replay")
    grow = np.polyfit(np.arange(5, 45), np.log(np.maximum(error[5:45], 1e-15)), 1)[0]
    record("ch09_replay", growth_per_sample=float(np.exp(grow)),
           radius=float(np.abs(controller.controller_poles()).max()),
           largest_replay=float(error.max()), largest_closed_loop=float(loop.max()))


def precision() -> None:
    """Closed loops in single and in double precision, and the memory of the code."""
    rows, values = [], {}
    for name in ("linear/oscillatory-siso", "linear/cessna", "linear/helicopter",
                 "linear/quadcopter", "nonlinear/inverted-pendulum",
                 "embedded/laboratory-helicopter"):
        inputs = []
        for single, tolerance in ((False, 1e-10), (False, 1e-4), (True, 1e-4)):
            simulation = EXAMPLES[name]()
            c = simulation.controller
            options = type(c.options)(**{**c.options.__dict__, "single_precision": single,
                                         "tolerance": tolerance, "max_iterations": 100})
            simulation.controller = c.with_changes(options=options)
            with np.errstate(all="ignore"):
                result = simulation.solve()
            inputs.append(result.u)
        memory = generate_code(simulation.controller, "single").memory
        failures = result.summary()["QP failures"]
        loose, rounded = (float(np.abs(u - inputs[0]).max()) for u in inputs[1:])
        flash, ram = list(memory.values())[:2]
        values[name] = [loose, rounded, memory, failures]
        rows.append([rf"\code{{{name}}}", str(c.n_variables), str(c.n_constraints),
                     f"{flash / 1024:.1f}", f"{ram / 1024:.1f}", f"{loose:.3f}",
                     "fails" if failures else f"{rounded:.3f}"])
    table("precision", rows)
    record("ch10_precision", **values)


def small_gain_example() -> None:
    """A plant in the loop that differs from the model: how much gain error is allowed."""
    base = linear.oscillatory_siso().controller.with_changes(constraints=None)
    model = base.model

    def radius(controller, factor):
        plant = StateSpace(model.A, factor * model.B, model.C, sample_time=model.sample_time)
        return np.abs(controller.closed_loop_poles(plant)).max()

    limits = {}
    for weight in (0.5, 2.0, 5.0):
        c = base.with_changes(input_weights=[weight], prediction_horizon=20, control_horizon=5)
        factors = np.linspace(1, 12, 1101)
        unstable = [f for f in factors if radius(c, f) >= 1]
        limits[weight] = unstable[0] if unstable else None
    record("ch09_gain_margin", largest_gain_factor=limits)


if __name__ == "__main__":
    for part in sys.argv[1:] or ("poles", "tuning", "replay", "precision", "small_gain_example"):
        globals()[part]()
