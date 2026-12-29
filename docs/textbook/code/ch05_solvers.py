"""Chapters 5 to 8: estimator, solvers, scaling and warm start."""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from bookutils import BLUE, GREEN, MUTE, ORANGE, WIDTH, YELLOW, record, save, table

from pyjmpc.examples import EXAMPLES, documentation, linear
from pyjmpc.simulation import Simulation
from pyjmpc.solvers import create_solver


def estimator() -> None:
    """Tanks with noise and an unmeasured load, for three estimator gains."""
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.2))
    base = documentation.quadruple_tank(True)
    model = base.controller.model
    choices = {
        "no estimator": (None, ORANGE),
        "$Q=I$": (model.kalman_gain(), BLUE),
        "$Q=0.01\\,I$": (model.kalman_gain(0.01 * np.eye(4), np.eye(4)), GREEN),
    }
    values = {}
    for label, (gain, colour) in choices.items():
        controller = base.controller.with_changes(estimator_gain=gain)
        simulation = documentation.quadruple_tank(True)
        simulation.controller = controller
        result = simulation.solve()
        settled = slice(150, 199)
        moves = float(np.std(result.du[settled, 0]))
        error = float(np.sqrt(np.mean(
            (result.plant_state[settled, 0] - result.setpoint[settled, 0]) ** 2)))
        largest = 0 if gain is None else float(np.abs(gain).max())
        quiet = Simulation(controller, simulation.plant, 250, simulation.setpoint,
                           input_disturbance=simulation.input_disturbance).solve()
        dip = float(np.abs(quiet.plant_state[80:99, 0] - 15).max())
        values[label] = [largest, moves, error, dip]
        axes[0].plot(result.time[80:130], result.plant_state[80:130, 0], color=colour, label=label)
        axes[1].step(result.time[80:130], result.u[80:130, 0], where="post", color=colour)
    axes[0].set(xlabel="Time [s]", title="Level 1 [cm]")
    axes[1].set(xlabel="Time [s]", title="Pump 1 voltage [V]")
    axes[0].legend()
    figure.tight_layout(pad=0.5)
    save(figure, "estimator")
    record("ch05_estimator", largest_gain__move_std__rms_error__deviation_after_load=values)


def recorded_problems(simulation, n_samples=None):
    """Run a closed loop and keep the constrained quadratic programmes."""
    controller, problems = simulation.controller, []

    class Recorder:
        def __getattr__(self, name):
            return getattr(controller, name)

        def step(self, y, setpoint, disturbance=None):
            action = controller.step(y, setpoint, disturbance)
            if action.iterations:
                problems.append({k: np.array(v) for k, v in controller.last_problem.items()})
            return action

    simulation.solve(controller=Recorder())
    return problems


def convergence() -> None:
    """Iterations of the three solvers on the same problems."""
    problems = recorded_problems(linear.cessna())
    problem = max(problems, key=lambda p: create_solver("mehrotra").solve(
        p["H"], p["f"], p["A"], p["b"]).iterations)
    data = [problem[k] for k in "HfAb"]
    reference = create_solver("mehrotra", tolerance=1e-12, max_iterations=100).solve(*data)
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2))
    for name, colour in (("wright", ORANGE), ("mehrotra", BLUE)):
        solution = create_solver(name, tolerance=1e-10, max_iterations=60, record=True).solve(*data)
        history = solution.history
        n = np.arange(1, len(history) + 1)
        axes[0].semilogy(n, [h["mu"] for h in history], color=colour, label=name.capitalize())
        axes[1].semilogy(n, [h["sigma"] for h in history], color=colour)
    axes[0].set(xlabel="Iteration", title="Mean complementarity $\\mu$")
    axes[1].set(xlabel="Iteration", title="Centring parameter $\\sigma$")
    axes[0].legend()
    # The primal error of Hildreth needs one run for each number of sweeps
    sweeps = np.unique(np.logspace(0, 3.3, 24).astype(int))
    errors = [np.abs(create_solver("hildreth", tolerance=1e-14, max_iterations=int(s))
                     .solve(*data).x - reference.x).max() for s in sweeps]
    axes[2].loglog(sweeps, np.maximum(errors, 1e-14), color=GREEN)
    axes[2].set(xlabel="Sweep", title="Hildreth: error of the solution")
    figure.tight_layout(pad=0.5)
    save(figure, "convergence")

    statistics, everything = {}, []
    for name in ("linear/oscillatory-siso", "linear/cessna", "linear/helicopter",
                 "linear/rossiter-mimo", "documentation/quadruple-tank", "documentation/reactor"):
        # Hildreth is slow in Python, so at most 40 problems of each example are solved
        problems = recorded_problems(EXAMPLES[name]())
        problems = problems[:: -(-len(problems) // 40)]
        row = {}
        solutions = {}
        for solver, limit in (("hildreth", 2000), ("wright", 100), ("mehrotra", 100)):
            engine = create_solver(solver, tolerance=1e-8, max_iterations=limit)
            solutions[solver] = [engine.solve(*[p[k] for k in "HfAb"]) for p in problems]
            iterations = [s.iterations for s in solutions[solver]]
            row[solver] = [float(np.median(iterations)), int(max(iterations)),
                           int(sum(not s.success for s in solutions[solver]))]
        row["difference"] = float(max(
            np.abs(a.x - b.x).max() for a, b in
            zip(solutions["wright"], solutions["mehrotra"], strict=True)
            if a.success and b.success))
        row["problems"] = len(problems)
        statistics[name] = row
        cells = [rf"\code{{{name}}}", str(len(problems))]
        for solver in ("hildreth", "wright", "mehrotra"):
            median, largest, failed = row[solver]
            cells += [f"{median:.0f}", f"{largest}" + (f" ({failed})" if failed else "")]
        everything.append(cells)
    table("solvers", everything)
    record("ch07_solvers", **statistics)


def accuracy() -> None:
    """Error of the first input against the tolerance."""
    problems = recorded_problems(linear.helicopter())
    exact = create_solver("mehrotra", tolerance=1e-13, max_iterations=100)
    best = [exact.solve(*[p[k] for k in "HfAb"]) for p in problems]
    rows = {}
    for tolerance in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10):
        solver = create_solver("mehrotra", tolerance=tolerance, max_iterations=100)
        solutions = [solver.solve(*[p[k] for k in "HfAb"]) for p in problems]
        error = max(np.abs(a.x[:2] - b.x[:2]).max() for a, b in zip(solutions, best, strict=True))
        rows[tolerance] = [error, float(np.mean([s.iterations for s in solutions]))]
    record("ch07_accuracy", error_and_mean_iterations=rows)


def warm_start() -> None:
    """Iterations of the closed loop with and without a warm start."""
    rows, record_rows = [], {}
    for name in ("linear/oscillatory-siso", "linear/cessna", "linear/helicopter",
                 "documentation/quadruple-tank", "nonlinear/inverted-pendulum", "nonlinear/reactor"):
        counts = []
        for solver in ("wright", "mehrotra"):
            for warm in (False, True):
                simulation = EXAMPLES[name]()
                old = simulation.controller
                options = type(old.options)(**{**old.options.__dict__, "solver": solver, "warm_start": warm})
                simulation.controller = old.with_changes(options=options)
                iterations = simulation.solve().iterations
                active = max(np.count_nonzero(iterations), 1)
                counts.append(iterations.sum() / active)
        rows.append([rf"\code{{{name}}}", *[f"{c:.1f}" for c in counts]])
        record_rows[name] = counts
    table("warm_start", rows)
    record("ch07_warm_start", wright_cold__wright_warm__mehrotra_cold__mehrotra_warm=record_rows)


def scaling() -> None:
    """Condition number with and without scaling and normalised slacks."""
    from pyjmpc.battery import ChargingModel, charging_controller

    cases = {
        "linear/rossiter-mimo": linear.rossiter_mimo().controller,
        "linear/helicopter": linear.helicopter().controller,
        "nonlinear/helicopter": EXAMPLES["nonlinear/helicopter"]().controller,
        "battery": charging_controller(ChargingModel()),
    }
    rows, values = [], {}
    for name, controller in cases.items():
        numbers = []
        for scale, normalise in ((False, False), (True, False), (True, True)):
            options = type(controller.options)(
                **{**controller.options.__dict__, "scale": scale, "normalise_slacks": normalise})
            numbers.append(np.linalg.cond(controller.with_changes(options=options).H))
        values[name] = numbers
        cells = []
        for number in numbers:
            exponent = int(np.floor(np.log10(number)))
            cells.append(rf"${number / 10**exponent:.1f}\times10^{{{exponent}}}$")
        rows.append([rf"\code{{{name}}}", *cells])
    table("scaling", rows)
    record("ch08_scaling", none__scaled__normalised=values)


if __name__ == "__main__":
    for part in sys.argv[1:] or ("estimator", "convergence", "accuracy", "warm_start", "scaling"):
        globals()[part]()
