from __future__ import annotations

import numpy as np
import pytest

from pyjmpc.blocks import BlockDiagram, Function, Source
from pyjmpc.examples import EXAMPLES, diagrams
from pyjmpc.exceptions import ModelError
from pyjmpc.plotting import compare_results, plot_result, plot_timing
from pyjmpc.solvers import ExitFlag


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_example(name):
    simulation = EXAMPLES[name]()
    result = simulation.solve()
    assert np.isfinite(result.plant_output).all()
    # One solvable problem of the Wood-Berry column is reported as infeasible
    allowed = 1 if name == "linear/wood-berry" else 0
    assert result.summary()["QP failures"] <= allowed


@pytest.mark.parametrize(
    "name", ["linear/quadruple-tank", "documentation/quadruple-tank-disturbed"]
)
def test_block_diagram_equals_simulation(name):
    simulation = EXAMPLES[name]()
    signals = diagrams.closed_loop_diagram(simulation).run(simulation.n_samples)
    n = simulation.n_samples
    result = simulation.solve()
    np.testing.assert_allclose(signals["sensor.y"], result.plant_output[:n], atol=1e-12)
    np.testing.assert_allclose(signals["controller.u"], result.u[1:], atol=1e-12)


def test_algebraic_loop():
    diagram = BlockDiagram(1.0)
    diagram.add(Source("r", [1.0]), Function("sum", np.subtract, ["a", "b"]))
    diagram.connect("r", "sum.a")
    with pytest.raises(ModelError, match="not connected"):
        diagram.run(1)
    diagram.connect("sum", "sum.b")
    with pytest.raises(ModelError, match="Algebraic loop"):
        diagram.run(1)


def test_plots(tmp_path):
    simulation = EXAMPLES["nonlinear/reactor"]()
    result = simulation.solve()
    figures = [
        plot_result(simulation.controller, result),
        plot_result(simulation.controller, result, detail=True),
        plot_timing(result),
        compare_results({"a": result, "b": result}),
    ]
    for i, figure in enumerate(figures):
        figure.savefig(tmp_path / f"{i}.png")


@pytest.mark.parametrize("name", ["pendulum", "helicopter", "reactor"])
def test_animation(name, tmp_path):
    diagrams.animate(name, str(tmp_path / "a.gif"), stride=80)
    assert (tmp_path / "a.gif").stat().st_size > 1000


def test_cold_start_after_a_failed_problem():
    # Diverged multipliers once made all later problems fail on some processors
    simulation = EXAMPLES["linear/wood-berry"]()
    solver = simulation.controller._solver
    original, failed, starts = solver.solve, [], []

    def solve(H, f, A, b, *warm):
        solution = original(H, f, A, b, *warm)
        if failed and len(starts) == 0:
            starts.append(warm)
        if not failed:
            solution.status = ExitFlag.NUMERICAL_ERROR
            solution.dual = np.full_like(solution.dual, 1e30)
            failed.append(True)
        return solution

    solver.solve = solve
    result = simulation.solve()
    assert starts == [(None, None, None)]
    assert result.summary()["QP failures"] <= 2
