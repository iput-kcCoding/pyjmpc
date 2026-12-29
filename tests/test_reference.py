"""The closed loop simulations of jMPC, compared with its MATLAB results."""

from __future__ import annotations

import numpy as np
import pytest
from reference import load_case

# Case 9 and 10 integrate a nonlinear plant with another solver than MATLAB
TOLERANCE = dict.fromkeys(range(1, 9), 1e-7) | {9: 1e-5, 10: 5e-3}


@pytest.mark.parametrize("mode", ["python", "compiled"])
@pytest.mark.parametrize("number", range(1, 11))
def test_closed_loop(number, mode):
    simulation, reference = load_case(number)
    result = simulation.solve(mode)
    expected = np.reshape(reference["yp"], result.plant_output.shape)
    np.testing.assert_allclose(result.plant_output, expected, atol=TOLERANCE[number])
    assert result.iterations.sum() == np.sum(reference["iter"])


@pytest.mark.parametrize("solver", ["wright", "hildreth", "casadi"])
@pytest.mark.parametrize("number", [1, 3, 5])
def test_other_solvers_find_the_same_input(number, solver):
    if solver == "casadi":
        pytest.importorskip("casadi")
    simulation, _ = load_case(number, tolerance=1e-10, max_iterations=100)
    other, _ = load_case(number, solver, max_iterations=5000, tolerance=1e-10)
    a, b = simulation.solve(), other.solve()
    np.testing.assert_allclose(a.u, b.u, atol=1e-4)


def test_single_precision():
    double = load_case(3)[0].solve()
    single = load_case(3, single_precision=True)[0].solve()
    scale = np.abs(double.plant_output).max()
    assert np.abs(double.plant_output - single.plant_output).max() < 2e-2 * scale
