from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pyjmpc.exceptions import OptionError
from pyjmpc.solvers import ExitFlag, create_solver, kkt_residuals

ALL = ["mehrotra", "wright", "hildreth", "compiled mehrotra", "compiled wright", "casadi"]
INTERIOR = [name for name in ALL if "mehrotra" in name or "wright" in name]


def random_problem(seed, n=8, m=20):
    rng = np.random.default_rng(seed)
    root = rng.standard_normal((n, n))
    A = rng.standard_normal((m, n))
    # The point x = 0 is strictly feasible because every b is positive
    return root @ root.T + np.eye(n), 5 * rng.standard_normal(n), A, rng.random(m) + 0.1


@pytest.mark.parametrize("name", ALL)
def test_small_problem_with_known_solution(name):
    H, f = np.array([[1.0, -1], [-1, 2]]), np.array([-2.0, -6])
    A = np.array([[1.0, 1], [-1, 2], [2, 1], [-1, 0], [0, -1]])
    solution = create_solver(name).solve(H, f, A, [2, 2, 3, 0, 0])
    assert solution.success
    np.testing.assert_allclose(solution.x, [2 / 3, 4 / 3], atol=1e-5)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", INTERIOR)
def test_optimality_conditions(name, seed):
    H, f, A, b = random_problem(seed)
    solution = create_solver(name).solve(H, f, A, b)
    assert solution.status == ExitFlag.SOLVED
    assert max(kkt_residuals(H, f, A, b, solution).values()) < 1e-4


@pytest.mark.parametrize("seed", range(5))
def test_solvers_agree(seed):
    problem = random_problem(seed)
    names = [name for name in ALL if name != "casadi"]
    options = {"tolerance": 1e-9, "max_iterations": 2000}
    x = [create_solver(name, **options).solve(*problem).x for name in names]
    for other in x[1:]:
        np.testing.assert_allclose(other, x[0], atol=1e-5)


def test_mpc_problem_of_jmpc():
    data = loadmat(Path(__file__).parent / "data" / "qp.mat")
    H, f, A, b = data["H"], data["f"].ravel(), data["A"], data["b"].ravel()
    solution = create_solver("mehrotra", tolerance=1e-8).solve(H, f, A, b)
    np.testing.assert_allclose(solution.x, data["x"].ravel(), atol=1e-5)


@pytest.mark.parametrize("name", INTERIOR)
def test_infeasible_problem_is_reported(name):
    solution = create_solver(name).solve(np.eye(1), [0.0], [[1.0], [-1.0]], [-1.0, -1.0])
    assert not solution.success


def test_warm_start_saves_iterations():
    H, f, A, b = random_problem(1, n=20, m=60)
    solver = create_solver("mehrotra")
    cold = solver.solve(H, f, A, b)
    warm = solver.solve(H, f * 1.001, A, b, cold.x, cold.dual, cold.slack)
    assert warm.success
    assert warm.iterations <= cold.iterations


def test_history():
    solution = create_solver("mehrotra", record=True).solve(*random_problem(0))
    assert len(solution.history) == solution.iterations


def test_wrong_use():
    with pytest.raises(OptionError, match="Unknown solver"):
        create_solver("simplex")
    with pytest.raises(OptionError, match="sizes"):
        create_solver("wright").solve(np.eye(2), [1.0], [[1.0]], [1.0])
    with pytest.raises(OptionError, match="positive"):
        create_solver("wright", tolerance=-1)
