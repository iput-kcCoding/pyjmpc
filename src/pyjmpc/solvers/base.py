from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike

from pyjmpc.exceptions import OptionError


class ExitFlag(IntEnum):
    """Status of a quadratic programme, with the numbers used by jMPC."""

    SOLVED = 1
    UNCONSTRAINED = 0
    MAX_ITERATIONS = -1
    CHOLESKY_FAILURE = -2
    NUMERICAL_ERROR = -3
    INFEASIBLE = -4
    SLOW_PROGRESS = -5
    UNKNOWN = -6


@dataclass
class QPSolution:
    """
    Result of a quadratic programme.

    Attributes
    ----------
    x : numpy.ndarray
        Primal solution, the last iterate if the solver stopped early.
    status : ExitFlag
        Why the solver stopped.
    iterations : int
        Number of iterations.
    dual, slack : numpy.ndarray or None
        Multipliers and slacks ``b - A x`` of the constraints.
    history : list of dict
        One entry per iteration, filled only if ``record`` is set in the solver.
    """

    x: np.ndarray
    status: ExitFlag
    iterations: int
    dual: np.ndarray | None = None
    slack: np.ndarray | None = None
    history: list[dict[str, float]] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.status in (ExitFlag.SOLVED, ExitFlag.UNCONSTRAINED)


class QPSolver(ABC):
    """
    Solver for ``min 1/2 x'Hx + f'x`` subject to ``Ax <= b``.

    Parameters
    ----------
    tolerance : float, optional
        Convergence tolerance. Default 1e-6, or 1e-4 in single precision.
    max_iterations : int, optional
        Iteration limit.
    dtype : numpy dtype, optional
        ``float64`` (default) or ``float32``.
    record : bool, optional
        Store the progress of each iteration in the solution.
    """

    name = "base"
    supports_warm_start = False

    def __init__(
        self,
        tolerance: float | None = None,
        max_iterations: int = 200,
        dtype: type = np.float64,
        record: bool = False,
    ):
        self.dtype = np.dtype(dtype)
        if tolerance is None:
            tolerance = 1e-4 if self.dtype == np.float32 else 1e-6
        if tolerance <= 0 or max_iterations < 1:
            raise OptionError("Tolerance and iteration limit must be positive")
        self.tolerance = tolerance
        self.max_iterations = int(max_iterations)
        self.record = record

    def solve(
        self,
        H: ArrayLike,
        f: ArrayLike,
        A: ArrayLike,
        b: ArrayLike,
        x0: np.ndarray | None = None,
        dual0: np.ndarray | None = None,
        slack0: np.ndarray | None = None,
    ) -> QPSolution:
        """
        Solve one problem.

        Parameters
        ----------
        H, f, A, b : array_like
            Problem data. ``H`` must be symmetric and positive definite.
        x0, dual0, slack0 : numpy.ndarray, optional
            Warm start. Each one is used only if the ones before it are given.

        Returns
        -------
        :class:`QPSolution`
            The solution with its status.
        """
        H, f, A, b = (np.asarray(value, dtype=self.dtype) for value in (H, f, A, b))
        if H.shape != (f.size, f.size) or A.shape != (b.size, f.size):
            raise OptionError("The sizes of H, f, A and b do not match")
        return self._solve(H, f.ravel(), A, b.ravel(), x0, dual0, slack0)

    @abstractmethod
    def _solve(self, H, f, A, b, x0, dual0, slack0) -> QPSolution:
        """Solve a problem whose data has the right type and size."""


def kkt_residuals(
    H: np.ndarray, f: np.ndarray, A: np.ndarray, b: np.ndarray, solution: QPSolution
) -> dict[str, float]:
    """
    Largest violation of each optimality condition.

    Returns
    -------
    dict
        ``"stationarity"``, ``"primal"``, ``"dual"`` and ``"complementarity"``.
    """
    x, dual = solution.x, solution.dual
    gap = A @ x - b
    return {
        "stationarity": float(np.max(np.abs(H @ x + f + A.T @ dual))),
        "primal": float(max(np.max(gap), 0)),
        "dual": float(max(np.max(-dual), 0)),
        "complementarity": float(np.max(np.abs(dual * gap))),
    }
