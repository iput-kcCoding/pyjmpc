from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from pyjmpc.solvers.base import ExitFlag, QPSolution, QPSolver


class HildrethSolver(QPSolver):
    """
    Coordinate ascent on the dual problem (``quad_hildreth`` in jMPC).

    The method needs no matrix factorisation inside the iterations and handles linearly
    dependent constraints, but its convergence is only linear.
    """

    name = "hildreth"

    def _solve(self, H, f, A, b, x0, dual0, slack0) -> QPSolution:
        try:
            factor = cho_factor(H)
        except LinAlgError:
            nan = np.full(f.size, np.nan)
            return QPSolution(nan, ExitFlag.CHOLESKY_FAILURE, 0)
        x = -cho_solve(factor, f)
        H_inv_At = cho_solve(factor, A.T)
        P = A @ H_inv_At
        gap = b - A @ x
        dual = np.zeros_like(b)
        diagonal = np.diag(P)
        history, status, iteration = [], ExitFlag.MAX_ITERATIONS, 0
        for iteration in range(1, self.max_iterations + 1):  # noqa: B007
            previous = dual.copy()
            for i in range(b.size):
                # A zero row cannot be influenced by x and needs no multiplier
                if diagonal[i] > 0:
                    rest = P[i] @ dual - diagonal[i] * dual[i] + gap[i]
                    dual[i] = max(0, -rest / diagonal[i])
            change = np.linalg.norm(dual - previous)
            if self.record:
                history.append({"change": float(change)})
            if change <= self.tolerance:
                status = ExitFlag.SOLVED
                break
        x = x - H_inv_At @ dual
        return QPSolution(x, status, iteration, dual, b - A @ x, history)
