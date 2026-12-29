from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from pyjmpc.solvers.base import ExitFlag, QPSolution, QPSolver

STEP_FACTOR = 0.9995
FULL_STEP = 0.999995
STEP_PENALTY = 0.1
MAX_CENTERING = 0.99999
MAX_CHOLESKY_FAILURES = 2


def step_length(
    dual: np.ndarray, d_dual: np.ndarray, slack: np.ndarray, d_slack: np.ndarray
) -> float:
    """
    Longest step that keeps multipliers and slacks positive.

    Parameters
    ----------
    dual, d_dual, slack, d_slack : numpy.ndarray
        Current point and search direction.

    Returns
    -------
    float
        Step length between 0 and 1, reduced by a safety factor.
    """
    value = np.concatenate([dual, slack])
    change = np.concatenate([d_dual, d_slack])
    after = value + change
    blocking = after < np.finfo(value.dtype).eps
    if not np.any(blocking):
        return FULL_STEP
    ratio = 1 - after[blocking] / change[blocking]
    return STEP_FACTOR * min(1.0, float(np.min(ratio)))


class _InteriorPointSolver(QPSolver):
    """Steps shared by the two primal-dual interior point solvers of jMPC."""

    supports_warm_start = True
    # Iterations before the solver may report an infeasible problem
    infeasibility_start = 4

    def _solve(self, H, f, A, b, x0, dual0, slack0) -> QPSolution:
        real, eps = self.dtype.type, np.finfo(self.dtype).eps
        n_constraints = b.size
        scale = max(np.max(np.abs(M)) for M in (H, f, A, b))
        start = np.sqrt(scale) if scale > 1 else real(0.5)
        cold = np.full(n_constraints, start, dtype=self.dtype)
        x = np.zeros(f.size, self.dtype) if x0 is None else np.array(x0, self.dtype)
        dual, slack = cold.copy(), cold.copy()
        if x0 is not None and dual0 is not None:
            dual = np.array(dual0, self.dtype)
            if slack0 is not None:
                slack = np.array(slack0, self.dtype)

        r_dual = -H @ x - f - A.T @ dual
        r_primal = b - A @ x
        mu = dual @ slack / n_constraints
        self._sigma = real(0.1)
        self._scaling, failures = 1.0, 0
        phi = phi1 = real(1e30)
        violation, violation1 = real(10), real(100)
        status, history, iteration = ExitFlag.MAX_ITERATIONS, [], 0

        for iteration in range(1, self.max_iterations + 1):
            weight = dual / slack
            matrix = H + A.T @ (weight[:, None] * A)
            try:
                factor = cho_factor(matrix, check_finite=False)
            except LinAlgError:
                failures += 1
                if failures > MAX_CHOLESKY_FAILURES:
                    status = ExitFlag.CHOLESKY_FAILURE
                    break
                self._scaling -= STEP_PENALTY

                def solve(rhs, matrix=matrix):
                    return np.linalg.lstsq(matrix, rhs, rcond=None)[0]
            else:

                def solve(rhs, factor=factor):
                    return cho_solve(factor, rhs, check_finite=False)

            direction = self._direction(
                solve, A, dual, slack, weight, r_dual, r_primal, mu
            )
            if direction is None:
                status = ExitFlag.NUMERICAL_ERROR
                break
            d_x, d_dual, d_slack = direction
            alpha = step_length(dual, d_dual, slack, d_slack)
            if not alpha >= eps:
                status = ExitFlag.NUMERICAL_ERROR
                break
            alpha = real(alpha * self._scaling)
            x = x + alpha * d_x
            dual = dual + alpha * d_dual
            slack = slack + alpha * d_slack
            # The dual residual is linear in the step, so it only shrinks
            r_dual = (1 - alpha) * r_dual
            r_primal = b - A @ x

            mu_old, mu = mu, dual @ slack / n_constraints
            violation2, violation1 = violation1, violation
            dual_error = np.max(np.abs(r_dual))
            violation = np.max(np.abs(r_primal - slack))
            phi2, phi1 = phi1, phi
            phi = (max(dual_error, violation) + mu * n_constraints) / scale
            if self.record:
                history.append(
                    {
                        "phi": float(phi),
                        "mu": float(mu),
                        "sigma": float(self._sigma),
                        "alpha": float(alpha),
                        "dual residual": float(dual_error),
                        "primal residual": float(violation),
                    }
                )
            if not (np.isfinite(mu) and np.isfinite(phi)):
                status = ExitFlag.NUMERICAL_ERROR
                break
            if mu <= self.tolerance and phi <= self.tolerance:
                status = ExitFlag.SOLVED
                break
            if (
                iteration > self.infeasibility_start
                and violation / scale > self.tolerance / 10
            ):
                limit = 10 * self.tolerance
                stalled = (
                    abs(violation - violation1) < limit * violation
                    and abs(violation1 - violation2) < limit * violation1
                )
                if stalled or self._diverges(phi, phi1, phi2):
                    status = ExitFlag.INFEASIBLE
                    break
            self._update_centering(mu, mu_old)
        return QPSolution(x, status, iteration, dual, slack, history)

    def _diverges(self, phi, phi1, phi2) -> bool:
        return False

    def _update_centering(self, mu, mu_old) -> None:
        """Choose the centring parameter of the next iteration."""


class WrightSolver(_InteriorPointSolver):
    """
    Primal-dual interior point solver with one solve per iteration.

    This is ``quad_wright`` of jMPC. The centring parameter is the cube of the
    reduction of the duality measure in the previous iteration.
    """

    name = "wright"
    infeasibility_start = 6

    def _direction(self, solve, A, dual, slack, weight, r_dual, r_primal, mu):
        centering = mu * self._sigma / dual
        scaled = weight * (r_primal - centering)
        d_x = solve(r_dual + A.T @ scaled)
        d_dual = weight * (A @ d_x) - scaled
        d_slack = -slack + centering - slack / dual * d_dual
        return d_x, d_dual, d_slack

    def _update_centering(self, mu, mu_old) -> None:
        self._sigma = min((mu / mu_old) ** 3, self.dtype.type(MAX_CENTERING))


class MehrotraSolver(_InteriorPointSolver):
    """
    Primal-dual interior point solver with predictor and corrector steps.

    This is ``quad_mehrotra`` of jMPC, the default solver. Both steps of an iteration
    share one Cholesky factorisation.
    """

    name = "mehrotra"

    def _direction(self, solve, A, dual, slack, weight, r_dual, r_primal, mu):
        scaled = weight * r_primal
        rhs = r_dual + A.T @ scaled
        d_x = solve(rhs)
        d_dual = weight * (A @ d_x) - scaled
        d_slack = -slack - slack / dual * d_dual
        alpha = step_length(dual, d_dual, slack, d_slack)
        if not alpha >= np.finfo(self.dtype).eps:
            return None
        alpha = self.dtype.type(alpha * self._scaling)
        mu_affine = (dual + alpha * d_dual) @ (slack + alpha * d_slack) / dual.size
        self._sigma = min((mu_affine / mu) ** 3, self.dtype.type(MAX_CENTERING))
        correction = (self._sigma * mu - d_dual * d_slack) / slack
        d_x = solve(rhs - A.T @ correction)
        A_d_x = A @ d_x
        d_dual = weight * A_d_x - scaled + correction
        d_slack = r_primal - A_d_x - slack
        return d_x, d_dual, d_slack

    def _diverges(self, phi, phi1, phi2) -> bool:
        return phi > phi1 > phi2
