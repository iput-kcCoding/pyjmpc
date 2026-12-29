from __future__ import annotations

import numpy as np

from pyjmpc.solvers.base import ExitFlag, QPSolution, QPSolver


class CasadiSolver(QPSolver):
    """
    Interface to the conic solvers of CasADi.

    It stands in for ``quadprog``, ``qpoases`` and the other third party solvers that
    jMPC can call, and serves as an independent check. CasADi must be installed.

    Parameters
    ----------
    plugin : str, optional
        CasADi plugin, for example ``"qrqp"``, ``"qpoases"``, ``"osqp"`` or ``"hpipm"``.
    **kwargs
        Options of :class:`QPSolver`.
    """

    name = "casadi"

    def __init__(self, plugin: str = "qpoases", **kwargs):
        super().__init__(**kwargs)
        self.plugin = plugin
        self._functions: dict[tuple[int, int], object] = {}

    def _function(self, n_constraints: int, n_variables: int):
        import casadi

        key = (n_constraints, n_variables)
        if key not in self._functions:
            structure = {
                "h": casadi.Sparsity.dense(n_variables, n_variables),
                "a": casadi.Sparsity.dense(*key),
            }
            options = {"error_on_fail": False, "print_time": False}
            if self.plugin == "qrqp":
                options |= {
                    "print_iter": False,
                    "print_header": False,
                    "print_info": False,
                    "max_iter": max(self.max_iterations, 1000),
                }
            elif self.plugin == "qpoases":
                options["printLevel"] = "none"
            elif self.plugin == "osqp":
                limit = max(self.max_iterations, 10000)
                accuracy = {"eps_abs": self.tolerance, "eps_rel": self.tolerance}
                options["osqp"] = {"verbose": False, "max_iter": limit} | accuracy
            self._functions[key] = casadi.conic("qp", self.plugin, structure, options)
        return self._functions[key]

    def _solve(self, H, f, A, b, x0, dual0, slack0) -> QPSolution:
        function = self._function(*A.shape)
        # A cold start, because qrqp may cycle when it starts from the last solution
        result = function(h=H, g=f, a=A, uba=b)
        stats = function.stats()
        x, dual = np.array(result["x"]).ravel(), np.array(result["lam_a"]).ravel()
        status = ExitFlag.SOLVED if stats["success"] else ExitFlag.UNKNOWN
        return QPSolution(x, status, int(stats.get("iter_count", 0)), dual, b - A @ x)
