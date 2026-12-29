from __future__ import annotations

import ctypes

import numpy as np

from pyjmpc.c_source import read_template
from pyjmpc.compiler import build_shared_library
from pyjmpc.exceptions import OptionError
from pyjmpc.solvers.base import ExitFlag, QPSolution, QPSolver


class CompiledSolver(QPSolver):
    """
    Interior point solvers in C (the MEX solvers of jMPC).

    The C source ships with the package and is compiled on first use, so a C compiler
    must be available. Compiled libraries are cached for the current user.

    Parameters
    ----------
    method : str, optional
        ``"mehrotra"`` (default) or ``"wright"``.
    **kwargs
        Options of :class:`QPSolver`.
    """

    name = "compiled"
    supports_warm_start = True

    def __init__(self, method: str = "mehrotra", **kwargs):
        super().__init__(**kwargs)
        if method not in ("mehrotra", "wright"):
            raise OptionError("method must be 'mehrotra' or 'wright'")
        self.method = method
        sources = {
            name: read_template(name) for name in ("mpc_types.h", "mpc_qp.h", "mpc_qp.c")
        }
        flags = ["-DMPC_SINGLE"] if self.dtype == np.float32 else []
        self._library = build_shared_library(sources, flags)
        pointer = np.ctypeslib.ndpointer(self.dtype, flags="C_CONTIGUOUS")
        real = ctypes.c_float if self.dtype == np.float32 else ctypes.c_double
        self._function = getattr(self._library, f"mpc_qp_{method}")
        self._function.restype = ctypes.c_int
        self._function.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            *[pointer] * 8,
            ctypes.c_int,
            real,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._work = np.empty(0, self.dtype)

    def _solve(self, H, f, A, b, x0, dual0, slack0) -> QPSolution:
        n, m = f.size, b.size
        size = n * n + 3 * n + 6 * m
        if self._work.size < size:
            self._work = np.empty(size, self.dtype)
        x = np.zeros(n, self.dtype) if x0 is None else np.array(x0, self.dtype)
        warm = 0 if x0 is None else 1
        dual, slack = np.zeros(m, self.dtype), np.zeros(m, self.dtype)
        if warm and dual0 is not None:
            warm, dual = 2, np.array(dual0, self.dtype)
            if slack0 is not None:
                warm, slack = 3, np.array(slack0, self.dtype)
        iterations = ctypes.c_int(0)
        status = self._function(
            n,
            m,
            np.ascontiguousarray(H),
            np.ascontiguousarray(f),
            np.ascontiguousarray(A),
            np.ascontiguousarray(b),
            x,
            dual,
            slack,
            self._work,
            warm,
            self.tolerance,
            self.max_iterations,
            ctypes.byref(iterations),
        )
        return QPSolution(x, ExitFlag(status), iterations.value, dual, slack)
