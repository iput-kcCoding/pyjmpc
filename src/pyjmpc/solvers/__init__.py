from __future__ import annotations

from pyjmpc.exceptions import OptionError
from pyjmpc.solvers.base import ExitFlag, QPSolution, QPSolver, kkt_residuals
from pyjmpc.solvers.casadi_solver import CasadiSolver
from pyjmpc.solvers.compiled import CompiledSolver
from pyjmpc.solvers.hildreth import HildrethSolver
from pyjmpc.solvers.interior_point import MehrotraSolver, WrightSolver

SOLVER_NAMES = (
    "mehrotra",
    "wright",
    "hildreth",
    "compiled mehrotra",
    "compiled wright",
    "casadi",
)


def create_solver(name: str, **kwargs) -> QPSolver:
    """
    Create a quadratic programming solver by name.

    Parameters
    ----------
    name : str
        One of ``SOLVER_NAMES``. ``"casadi:<plugin>"`` selects a CasADi plugin.
    **kwargs
        Options of :class:`QPSolver`.

    Returns
    -------
    :class:`QPSolver`
        The solver.
    """
    key, _, plugin = name.lower().partition(":")
    if key == "mehrotra":
        return MehrotraSolver(**kwargs)
    if key == "wright":
        return WrightSolver(**kwargs)
    if key == "hildreth":
        return HildrethSolver(**kwargs)
    if key.startswith("compiled"):
        return CompiledSolver(
            key.removeprefix("compiled").strip() or "mehrotra", **kwargs
        )
    if key == "casadi":
        return CasadiSolver(plugin or "qpoases", **kwargs)
    raise OptionError(f"Unknown solver {name!r}, choose from {', '.join(SOLVER_NAMES)}")


__all__ = [
    "SOLVER_NAMES",
    "CasadiSolver",
    "CompiledSolver",
    "ExitFlag",
    "HildrethSolver",
    "MehrotraSolver",
    "QPSolution",
    "QPSolver",
    "WrightSolver",
    "create_solver",
    "kkt_residuals",
]
