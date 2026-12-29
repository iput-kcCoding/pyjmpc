"""Model predictive control in Python, a port of the jMPC Toolbox."""

from __future__ import annotations

from pyjmpc._version import __version__
from pyjmpc.controller import (
    Constraints,
    ControlAction,
    ControllerOptions,
    ModelPredictiveController,
)
from pyjmpc.exceptions import (
    CodeGenerationError,
    ModelError,
    OptionError,
    PyjmpcError,
    SolverError,
)
from pyjmpc.logger import logger, set_logging_level
from pyjmpc.models import NonlinearModel, StateSpace, TransferFunction
from pyjmpc.simulation import Simulation, SimulationResult
from pyjmpc.solvers import ExitFlag, create_solver

__all__ = [
    "CodeGenerationError",
    "Constraints",
    "ControlAction",
    "ControllerOptions",
    "ExitFlag",
    "ModelError",
    "ModelPredictiveController",
    "NonlinearModel",
    "OptionError",
    "PyjmpcError",
    "Simulation",
    "SimulationResult",
    "SolverError",
    "StateSpace",
    "TransferFunction",
    "__version__",
    "create_solver",
    "logger",
    "set_logging_level",
]
