from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from pyjmpc.exceptions import OptionError


@dataclass
class ControllerOptions:
    """
    Options of :class:`ModelPredictiveController` (``jMPCset`` in jMPC).

    Parameters
    ----------
    look_ahead : bool, optional
        Use the future setpoint within the prediction horizon. Default False.
    scale : bool, optional
        Scale the quadratic programme. Default True.
    scale_factor : float, optional
        Largest element of the scaled Hessian and constraint matrix.
    normalise_slacks : bool, optional
        Solve for the slack variables times the root of their weights. The solution stays
        the same, but the condition number of the Hessian no longer grows with the
        weights. jMPC has no such option. Default False.
    single_precision : bool, optional
        Compute in ``float32``, like a controller on a small processor.
    initial_input : array_like, optional
        Inputs before the first sample, measured disturbances included. Default zero.
    solver : str, optional
        Name understood by :func:`pyjmpc.solvers.create_solver`.
    tolerance : float, optional
        Solver tolerance. Default 1e-6, or 1e-4 in single precision.
    max_iterations : int, optional
        Iteration limit of the solver.
    warm_start : bool, optional
        Start each problem from the previous solution. Default True.
    time_unit : str, optional
        Unit of the sample time, for labels only. Default ``"s"``.
    input_names, input_units, output_names, output_units : sequence of str, optional
        Labels for results and plots.
    """

    look_ahead: bool = False
    scale: bool = True
    scale_factor: float = 1.0
    normalise_slacks: bool = False
    single_precision: bool = False
    initial_input: ArrayLike | None = None
    solver: str = "mehrotra"
    tolerance: float | None = None
    max_iterations: int = 30
    warm_start: bool = True
    time_unit: str = "s"
    input_names: Sequence[str] = field(default_factory=tuple)
    input_units: Sequence[str] = field(default_factory=tuple)
    output_names: Sequence[str] = field(default_factory=tuple)
    output_units: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self):
        if self.scale_factor <= 0:
            raise OptionError("scale_factor must be positive")
        if self.max_iterations < 1:
            raise OptionError("max_iterations must be at least 1")

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float32 if self.single_precision else np.float64)

    def labels(self, n_inputs: int, n_outputs: int) -> tuple[list[str], list[str]]:
        """
        Build labels such as ``"Pitch angle [rad]"``.

        Returns
        -------
        tuple of list of str
            Labels of the inputs and of the outputs.
        """
        return (
            _labels("Input", n_inputs, self.input_names, self.input_units),
            _labels("Output", n_outputs, self.output_names, self.output_units),
        )


def _labels(kind: str, size: int, names: Sequence[str], units: Sequence[str]):
    for values in (names, units):
        if values and len(values) != size:
            raise OptionError(f"{kind} labels: expected {size}, got {len(values)}")
    names = list(names) or [f"{kind} {i + 1}" for i in range(size)]
    if not units:
        return names
    return [f"{n} [{u}]" if u else n for n, u in zip(names, units, strict=True)]
