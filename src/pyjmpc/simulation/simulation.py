from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from pyjmpc.controller import ControlAction, ModelPredictiveController
from pyjmpc.exceptions import ModelError, OptionError
from pyjmpc.models import NonlinearModel, StateSpace
from pyjmpc.simulation.result import SimulationResult


class ControllerLike(Protocol):
    """Anything that can replace the controller in the loop."""

    def reset(self) -> None: ...

    def step(self, y, setpoint, disturbance=None) -> ControlAction: ...


class Simulation:
    """
    Closed loop of a controller and a plant (``jSIM`` in jMPC).

    Parameters
    ----------
    controller : :class:`ModelPredictiveController`
        The controller.
    plant : :class:`StateSpace` or :class:`NonlinearModel`
        The plant. Its outputs are the measured outputs of the controller model.
    n_samples : int
        Length of the simulation in samples.
    setpoint : array_like
        One column per controlled output. A single row is used for all samples; a table
        that is too short is continued with its last row.
    input_disturbance : array_like, optional
        Unmeasured disturbance that is added to all plant inputs.
    measured_disturbance : array_like, optional
        Absolute values of the measured disturbances. Default is the operating point.
    output_disturbance : array_like, optional
        Disturbance or noise that is added to the plant outputs.
    """

    def __init__(
        self,
        controller: ModelPredictiveController,
        plant: StateSpace | NonlinearModel,
        n_samples: int,
        setpoint: ArrayLike,
        input_disturbance: ArrayLike | None = None,
        measured_disturbance: ArrayLike | None = None,
        output_disturbance: ArrayLike | None = None,
    ):
        model = controller.model
        self.controller, self.plant = controller, plant
        self.n_samples = int(n_samples)
        if self.n_samples < 1:
            raise OptionError("Simulate at least one sample")
        if isinstance(plant, StateSpace):
            if not plant.is_discrete or not np.isclose(
                plant.sample_time, controller.sample_time
            ):
                raise ModelError("The plant must have the sample time of the controller")
            if plant.n_inputs != model.n_inputs:
                raise ModelError("Plant and model have a different number of inputs")
        initial = self._plant_output(plant.x0, controller.u0)
        n_measured = model.measured_outputs.size
        if initial.size != n_measured:
            raise ModelError(
                f"The plant has {initial.size} outputs, the controller expects "
                f"{n_measured} measurements"
            )
        horizon = controller.prediction_horizon if controller.options.look_ahead else 1
        n_controlled = controller.controlled_outputs.size
        T = self.n_samples
        self.setpoint = _table(setpoint, T + horizon, n_controlled, "Setpoint")
        self.input_disturbance = _table(
            0 if input_disturbance is None else input_disturbance,
            T,
            model.n_inputs,
            "Input disturbance",
        )
        d_op = model.u_op[model.measured_disturbances]
        self.measured_disturbance = _table(
            d_op if measured_disturbance is None else measured_disturbance,
            T,
            d_op.size,
            "Measured disturbance",
        )
        self.output_disturbance = _table(
            0 if output_disturbance is None else output_disturbance,
            T,
            n_measured,
            "Output disturbance",
        )

    def _plant_output(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        if isinstance(self.plant, StateSpace):
            return self.plant.C @ x
        return self.plant.output(x, u)

    def _plant_step(self, x: np.ndarray, u: np.ndarray):
        if isinstance(self.plant, StateSpace):
            return self.plant.step(x, u)
        return self.plant.step(x, u, self.controller.sample_time)

    def solve(
        self, mode: str = "python", controller: ControllerLike | None = None
    ) -> SimulationResult:
        """
        Run the closed loop.

        Parameters
        ----------
        mode : str, optional
            ``"python"`` runs the Python controller, ``"compiled"`` generates C code for
            it, compiles the code and runs that (the MEX mode of jMPC).
        controller : object, optional
            Replacement with the methods ``reset`` and ``step``, for example a
            processor in the loop.

        Returns
        -------
        :class:`SimulationResult`
            The trajectories.
        """
        reference = self.controller
        if controller is None:
            if mode == "python":
                controller = reference
            elif mode == "compiled":
                from pyjmpc.codegen import CompiledController

                controller = CompiledController(reference)
            else:
                raise OptionError("mode must be 'python' or 'compiled'")
        else:
            mode = type(controller).__name__
        controller.reset()
        model, T = reference.model, self.n_samples
        manipulated, measured_d = model.manipulated_inputs, model.measured_disturbances
        look_ahead = reference.options.look_ahead
        Np = reference.prediction_horizon
        x = self.plant.x0
        y = self._plant_output(x, reference.u0)
        u_first = np.empty(model.n_inputs)
        u_first[manipulated] = reference.u0 + model.u_op[manipulated]
        u_first[measured_d] = model.u_op[measured_d]
        log = {
            "u": [u_first],
            "du": [np.zeros(manipulated.size)],
            "plant_output": [y],
            "plant_state": [x],
            "model_output": [model.C @ model.x0],
            "model_state": [model.x0],
            "status": [0],
            "iterations": [0],
            "solve_time": [0.0],
        }
        for k in range(T):
            r = self.setpoint[k : k + Np] if look_ahead else self.setpoint[k]
            d = self.measured_disturbance[k]
            action = controller.step(y, r, d)
            u = np.empty(model.n_inputs)
            u[manipulated], u[measured_d] = action.u, d
            x, y = self._plant_step(x, u + self.input_disturbance[k])
            y = y + self.output_disturbance[k]
            log["u"].append(u)
            log["du"].append(action.du)
            log["plant_output"].append(y)
            log["plant_state"].append(x)
            log["model_output"].append(controller.model_output)
            log["model_state"].append(controller.model_state)
            log["status"].append(int(action.status))
            log["iterations"].append(action.iterations)
            log["solve_time"].append(action.solve_time)
        return SimulationResult(
            time=np.arange(T + 1) * reference.sample_time,
            setpoint=self.setpoint[: T + 1],
            mode=mode,
            time_unit=reference.options.time_unit,
            input_labels=reference.input_labels,
            output_labels=reference.output_labels,
            measured_outputs=model.measured_outputs,
            controlled_outputs=reference.controlled_outputs,
            **{name: np.array(values) for name, values in log.items()},
        )


def _table(value: ArrayLike, rows: int, columns: int, name: str) -> np.ndarray:
    """Expand a scalar, a row or a short table to the requested size."""
    table = np.asarray(value, dtype=float)
    if table.ndim == 0:
        return np.full((rows, columns), float(table))
    if table.ndim == 1:
        # A vector is one row, unless there is only one column
        table = table[:, None] if columns == 1 else table[None, :]
    if table.shape[1] != columns:
        raise OptionError(f"{name}: expected {columns} columns, got {table.shape[1]}")
    if len(table) >= rows:
        return table[:rows].copy()
    return np.vstack([table, np.tile(table[-1], (rows - len(table), 1))])
