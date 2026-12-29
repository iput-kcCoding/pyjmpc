from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from pyjmpc.battery.model import OUTPUT_NAMES, OUTPUT_UNITS, ChargingModel
from pyjmpc.battery.parameters import KELVIN
from pyjmpc.controller import (
    Constraints,
    ControlAction,
    ControllerOptions,
    ModelPredictiveController,
)
from pyjmpc.models import StateSpace
from pyjmpc.solvers import ExitFlag


@dataclass
class ChargingSetup:
    """
    Limits and tuning of the fast charging controllers.

    Attributes
    ----------
    sample_time : float
        Sample time [s].
    prediction_horizon : int
        Number of predicted samples.
    control_horizon : int or sequence of int
        Number of moves or length of each block.
    current_limit, current_step : float
        Largest current [A] and its largest change in one sample [A].
    voltage_limit : float
        Largest cell voltage [V].
    temperature_limit : float
        Largest cell temperature [K].
    current_weight, step_weight : float
        Weights of the distance to the largest current and of the current changes.
    voltage_slack_weight, temperature_slack_weight : float
        Weights of a violation of the voltage and of the temperature limit.
    """

    sample_time: float = 5.0
    prediction_horizon: int = 30
    control_horizon: int | Sequence[int] = field(
        default_factory=lambda: [1, 1, 2, 4, 8, 14]
    )
    current_limit: float = 7.73
    current_step: float = 2.0
    voltage_limit: float = 4.2
    temperature_limit: float = 45.0 + KELVIN
    current_weight: float = 1.0
    step_weight: float = 1.0
    voltage_slack_weight: float = 1e5
    temperature_slack_weight: float = 1e3


def linear_model(model: ChargingModel, soc: float, setup: ChargingSetup) -> StateSpace:
    """
    Linearise the cell during charging.

    Parameters
    ----------
    model : :class:`ChargingModel`
        The cell.
    soc : float
        State of charge of the operating point.
    setup : :class:`ChargingSetup`
        Supplies the sample time.

    Returns
    -------
    :class:`StateSpace`
        Discrete model with its operating point.
    """
    # Representative values. The point is no equilibrium, which the incremental model
    # tolerates: the drift enters as a slowly changing state increment
    current, temperature = 4.0, 308.15
    _, _, r_1, r_2, _, _ = model.lookup()(soc)
    x_op = np.array([soc, r_1 * current, r_2 * current, temperature, current])
    plant = model.plant(soc)
    return plant.linearise([current], x_op).to_discrete(setup.sample_time)


def charging_controller(
    model: ChargingModel,
    soc: float = 0.5,
    setup: ChargingSetup | None = None,
    initial_soc: float = 0.1,
    **options,
) -> ModelPredictiveController:
    """
    Build a linear controller that charges as fast as the limits allow.

    The current follows its upper limit as a setpoint. Voltage and temperature have soft
    limits and no setpoint.

    Parameters
    ----------
    model : :class:`ChargingModel`
        The cell as known to the controller.
    soc : float, optional
        State of charge at which the model is linearised.
    setup : :class:`ChargingSetup`, optional
        Limits and tuning.
    initial_soc : float, optional
        State of charge at the start.
    **options
        Passed on to :class:`ControllerOptions`. The defaults differ from it: the solver
        is ``"wright"`` and the slack variables are normalised.
    """
    options = {"solver": "wright", "normalise_slacks": True} | options
    setup = setup or ChargingSetup()
    linear = linear_model(model, soc, setup)
    x0 = model.initial_state(initial_soc)
    voltage = model.lookup()(initial_soc)[0]
    # Start the linear model at the voltage of the cell. The estimator would otherwise
    # take the linearisation error for a fast voltage change
    error = voltage - linear.y_op[1] - linear.C[1] @ (x0 - linear.x_op)
    x0[0] += error / linear.C[1, 0]
    linear = linear.with_initial_state(x0)
    Q = np.diag([1e-8, 1e-6, 1e-6, 1e-4, 1e-2])
    R = np.diag([1e-2, 1e-6, 1e-2])
    return ModelPredictiveController(
        linear,
        setup.prediction_horizon,
        setup.control_horizon,
        input_weights=[setup.step_weight],
        output_weights=[setup.current_weight, 0, 0],
        constraints=Constraints(
            inputs=[[0, setup.current_limit, setup.current_step]],
            outputs=[
                [-np.inf, np.inf],
                [-np.inf, setup.voltage_limit],
                [-np.inf, setup.temperature_limit],
            ],
            soft_weights=[
                np.inf,
                setup.voltage_slack_weight,
                setup.temperature_slack_weight,
            ],
        ),
        estimator_gain=linear.kalman_gain(Q, R),
        options=ControllerOptions(
            input_names=["Current command"],
            input_units=["A"],
            output_names=OUTPUT_NAMES,
            output_units=OUTPUT_UNITS,
            **options,
        ),
    )


class ConstantCurrentConstantVoltage:
    """
    The usual charger, for comparison.

    The current is constant until the voltage limit is reached. An integral controller
    then holds the voltage. The class has the interface that :class:`Simulation` expects.

    Parameters
    ----------
    reference : :class:`ModelPredictiveController`
        Supplies the sample time, the labels and the limits of the simulation.
    current : float
        Current of the first phase [A].
    voltage_limit : float, optional
        Voltage of the second phase [V].
    gain : float, optional
        Change of the current for each volt and sample [A.V-1].
    """

    def __init__(
        self,
        reference: ModelPredictiveController,
        current: float,
        voltage_limit: float = 4.2,
        gain: float = 5.0,
    ):
        self.reference = reference
        self.current, self.voltage_limit, self.gain = current, voltage_limit, gain
        self.reset()

    def reset(self) -> None:
        """Return to the start of the charge."""
        self._u = 0.0
        self.model_output = np.full(self.reference.model.n_outputs, np.nan)
        self.model_state = np.full(self.reference.model.n_states, np.nan)

    def step(self, y, setpoint, disturbance=None) -> ControlAction:
        """Compute the current for the measurements ``y``."""
        old = self._u
        if y[1] < self.voltage_limit and old == 0.0:
            self._u = self.current
        else:
            change = self.gain * (self.voltage_limit - y[1])
            self._u = float(np.clip(old + change, 0.0, self.current))
        u = np.array([self._u])
        return ControlAction(u, u - old, ExitFlag.UNCONSTRAINED, 0, 0.0)


class ScheduledController:
    """
    Bank of linear controllers, selected by the state of charge.

    Parameters
    ----------
    model : :class:`ChargingModel`
        The cell as known to the controller. It also supplies the state of charge, by
        counting the measured charge.
    grid : sequence of float
        State of charge at which each model is linearised.
    initial_soc : float
        State of charge at the start.
    setup : :class:`ChargingSetup`, optional
        Limits and tuning.
    """

    def __init__(
        self,
        model: ChargingModel,
        grid: Sequence[float],
        initial_soc: float,
        setup: ChargingSetup | None = None,
    ):
        self.grid = np.asarray(grid, dtype=float)
        self.bank = [
            charging_controller(model, soc, setup, initial_soc) for soc in self.grid
        ]
        self.initial_soc = initial_soc
        capacity = 3600 * model.parameters["Cell capacity [A.h]"]
        self._soc_per_ampere = self.bank[0].sample_time / capacity
        self.reset()

    def _index(self) -> int:
        return int(np.argmin(np.abs(self.grid - self.soc)))

    def reset(self) -> None:
        """Return to the start of the charge."""
        self.soc = self.initial_soc
        for controller in self.bank:
            controller.reset()
        self.active = self.bank[self._index()]

    def step(self, y, setpoint, disturbance=None) -> ControlAction:
        """Compute the current for the measurements ``y``."""
        self.soc += self._soc_per_ampere * y[0]
        chosen = self.bank[self._index()]
        if chosen is not self.active:
            chosen.take_over(self.active)
            self.active = chosen
        return self.active.step(y, setpoint, disturbance)

    @property
    def model_output(self) -> np.ndarray:
        return self.active.model_output

    @property
    def model_state(self) -> np.ndarray:
        return self.active.model_state
