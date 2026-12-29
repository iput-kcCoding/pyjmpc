"""The examples of jMPC with a nonlinear plant (``Nonlinear_Examples.m``)."""

from __future__ import annotations

import numpy as np

from pyjmpc.controller import Constraints, ControllerOptions, ModelPredictiveController
from pyjmpc.examples import plants
from pyjmpc.examples.linear import (
    HELICOPTER_LABELS,
    INF,
    TANK_LABELS,
    helicopter_setpoint,
    tank_setpoint,
)
from pyjmpc.simulation import Simulation


def helicopter() -> Simulation:
    """Helicopter with a heavy penalty on the pitch limit."""
    plant, hover = plants.helicopter()
    model = plant.linearise(hover, np.zeros(6)).to_discrete(0.2)
    controller = ModelPredictiveController(
        model,
        prediction_horizon=15,
        control_horizon=10,
        input_weights=[1, 1],
        output_weights=[5, 5, 0],
        constraints=Constraints(
            outputs=[[-0.48, 0.48], [-np.pi, np.pi], [-1.05, 1.05]],
            soft_weights=[INF, INF, 1e3],
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(**HELICOPTER_LABELS),
    )
    return Simulation(controller, plant, 250, helicopter_setpoint())


def quadruple_tank() -> Simulation:
    """Four tanks, linearised at the levels that 7 V on both pumps maintain."""
    plant = plants.tanks()
    model = plant.linearise([7, 7]).to_discrete(3.0)
    empty = plant.with_initial_state(np.zeros(4))
    controller = ModelPredictiveController(
        model.with_initial_state(np.zeros(4)),
        prediction_horizon=40,
        control_horizon=10,
        input_weights=[8, 8],
        output_weights=[10, 10, 0, 0],
        constraints=Constraints(
            inputs=[[0, 12, INF], [0, 12, INF]],
            outputs=[[0, 25], [0, 25], [0, 10], [0, 10]],
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(**TANK_LABELS),
    )
    return Simulation(controller, empty, 250, tank_setpoint())


def inverted_pendulum() -> Simulation:
    """Pendulum on a cart, linearised at its unstable upright position."""
    plant = plants.pendulum()
    model = plant.linearise([0], np.zeros(4)).to_discrete(0.05)
    setpoint = np.ones(400)
    setpoint[124:250] = -1
    setpoint[375:] = -1
    controller = ModelPredictiveController(
        model,
        prediction_horizon=40,
        control_horizon=10,
        input_weights=[2],
        output_weights=[1.5, 0],
        constraints=Constraints(
            inputs=[[-10, 10, 2]], outputs=[[-2, 2], [-np.pi / 4, np.pi / 4]]
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(
            input_names=["Cart force"],
            input_units=["N"],
            output_names=["Cart position", "Pendulum angle"],
            output_units=["m", "rad"],
        ),
    )
    return Simulation(controller, plant, 400, setpoint)


def stirred_tank_reactor(rate_limit: float = INF) -> Simulation:
    """
    Exothermic reactor with two measured disturbances.

    Parameters
    ----------
    rate_limit : float, optional
        Largest change of the jacket temperature in one sample [K]. The case study in
        the jMPC documentation uses 20.
    """
    plant, u_op, x_op = plants.reactor()
    model = (
        plant.linearise(u_op, x_op)
        .to_discrete(0.05)
        .with_measured_disturbances([0, 1])
        .with_initial_state(x_op)
    )
    setpoint = np.full(350, x_op[1])
    setpoint[49:] += 25
    setpoint[199:] -= 50
    disturbance = np.tile(u_op[:2], (350, 1))
    disturbance[129:140, 0] += 0.1
    disturbance[219:260, 1] -= np.linspace(0, 20, 41)
    disturbance[260:, 1] -= 20
    controller = ModelPredictiveController(
        model,
        prediction_horizon=30,
        control_horizon=[10, 10, 10],
        input_weights=[1],
        output_weights=[0, 5],
        constraints=Constraints(
            inputs=[[278.15, 450, rate_limit]], outputs=[[0, 3], [278.15, 450]]
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(
            initial_input=u_op,
            time_unit="min",
            input_names=["Feed concentration", "Feed temperature", "Jacket temperature"],
            input_units=["mol.m-3", "K", "K"],
            output_names=["Concentration", "Reactor temperature"],
            output_units=["mol.m-3", "K"],
        ),
    )
    return Simulation(controller, plant, 350, setpoint, measured_disturbance=disturbance)


def distillation_column(soft: bool = True) -> Simulation:
    """
    Binary column with 32 states and two measured disturbances.

    Parameters
    ----------
    soft : bool, optional
        Make the limits of the feed tray soft, as in the script example of jMPC. The case
        study in its documentation keeps them hard.
    """
    plant, u_op, x_op = plants.column()
    model = (
        plant.linearise(u_op, x_op)
        .to_discrete(1.0)
        .with_measured_disturbances([0, 1])
        .with_initial_state(x_op)
    )
    setpoint = np.full(200, x_op[0])
    setpoint[9:] += 0.02
    disturbance = np.tile(u_op[:2], (200, 1))
    disturbance[59:, 1] += 0.01
    disturbance[139:, 0] += 1
    controller = ModelPredictiveController(
        model,
        prediction_horizon=25,
        control_horizon=10,
        input_weights=[1],
        output_weights=[10, 0, 0],
        constraints=Constraints(
            inputs=[[0, 10, 1]],
            outputs=[[0.92, 1], [0.48, 0.52], [0, 0.1]],
            soft_weights=[INF, 15, INF] if soft else None,
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(
            initial_input=u_op,
            time_unit="min",
            input_names=["Feed flow rate", "Feed mole fraction", "Reflux ratio"],
            input_units=["mol.min-1", "", ""],
            output_names=[
                "Reflux drum mole fraction",
                "Feed tray mole fraction",
                "Reboiler mole fraction",
            ],
        ),
    )
    return Simulation(controller, plant, 200, setpoint, measured_disturbance=disturbance)
