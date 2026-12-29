"""The case studies of the jMPC documentation (``Documentation Examples``)."""

from __future__ import annotations

import numpy as np

from pyjmpc.controller import Constraints, ControllerOptions, ModelPredictiveController
from pyjmpc.examples import nonlinear, plants
from pyjmpc.examples.linear import HELICOPTER_LABELS, INF, TANK_LABELS, tank_setpoint
from pyjmpc.models import StateSpace
from pyjmpc.simulation import Simulation


def tank_controller(with_estimator: bool = True) -> ModelPredictiveController:
    """Controller of the quadruple tank, whose linear model starts at zero levels."""
    linear = plants.tanks().linearise([7, 7], [15.0751, 15.0036, 6.2151, 6.1003])
    # The case study treats the linear model as if its operating point were zero
    model = StateSpace(linear.A, linear.B, linear.C).to_discrete(3.0)
    return ModelPredictiveController(
        model,
        prediction_horizon=10,
        control_horizon=3,
        input_weights=[8, 8],
        output_weights=[10, 10, 0, 0],
        constraints=Constraints(
            inputs=[[0, 12, 6], [0, 12, 6]],
            outputs=[[0, 25], [0, 25], [0, 10], [0, 10]],
        ),
        estimator_gain=model.kalman_gain() if with_estimator else None,
        options=ControllerOptions(**TANK_LABELS),
    )


def quadruple_tank(
    disturbed: bool = False, with_estimator: bool = True, seed: int = 1
) -> Simulation:
    """
    Quadruple tank with and without disturbances.

    Parameters
    ----------
    disturbed : bool, optional
        Add a step of -1 V on pump 1 and measurement noise.
    with_estimator : bool, optional
        Use the Kalman gain.
    seed : int, optional
        Seed of the noise.
    """
    controller = tank_controller(with_estimator)
    if not disturbed:
        return Simulation(controller, controller.model, 250, tank_setpoint())
    load = np.zeros((250, 2))
    load[79:, 0] = -1
    noise = np.random.default_rng(seed).standard_normal((250, 4)) / 30
    return Simulation(
        controller,
        controller.model,
        250,
        tank_setpoint(),
        input_disturbance=load,
        output_disturbance=noise,
    )


def servomechanism(tuned: bool = True) -> Simulation:
    """
    Position servo whose shaft torque is limited but not measured.

    Parameters
    ----------
    tuned : bool, optional
        Use the second set of weights of the case study.
    """
    k0, kT, JM, p, BM, BL, R = 1280.2, 10, 0.5, 20, 0.1, 25, 20
    JL = 50 * JM
    A = [
        [0, 1, 0, 0],
        [-k0 / JL, -BL / JL, k0 / (p * JL), 0],
        [0, 0, 0, 1],
        [k0 / (p * JM), 0, -k0 / (p**2 * JM), -(BM + kT**2 / R) / JM],
    ]
    B = [[0], [0], [0], [kT / (R * JM)]]
    plant = StateSpace(A, B, [[1, 0, 0, 0]]).to_discrete(0.1)
    model = (
        StateSpace(A, B, [[1, 0, 0, 0], [k0, 0, -k0 / p, 0]])
        .to_discrete(0.1)
        .with_unmeasured_outputs([1])
    )
    setpoint = np.ones(300)
    setpoint[:50] = 0
    controller = ModelPredictiveController(
        model,
        prediction_horizon=10,
        control_horizon=2,
        input_weights=[0.05 if tuned else 0.1],
        output_weights=[2 if tuned else 1, 0],
        constraints=Constraints(
            inputs=[[-220, 220, 100]], outputs=[[-INF, INF], [-78.5, 78.5]]
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(
            input_names=["Motor voltage"],
            input_units=["V"],
            output_names=["Load angle", "Shaft torque"],
            output_units=["rad", "N.m"],
        ),
    )
    return Simulation(controller, plant, 300, setpoint)


def helicopter(nonlinear_plant: bool = False) -> Simulation:
    """
    Helicopter whose three outputs all have a setpoint.

    Parameters
    ----------
    nonlinear_plant : bool, optional
        Simulate the nonlinear equations instead of the linear model.
    """
    plant, hover = plants.helicopter()
    model = plant.linearise(hover, np.zeros(6)).to_discrete(0.12)
    if not nonlinear_plant:
        model = StateSpace(model.A, model.B, model.C, sample_time=0.12)
        plant = model
    setpoint = np.zeros((300, 3))
    setpoint[:, 0] = 0.3
    setpoint[124:250, 0] = -0.3
    setpoint[:199, 1] = 2
    controller = ModelPredictiveController(
        model,
        prediction_horizon=30,
        control_horizon=10,
        input_weights=[1, 1],
        output_weights=[10, 10, 1],
        constraints=Constraints(
            inputs=[[-3, 3, INF], [-3, 3, INF]],
            outputs=[[-0.6, 0.6], [-np.pi, np.pi], [-1, 1]],
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(**HELICOPTER_LABELS),
    )
    return Simulation(controller, plant, 300, setpoint)


def stirred_tank_reactor() -> Simulation:
    """Reactor whose jacket temperature changes by at most 20 K per sample."""
    return nonlinear.stirred_tank_reactor(rate_limit=20)


def distillation_column() -> Simulation:
    """Distillation column with hard limits on all outputs."""
    return nonlinear.distillation_column(soft=False)
