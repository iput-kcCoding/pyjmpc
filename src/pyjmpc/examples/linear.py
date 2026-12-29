"""The linear script examples of jMPC (``Linear_Examples.m``)."""

from __future__ import annotations

import numpy as np

from pyjmpc.controller import Constraints, ControllerOptions, ModelPredictiveController
from pyjmpc.models import StateSpace, TransferFunction
from pyjmpc.simulation import Simulation

INF = np.inf


def oscillatory_siso(solver: str = "mehrotra", **options) -> Simulation:
    """Lightly damped second order system with a limit on the input change."""
    model = TransferFunction([2], [0.7, 0.2, 1]).to_discrete(sample_time=0.1)
    setpoint = np.ones(200)
    setpoint[74:150] = 0.5
    controller = ModelPredictiveController(
        model,
        prediction_horizon=8,
        control_horizon=[4, 2, 2],
        input_weights=[0.5],
        output_weights=[0.5],
        constraints=Constraints(inputs=[[-INF, INF, 0.2]], outputs=[[-INF, 2]]),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(solver=solver, **options),
    )
    return Simulation(controller, model, 200, setpoint)


def rossiter_mimo() -> Simulation:
    """Two by two system with soft constraints and a wrong initial model state."""
    A = [[0.6, -0.4, 0.2], [1.0, 0.4, 0.4], [0.8, 1.0, 0.4]]
    B = np.array([[0.4, 0.3], [0, -1], [0, 0.1]]) / 2
    C = [[1.0, -2.2, 1.12], [0, 1, 1]]
    plant = StateSpace(A, B, C).to_discrete(sample_time=0.5)
    model = plant.with_initial_state([0.1, 0, 0.1])
    setpoint = np.ones((100, 2))
    setpoint[39:, 0] = 1.5
    setpoint[69:, 1] = 0.5
    controller = ModelPredictiveController(
        model,
        prediction_horizon=10,
        control_horizon=5,
        input_weights=[1, 1],
        output_weights=[1, 1],
        constraints=Constraints(
            outputs=[[-INF, 1.6], [-INF, 1.6]], soft_weights=[1e3, 1e3]
        ),
        estimator_gain=model.kalman_gain(),
    )
    return Simulation(controller, plant, 100, setpoint)


def cessna() -> Simulation:
    """Aircraft with one input and three outputs, all of them limited."""
    A = [
        [-1.2822, 0, 0.98, 0],
        [0, 0, 1, 0],
        [-5.4293, 0, -1.8366, 0],
        [-128.2, 128.2, 0, 0],
    ]
    B = [[-0.3], [0], [-17], [0]]
    C = [[0, 1, 0, 0], [0, 0, 0, 1], [-128.2, 128.2, 0, 0]]
    model = StateSpace(A, B, C).to_discrete(sample_time=0.5)
    controller = ModelPredictiveController(
        model,
        prediction_horizon=10,
        control_horizon=3,
        input_weights=[1],
        output_weights=[1, 1, 1],
        constraints=Constraints(
            inputs=[[-0.2618, 0.2618, 0.5236]],
            outputs=[[-0.35, 0.35], [-INF, INF], [-INF, 30]],
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(
            input_names=["Elevator angle"],
            input_units=["rad"],
            output_names=["Pitch", "Altitude", "Altitude rate"],
            output_units=["rad", "m", "m.s-1"],
        ),
    )
    return Simulation(controller, model, 40, [0, 400, 0])


def helicopter_setpoint() -> np.ndarray:
    """Elevation and rotation steps of the helicopter examples [rad]."""
    setpoint = np.zeros((250, 2))
    setpoint[:, 0] = 20
    setpoint[49:100, 0] = -20
    setpoint[100:150, 0] = 5
    setpoint[150:200, 0] = -15
    setpoint[99:160, 1] = 100
    setpoint[160:, 1] = -100
    return np.radians(setpoint)


HELICOPTER_LABELS = {
    "input_names": ["Motor 1 voltage", "Motor 2 voltage"],
    "input_units": ["V", "V"],
    "output_names": ["Elevation angle", "Rotation angle", "Pitch angle"],
    "output_units": ["rad", "rad", "rad"],
}


def helicopter(look_ahead: bool = True) -> Simulation:
    """Helicopter with a limited but uncontrolled pitch angle and look ahead."""
    A = np.zeros((6, 6))
    A[0, 1] = A[2, 3] = A[4, 5] = 1
    A[3, 4] = -0.3626
    B = [[0, 0], [0.3626, 0.3626], [0, 0], [0, 0], [0, 0], [2.431, -2.431]]
    C = np.zeros((3, 6))
    C[0, 0] = C[1, 2] = C[2, 4] = 1
    model = StateSpace(A, B, C).to_discrete(sample_time=0.2)
    controller = ModelPredictiveController(
        model,
        prediction_horizon=15,
        control_horizon=10,
        input_weights=[1, 1],
        output_weights=[5, 5, 0],
        constraints=Constraints(
            outputs=[[-0.48, 0.48], [-np.pi, np.pi], [-1.05, 1.05]],
            soft_weights=[INF, INF, 5],
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(look_ahead=look_ahead, **HELICOPTER_LABELS),
    )
    return Simulation(controller, model, 250, helicopter_setpoint())


def wood_berry() -> Simulation:
    """Distillation column given as transfer functions with dead time."""
    system = TransferFunction(
        [[[12.8], [-18.9]], [[6.6], [-19.4]]],
        [[[16.7, 1], [21, 1]], [[10.9, 1], [14.4, 1]]],
        delay=[[1, 3], [7, 3]],
    )
    model = system.to_discrete(sample_time=1.0)
    controller = ModelPredictiveController(
        model,
        prediction_horizon=12,
        control_horizon=5,
        input_weights=[5, 5],
        output_weights=[1, 1],
        constraints=Constraints(outputs=[[0, 1.01], [0, 0.55]]),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(
            time_unit="min",
            input_names=["Reflux flow rate", "Steam flow rate"],
            output_names=["Distillate methanol", "Bottoms methanol"],
        ),
    )
    return Simulation(controller, model, 30, [1, 0.5])


TANK_LABELS = {
    "input_names": ["Pump 1 voltage", "Pump 2 voltage"],
    "input_units": ["V", "V"],
    "output_names": [
        "Level 1 (bottom left)",
        "Level 2 (bottom right)",
        "Level 3 (top left)",
        "Level 4 (top right)",
    ],
    "output_units": ["cm", "cm", "cm", "cm"],
}


def tank_setpoint() -> np.ndarray:
    """Level steps of the tank examples [cm]."""
    setpoint = np.full((250, 2), 15.0)
    setpoint[99:] = 20
    setpoint[199:, 1] = 15
    return setpoint


def quadruple_tank() -> Simulation:
    """Linearised model with an operating point and two unmeasured levels."""
    A = [
        [0.8217, 0, 0.2381, 0],
        [0, 0.8213, 0, 0.2399],
        [0, 0, 0.7365, 0],
        [0, 0, 0, 0.7344],
    ]
    B = [[0.2749, 0.0704], [0.0703, 0.2773], [0, 0.4680], [0.4631, 0]]
    plant = StateSpace(A, B, np.eye(2, 4), sample_time=3)
    model = StateSpace(
        A,
        B,
        np.eye(4),
        sample_time=3,
        u_op=[7, 7],
        x_op=[15.0746, 14.9975, 6.2152, 6.1025],
    ).with_unmeasured_outputs([2, 3])
    controller = ModelPredictiveController(
        model,
        prediction_horizon=10,
        control_horizon=3,
        input_weights=[8, 8],
        output_weights=[10, 10, 0, 0],
        constraints=Constraints(
            inputs=[[0, 12, INF], [0, 12, INF]],
            outputs=[[0, 25], [0, 25], [0, 10], [0, 10]],
        ),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(look_ahead=True, **TANK_LABELS),
    )
    return Simulation(controller, plant, 250, tank_setpoint())


def quadcopter() -> Simulation:
    """Quadrotor with fixed yaw, ten states and a long horizon."""
    axis = np.array(
        [
            [1, 0.025, 0.0031, 0],
            [0, 1, 0.2453, 0],
            [0, 0, 0.7969, 0.0225],
            [0, 0, -1.7976, 0.9767],
        ]
    )
    A, B, C = np.zeros((10, 10)), np.zeros((10, 3)), np.zeros((5, 10))
    A[:4, :4] = A[4:8, 4:8] = axis
    A[8:, 8:] = [[1, 0.025], [0, 1]]
    B[2:4, 0] = B[6:8, 1] = [0.01, 0.9921]
    B[8:, 2] = [-0.00021875, -0.0175]
    C[[0, 1, 2, 3, 4], [0, 2, 4, 6, 8]] = 1
    model = StateSpace(A, B, C, sample_time=0.025)
    setpoint = np.zeros((650, 3))
    setpoint[:, 2] = 1
    setpoint[99:300, 0] = 1
    setpoint[199:400, 1] = -1
    setpoint[499:, 2] = 1.5
    controller = ModelPredictiveController(
        model,
        prediction_horizon=30,
        control_horizon=[5, 5, 20],
        input_weights=[8, 8, 8],
        output_weights=[5, 0, 5, 0, 5],
        constraints=Constraints(inputs=[[-12, 12, INF]] * 3),
        estimator_gain=model.kalman_gain(),
        options=ControllerOptions(
            output_names=["Position x1", "Angle 1", "Position x2", "Angle 2", "Height x3"]
        ),
    )
    return Simulation(controller, model, 650, setpoint)
