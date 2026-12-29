"""The code generation examples of jMPC, including the laboratory helicopter."""

from __future__ import annotations

import numpy as np

from pyjmpc.controller import Constraints, ControllerOptions, ModelPredictiveController
from pyjmpc.examples import plants
from pyjmpc.examples.linear import INF
from pyjmpc.simulation import Simulation


def laboratory_helicopter(single_precision: bool = True) -> Simulation:
    """
    Helicopter controller that jMPC runs on a 32 bit microcontroller.

    Parameters
    ----------
    single_precision : bool, optional
        Compute in single precision, as on the microcontroller.
    """
    plant, linear = plants.quanser_helicopter()
    model = linear.to_discrete(0.03)
    setpoint = np.zeros((1200, 2))
    setpoint[49:, 0] = 0.2618
    setpoint[299:, 1] = 1.5472
    setpoint[799:, 1] = -1.0472
    pitch = np.radians(30)
    Q = np.diag([2, 2, 2, 1, 1, 0.1])
    controller = ModelPredictiveController(
        model,
        prediction_horizon=80,
        control_horizon=[5, 5],
        input_weights=[1, 1],
        output_weights=[12, 0, 5],
        constraints=Constraints(
            inputs=[[-20, 20, INF], [-20, 20, INF]],
            outputs=[[-INF, INF], [-pitch, pitch], [-INF, INF]],
            soft_weights=[INF, 1000, INF],
        ),
        estimator_gain=model.kalman_gain(Q, 0.1 * np.eye(3)),
        options=ControllerOptions(
            single_precision=single_precision,
            tolerance=1e-4,
            initial_input=model.u_op,
            input_names=["Motor 1 voltage", "Motor 2 voltage"],
            input_units=["V", "V"],
            output_names=["Elevation angle", "Pitch angle", "Rotation angle"],
            output_units=["rad", "rad", "rad"],
        ),
    )
    return Simulation(controller, plant, 1200, setpoint)
