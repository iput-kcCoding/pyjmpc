from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from pyjmpc import (
    Constraints,
    ControllerOptions,
    ModelPredictiveController,
    Simulation,
    StateSpace,
)
from pyjmpc.controller.prediction import build_prediction
from pyjmpc.examples import linear
from pyjmpc.exceptions import OptionError


@pytest.fixture
def model():
    return StateSpace([[0, 1], [-2, -0.5]], [[0], [1]], [[1, 0]]).to_discrete(0.2)


def test_prediction_matches_simulation(model):
    controller = ModelPredictiveController(model, 10, 4, [1], [1])
    Aa, Ba, Ca = controller.A_model, controller.Bu_model, np.eye(1, 3, 2)
    rng = np.random.default_rng(0)
    x0, moves = rng.standard_normal(Aa.shape[0]), rng.standard_normal(4)
    x, expected = x0, []
    for k in range(10):
        x = Aa @ x + Ba @ [moves[k] if k < 4 else 0.0]
        expected.append(Ca @ x)
    prediction = build_prediction(
        model.augment(), 10, [0, 1, 2, 3], np.array([0]), np.array([], int)
    )
    F, Phi = prediction.F, prediction.Phi
    np.testing.assert_allclose(F @ x0 + Phi @ moves, np.ravel(expected), atol=1e-12)


def test_long_horizon_approaches_the_lqr(model):
    controller = ModelPredictiveController(
        model, 300, 60, [0.5], [2.0], options=ControllerOptions(scale=False)
    )
    A, B, C = model.A, model.B, model.C
    Aa = np.block([[A, np.zeros((2, 1))], [C @ A, np.eye(1)]])
    Ba, Ca = np.vstack([B, C @ B]), np.array([[0.0, 0, 1]])
    # The weights of jMPC are squared in the cost
    Q, R = 4.0 * Ca.T @ Ca, np.array([[0.25]])
    P = solve_discrete_are(Aa, Ba, Q, R)
    gain = np.linalg.solve(R + Ba.T @ P @ Ba, Ba.T @ P @ Aa)
    action = controller.step([0.0], [1.0])
    np.testing.assert_allclose(action.du, gain[:, 2] * 1.0, rtol=1e-6)


def test_no_offset_after_a_load_step(model):
    controller = ModelPredictiveController(
        model, 20, 5, [0.2], [1], estimator_gain=model.kalman_gain()
    )
    load = np.full((300, 1), 0.7)
    result = Simulation(controller, model, 300, [1.0], input_disturbance=load).solve()
    np.testing.assert_allclose(result.plant_output[-1], 1, atol=1e-6)


def test_limits_hold(model):
    limits = Constraints(inputs=[[-1, 2.1, 0.3]], outputs=[[-1, 1.02]])
    controller = ModelPredictiveController(model, 20, 8, [0.1], [1], limits)
    result = Simulation(controller, model, 100, [1.0]).solve()
    assert result.u.max() <= 2.1 + 1e-6
    assert np.abs(np.diff(result.u[:, 0])).max() <= 0.3 + 1e-6
    assert result.plant_output.max() <= 1.02 + 1e-5


def test_soft_limit_gives_way_when_a_hard_one_cannot_hold(model):
    limits = Constraints(
        inputs=[[-0.5, 3, 0.05]], outputs=[[-1, 0.2]], soft_weights=[100]
    )
    controller = ModelPredictiveController(
        model.with_initial_state([1.0, 0]), 10, 4, [0.1], [1], limits
    )
    result = Simulation(controller, model.with_initial_state([1.0, 0]), 60, [0.1]).solve()
    assert (result.status >= 0).all()
    assert result.plant_output.max() > 0.2


def test_look_ahead_acts_before_the_step():
    outputs = []
    for look_ahead in (False, True):
        result = linear.helicopter(look_ahead).solve()
        outputs.append(result.plant_output[98, 1])
    assert abs(outputs[0]) < 1e-3
    assert outputs[1] > 0.05


@pytest.mark.parametrize("scale", [True, False])
def test_scaling_does_not_change_the_result(model, scale):
    limits = Constraints(inputs=[[-1, 2.1, 0.3]])
    controller = ModelPredictiveController(
        model,
        20,
        8,
        [0.1],
        [1],
        limits,
        options=ControllerOptions(scale=scale, tolerance=1e-10),
    )
    result = Simulation(controller, model, 50, [1.0]).solve()
    reference = controller.with_changes(options=ControllerOptions(tolerance=1e-10))
    expected = Simulation(reference, model, 50, [1.0]).solve()
    np.testing.assert_allclose(result.u, expected.u, atol=1e-4)


def test_wrong_use(model):
    with pytest.raises(OptionError, match="control horizon"):
        ModelPredictiveController(model, 5, 6, [1], [1])
    with pytest.raises(OptionError, match="weights"):
        ModelPredictiveController(model, 5, 2, [1, 1], [1])
    with pytest.raises(OptionError, match="below its upper"):
        limits = Constraints(inputs=[[1, -1, 1]])
        ModelPredictiveController(model, 5, 2, [1], [1], limits)
    controller = ModelPredictiveController(model, 5, 2, [1], [1])
    with pytest.raises(OptionError, match="Expected 1 measurements"):
        controller.step([0, 0], [1])


def test_result_access(model):
    controller = ModelPredictiveController(model, 5, 2, [1], [1])
    result = Simulation(controller, model, 5, [1.0]).solve()
    assert result["Time [s]"].shape == (6,)
    with pytest.raises(KeyError, match="Available"):
        result["Voltage [V]"]


def test_poles_describe_the_simulation(model):
    controller = ModelPredictiveController(
        model, 20, 5, [0.2], [1], estimator_gain=model.kalman_gain()
    )
    slowest = np.abs(controller.closed_loop_poles()).max()
    assert slowest < 1
    result = Simulation(controller, model, 120, [1.0]).solve()
    error = np.abs(result.plant_output[:, 0] - 1)
    # The error decays at least as fast as the slowest pole says
    assert error[100] < 10 * slowest**80 * error[20] + 1e-12


def test_normalised_slacks_do_not_change_the_result():
    a = linear.helicopter()
    options = dataclasses.replace(a.controller.options, tolerance=1e-9)
    normalised = dataclasses.replace(options, normalise_slacks=True)
    inputs = [
        Simulation(a.controller.with_changes(options=o), a.plant, 250, a.setpoint)
        .solve()
        .u
        for o in (options, normalised)
    ]
    np.testing.assert_allclose(*inputs, atol=5e-4)


def test_take_over_changes_the_operating_point_only(model):
    first = ModelPredictiveController(
        model, 20, 5, [0.2], [1], estimator_gain=model.kalman_gain()
    )
    u_op = np.array([0.5])
    x_op = np.linalg.solve(np.eye(2) - model.A, model.B @ u_op)
    second = first.with_changes(model=model.with_operating_point(u_op, x_op))
    expected = first.with_changes()
    for y in (0.0, 0.1, 0.3):
        first.step([y], [1.0])
        expected.step([y], [1.0])
    second.take_over(first)
    for y in (0.5, 0.7):
        a, b = second.step([y], [1.0]), expected.step([y], [1.0])
        np.testing.assert_allclose(a.u, b.u, atol=1e-10)
