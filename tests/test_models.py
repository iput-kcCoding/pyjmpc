from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm, solve_discrete_are
from scipy.signal import cont2discrete, lsim

from pyjmpc.examples import plants
from pyjmpc.exceptions import ModelError
from pyjmpc.models import NonlinearModel, StateSpace, TransferFunction

A = np.array([[0.0, 1], [-2, -0.5]])
B = np.array([[0.0], [1]])
C = np.array([[1.0, 0]])


def test_zero_order_hold():
    model = StateSpace(A, B, C).to_discrete(0.2)
    Ad, Bd, *_ = cont2discrete((A, B, C, np.zeros((1, 1))), 0.2)
    np.testing.assert_allclose(model.A, Ad)
    np.testing.assert_allclose(model.B, Bd)


def test_discretisation_can_be_undone():
    model = StateSpace(A, B, C).to_discrete(0.2)
    back = model.to_continuous()
    np.testing.assert_allclose(back.A, A, atol=1e-12)
    np.testing.assert_allclose(back.B, B, atol=1e-12)
    np.testing.assert_allclose(model.resample(0.1).A, expm(0.1 * A), atol=1e-12)


def test_computational_delay_is_exact():
    Ts, delay = 0.2, 0.05
    model = StateSpace(A, B, C).to_discrete(Ts, computational_delay=delay)
    u = np.random.default_rng(0).standard_normal((30, 1))
    y = (
        model.simulate(u)[0]
        if isinstance(model.simulate(u), tuple)
        else model.simulate(u)
    )
    time = np.arange(30 * 40) * Ts / 40
    held = u[np.maximum(((time - delay) // Ts + 1e-9).astype(int), 0), 0]
    held[time < delay - 1e-12] = 0
    # Exact for a piecewise constant input when the switches lie on the grid
    fine = StateSpace(A, B, C).to_discrete(Ts / 40)
    x, reference = np.zeros(2), []
    for k, value in enumerate(np.roll(u.repeat(40), 10)):
        reference.append(fine.C @ x)
        x = fine.A @ x + fine.B @ [value if k >= 10 else 0.0]
    np.testing.assert_allclose(np.ravel(y)[:30], np.ravel(reference)[::40], atol=1e-10)


def test_dead_time_shifts_the_response():
    plain = TransferFunction([1], [5, 1]).to_discrete(0.5)
    late = TransferFunction([1], [5, 1], delay=2).to_discrete(0.5)
    a, b = np.ravel(plain.step_response(40)), np.ravel(late.step_response(40))
    np.testing.assert_allclose(b[4:], a[:-4], atol=1e-12)
    np.testing.assert_allclose(b[:4], 0, atol=1e-12)


def test_transfer_function_against_scipy():
    numerator, denominator, Ts = [2.0, 1], [1.0, 0.8, 3], 0.1
    model = TransferFunction(numerator, denominator).to_discrete(Ts)
    response = model.step_response(100)
    time = Ts * np.arange(len(response))
    _, expected, _ = lsim((numerator, denominator), np.ones(len(time)), time)
    np.testing.assert_allclose(np.ravel(response), expected, atol=1e-9)


def test_kalman_gain_solves_the_riccati_equation():
    model = StateSpace(A, B, C).to_discrete(0.2)
    P = solve_discrete_are(model.A.T, model.C.T, np.eye(2), np.eye(1))
    expected = P @ model.C.T / (model.C @ P @ model.C.T + 1)
    np.testing.assert_allclose(model.kalman_gain(), expected, rtol=1e-9)


def test_errors():
    with pytest.raises(ModelError, match="feedthrough"):
        StateSpace(A, B, C, D=[[-1]])
    with pytest.raises(ModelError, match="neither"):
        StateSpace(A, B, C, u_op=[1])
    with pytest.raises(ModelError, match="already discrete"):
        StateSpace(A, B, C, sample_time=1).to_discrete(1)
    with pytest.raises(ModelError, match="improper"):
        TransferFunction([1, 0, 0], [1, 1]).to_discrete(1)


def test_linearisation_of_the_helicopter():
    plant, hover = plants.helicopter()
    model = plant.linearise(hover, np.zeros(6))
    np.testing.assert_allclose(model.A[3, 4], -0.5 * 0.66 / 0.91, rtol=1e-8)
    np.testing.assert_allclose(model.B[1], 0.5 * 0.66 / 0.91, rtol=1e-8)
    np.testing.assert_allclose(model.B[5], [2.4313, -2.4313], rtol=1e-4)


def test_steady_state_of_the_tanks():
    plant = plants.tanks()
    x = plant.steady_state([7, 7])
    np.testing.assert_allclose(x, [15.0746, 14.9975, 6.2152, 6.1025], atol=1e-4)
    assert np.abs(plants.tanks_rhs(0, x, [7, 7], plants.TANKS)).max() < 1e-8


def test_column_balance():
    _, u_op, x_op = plants.column()
    feed, composition, _ = u_op
    # Methanol in equals methanol out: half of the feed leaves at each end
    np.testing.assert_allclose(
        feed * composition, 0.5 * feed * (x_op[0] + x_op[-1]), rtol=1e-8
    )


def test_nonlinear_model_reproduces_a_linear_one():
    linear = StateSpace(A, B, C)
    plant = NonlinearModel(lambda t, x, u, p: A @ x + B @ u, C, rtol=1e-10, atol=1e-12)
    x, _ = plant.step(np.array([1.0, 0]), [0.5], 0.2)
    discrete = linear.to_discrete(0.2)
    np.testing.assert_allclose(x, discrete.A @ [1.0, 0] + discrete.B @ [0.5], atol=1e-9)
