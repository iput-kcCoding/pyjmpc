"""Chapters 3 and 4: offset, move blocking, horizons and constraints."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from bookutils import BLUE, GREEN, INK, MUTE, ORANGE, WIDTH, record, save
from scipy.linalg import solve_discrete_are

from pyjmpc import Constraints, ControllerOptions, ModelPredictiveController, Simulation, StateSpace
from pyjmpc.examples import linear
from pyjmpc.models import TransferFunction


def offset() -> None:
    """Incremental model against a controller with absolute inputs."""
    # snippet: offset
    model = TransferFunction([1], [10, 1]).to_discrete(sample_time=1.0)
    plant = TransferFunction([0.7], [10, 1]).to_discrete(sample_time=1.0)  # 30 % less gain
    controller = ModelPredictiveController(
        model, prediction_horizon=20, control_horizon=5, input_weights=[0.5],
        output_weights=[1], estimator_gain=model.kalman_gain(),
    )
    load = np.r_[np.zeros(40), -0.5 * np.ones(40)]
    result = Simulation(controller, plant, 80, 1.0, input_disturbance=load).solve()
    # snippet: end
    # Predictive control with absolute inputs: penalise u - u_s of the model
    a, b, c = model.A[0, 0], model.B[0, 0], model.C[0, 0]
    N = 20
    powers = c * a ** np.arange(1, N + 1)
    G = np.array([[c * a ** (i - j) * b if j <= i else 0 for j in range(N)] for i in range(N)])
    u_s = 1 / (c * b / (1 - a))
    gain = np.linalg.solve(G.T @ G + 0.25 * np.eye(N), np.eye(N))
    x, y_absolute, u_absolute = 0.0, [0.0], []
    for k in range(80):
        # The true state is known, so that only the missing integral action matters
        state = y_absolute[-1] / c
        u = gain @ (G.T @ (1 - powers * state) + 0.25 * u_s)
        u_absolute.append(u[0])
        x = plant.A[0, 0] * x + plant.B[0, 0] * (u[0] + load[k])
        y_absolute.append(plant.C[0, 0] * x)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    axes[0].plot(result.time, result.plant_output[:, 0], label="incremental model")
    axes[0].plot(result.time, y_absolute, label="absolute inputs")
    axes[0].axhline(1, color=MUTE, ls="--", lw=0.9)
    axes[0].set(xlabel="Time [s]", title="Output and setpoint")
    axes[0].legend(loc="lower right")
    axes[1].step(result.time[1:], result.u[1:, 0], where="pre")
    axes[1].step(result.time[1:], u_absolute, where="pre")
    axes[1].set(xlabel="Time [s]", title="Input")
    figure.tight_layout(pad=0.5)
    save(figure, "offset")
    record(
        "ch03_offset",
        incremental_final_error=1 - result.plant_output[-1, 0],
        absolute_error_before_load=1 - y_absolute[40],
        absolute_final_error=1 - y_absolute[-1],
    )


def blocking() -> None:
    """Optimal cost of one problem against the number of moves."""
    model = TransferFunction([2], [0.7, 0.2, 1]).to_discrete(0.1)
    N = 40

    def cost(moves):
        controller = ModelPredictiveController(
            model, N, moves, [0.5], [1], Constraints(inputs=[[-np.inf, 0.55, 0.2]]),
        )
        controller.step([0.0], [1.0])
        problem = controller.last_problem
        z, H, f = problem["z"], problem["H"], problem["f"]
        value = (0.5 * z @ H @ z + f @ z) / controller.scale_H
        samples = np.zeros(N)
        samples[controller.moves] = z
        response = controller.prediction.F @ controller.dx0 + controller.prediction.Phi @ z
        # The constant r'Qr completes the sum of squares
        return 2 * value + N, np.cumsum(samples), response

    simple = {n: cost(n)[0] for n in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40)}
    blocks = {
        "5 blocks": [2, 4, 6, 10, 18],
        "8 blocks": [1, 1, 2, 3, 5, 7, 9, 12],
        "10 blocks": [1, 1, 2, 2, 3, 4, 5, 6, 7, 9],
    }
    blocked = {len(v): cost(v)[0] for v in blocks.values()}
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1))
    best = simple[40]
    axes[0].semilogy(list(simple)[:-1], [v / best - 1 for v in list(simple.values())[:-1]],
                     "o-", ms=3, label="first $N_c$ samples")
    axes[0].semilogy(list(blocked), [v / best - 1 for v in blocked.values()], "s", ms=4,
                     color=ORANGE, label="blocks")
    axes[0].set(xlabel="Number of moves", title="Relative loss of optimality")
    axes[0].legend()
    time = np.arange(1, N + 1) * 0.1
    for moves, colour, label in ((40, MUTE, "40 moves"), (5, BLUE, "$N_c=5$"),
                                 ([2, 4, 6, 10, 18], ORANGE, "5 blocks")):
        _, u, y = cost(moves)
        axes[1].plot(time, y, color=colour)
        axes[2].step(time - 0.1, u, where="post", color=colour, label=label)
    axes[1].set(xlabel="Time [s]", title="Predicted output")
    axes[2].set(xlabel="Time [s]", title="Planned input")
    axes[2].legend()
    figure.tight_layout(pad=0.5)
    save(figure, "blocking")
    record("ch03_blocking", first_samples=simple, blocks=blocked)


def horizon() -> None:
    """Gain of the unconstrained controller against the infinite horizon."""
    # snippet: lqr
    model = linear.oscillatory_siso().controller.model
    augmented = model.augment()
    Q = augmented.C.T @ augmented.C
    P = solve_discrete_are(augmented.A, augmented.B, Q, np.eye(1))
    B = augmented.B
    K = np.linalg.solve(np.eye(1) + B.T @ P @ B, B.T @ P @ augmented.A)
    # snippet: end
    error, radius = {}, {}
    for N in (3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 60, 80):
        controller = ModelPredictiveController(
            model, N, N, [1], [1], estimator_gain=model.kalman_gain()
        )
        gain = (controller.H_inv @ controller.Fx)[:1]
        error[N] = np.linalg.norm(gain - K) / np.linalg.norm(K)
        radius[N] = np.abs(controller.closed_loop_poles()).max()
    record("ch04_horizon", lqr_gain=K, relative_error=error, closed_loop_radius=radius,
           lqr_radius=np.sort(np.abs(np.linalg.eigvals(augmented.A - B @ K)))[-4:])


def soft() -> None:
    """Violation of a soft limit against its weight."""
    violations = {}
    precise = ControllerOptions(tolerance=1e-11, max_iterations=100, solver="wright")
    weights = np.logspace(-6, 2, 17)
    for w in weights:
        simulation = linear.rossiter_mimo()
        c = simulation.controller
        c = ModelPredictiveController(
            c.model, 10, 5, [1, 1], [1, 1],
            Constraints(outputs=[[-np.inf, 1.3], [-np.inf, 1.6]], soft_weights=[w, w]),
            c.estimator_gain, options=precise,
        )
        simulation = Simulation(c, simulation.plant, 100, simulation.setpoint)
        result = simulation.solve()
        violations[w] = max(result.model_output[2:, 0].max() - 1.3, 0)
    values = np.array(list(violations.values()))
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    axes[0].loglog(weights, values, "o-", ms=3)
    axes[0].loglog(weights[6:], values[10] * weights[10] / weights[6:], ls="--", color=MUTE,
                   lw=0.9, label="slope $-1$")
    axes[0].set(xlabel="Weight of the slack variable", title="Largest violation of $y_1\\leq1.3$")
    axes[0].legend()
    for w, colour in ((1e-5, ORANGE), (1e-3, GREEN), (1, BLUE)):
        c = ModelPredictiveController(
            c.model, 10, 5, [1, 1], [1, 1],
            Constraints(outputs=[[-np.inf, 1.3], [-np.inf, 1.6]], soft_weights=[w, w]),
            c.estimator_gain, options=precise,
        )
        result = Simulation(c, simulation.plant, 100, simulation.setpoint).solve()
        axes[1].plot(result.time, result.plant_output[:, 0], color=colour,
                     label=f"$w=10^{{{round(np.log10(w))}}}$")
    axes[1].axhline(1.3, color=INK, ls=":", lw=1)
    axes[1].set(xlabel="Time [s]", title="$y_1$ and its limit", ylim=(0.6, 1.7), xlim=(0, 50))
    axes[1].legend(loc="lower right", ncol=3, columnspacing=1)
    figure.tight_layout(pad=0.5)
    save(figure, "soft")
    record("ch04_soft", violation=violations)


def look_ahead() -> None:
    """Helicopter with and without knowledge of the future setpoint."""
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    errors = {}
    for flag, colour, label in ((False, ORANGE, "setpoint of now"), (True, BLUE, "look ahead")):
        result = linear.helicopter(look_ahead=flag).solve()
        error = result.plant_output[1:, :2] - result.setpoint[:-1]
        errors[label] = float(np.sqrt(np.mean(error**2)))
        window = slice(35, 70)
        axes[0].plot(result.time[window], result.plant_output[window, 0], color=colour, label=label)
        axes[1].step(result.time[window], result.u[window, 0], where="post", color=colour)
    axes[0].step(result.time[window], result.setpoint[window, 0], where="post", color=MUTE, ls="--", lw=0.9)
    axes[0].set(xlabel="Time [s]", title="Elevation angle [rad]")
    axes[1].set(xlabel="Time [s]", title="Motor 1 voltage [V], deviation from hover")
    axes[0].legend()
    figure.tight_layout(pad=0.5)
    save(figure, "look_ahead")
    record("ch04_look_ahead", rms_error=errors)


if __name__ == "__main__":
    offset()
    blocking()
    horizon()
    soft()
    look_ahead()
