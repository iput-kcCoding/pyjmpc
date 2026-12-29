"""Appendix D: numbers that the solutions of the exercises quote."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from bookutils import record
from pyjmpc import Constraints, ModelPredictiveController, Simulation, TransferFunction
from pyjmpc.battery import ChargingModel, ChargingSetup, charging_controller
from pyjmpc.battery.charging import linear_model
from pyjmpc.examples import EXAMPLES, linear, plants
from pyjmpc.gui.session import EXAMPLES as SETUPS
from pyjmpc.gui.session import build_controller

INF = np.inf


def first(limits):
    """The controller of chapter 1 with other limits."""
    model = TransferFunction([2], [0.7, 0.2, 1]).to_discrete(sample_time=0.1)
    controller = ModelPredictiveController(
        model, prediction_horizon=8, control_horizon=[4, 2, 2],
        input_weights=[0.5], output_weights=[0.5],
        constraints=limits, estimator_gain=model.kalman_gain(),
    )
    setpoint = np.ones(200)
    setpoint[74:150] = 0.5
    return Simulation(controller, model, n_samples=200, setpoint=setpoint).solve()


def basics() -> None:
    """Chapters 1, 9 and 10."""
    free = first(None)
    rate = [[-INF, INF, 0.2]]
    with_limit = first(Constraints(inputs=rate, outputs=[[-INF, 2]]))
    without = first(Constraints(inputs=rate))
    base = linear.oscillatory_siso().controller
    horizons, weights = np.arange(2, 31), np.logspace(-2, 1, 31)
    share = {}
    for moves in (1, 3):
        radius = [[np.abs(base.with_changes(
            prediction_horizon=int(n), control_horizon=1 if n < 3 else moves,
            input_weights=[w], output_weights=[1], constraints=None,
        ).closed_loop_poles()).max() for n in horizons] for w in weights]
        radius = np.array(radius)
        unstable = horizons[(radius >= 1).any(axis=0)]
        share[moves] = [float((radius >= 1).mean()), int(unstable.max())]
    record(
        "d_basics",
        largest_move_without_limit=np.abs(free.du).max(),
        same_without_output_limit=np.abs(with_limit.u - without.u).max(),
        unstable_share_and_horizon=share,
    )


def pendulum() -> None:
    """Continuous unstable pole."""
    plant = plants.pendulum()
    model = plant.linearise([0], np.zeros(4))
    record("d_pendulum", poles=np.sort(np.linalg.eigvals(model.A).real),
           rho=float(np.exp(np.linalg.eigvals(model.A).real.max() * 0.05)))


def demonstration() -> None:
    """Two inputs for one output."""
    setup = next(s for s in (SETUPS.values() if isinstance(SETUPS, dict) else SETUPS)
                 if "input 2" in s.name)
    values = {}
    for weights in ([0.1, 0.2], [0.1, 10], [10, 0.1]):
        plant, controller = build_controller(replace(setup, input_weights=weights))
        for path in ("step", "detour"):
            setpoint = np.ones(400)
            if path == "detour":
                setpoint[:100] = 3
            result = Simulation(controller, plant, 400, setpoint).solve()
            values[f"{weights} {path}"] = [*result.u[-1], result.plant_output[-1, 0]]
    record("d_demonstration", final_inputs_and_output=values)


def embedded() -> None:
    """Laboratory helicopter: single precision against accurate double precision."""
    simulation = EXAMPLES["embedded/laboratory-helicopter"]()
    controller = simulation.controller
    reference = simulation.solve()
    values = {}
    for single, tolerance in ((False, 1e-4), (False, 1e-8)):
        other = simulation.solve(controller=controller.with_changes(
            options=controller.options.__class__(
                **{**vars(controller.options), "single_precision": single, "tolerance": tolerance})))
        values[f"{'single' if single else 'double'} {tolerance}"] = [
            np.abs(other.u - reference.u).max(), np.abs(other.plant_output[:, 1]).max()]
    record("d_embedded", voltage_difference_and_pitch=values)


def charging() -> None:
    """Cell with mismatch, cold cell, wrong initial state."""
    setup = ChargingSetup()
    nominal = ChargingModel()

    def run(cell, controller=None, ambient=None, n=480):
        controller = controller or charging_controller(nominal, setup=setup)
        result = Simulation(controller, cell.plant(0.1), n, [setup.current_limit]).solve()
        time = np.arange(len(result.plant_output)) * setup.sample_time / 60
        soc = result.plant_state[:, 0]
        reached = time[soc >= 0.8]
        y = result.plant_output
        return {
            "t80 [min]": float(reached[0]) if reached.size else None,
            "voltage limit active from [min]": float(np.r_[time[y[:, 1] > 4.19], np.nan][0]),
            "temperature above 44.5 from [min]": float(np.r_[time[y[:, 2] > 317.65], np.nan][0]),
            "largest T [degC]": y[:, 2].max() - 273.15,
            "SOC": [soc[time == m][0] for m in (10, 20, 30)],
            "current at 2, 5, 10, 15, 20, 25, 30 min": [y[time == m, 0][0] for m in (0.5, 1, 2, 5, 10, 15, 20, 25, 30)],
        }

    r = nominal.lookup()(0.5)
    print("resistances at SOC 0.5", r[1:4], sum(r[1:4]))
    print(nominal.parameters)
    shifted = linear_model(nominal, 0.5, setup).with_initial_state(nominal.initial_state(0.1))
    wrong = charging_controller(nominal, setup=setup).with_changes(model=shifted)
    record("d_charging", nominal=run(nominal), true_initial_soc=run(nominal, wrong),
           mismatch=run(ChargingModel({"Resistance scale": 1.2, "Cell cooling conductance [W.K-1]": 0.05})),
           cold=run(ChargingModel({"Ambient temperature [K]": 278.15})))


def numerics() -> None:
    """Chapters 7 and 8: pure Newton steps and scaled slack variables."""
    rng = np.random.default_rng(1)
    counts = {"wright": [], "sigma = 0": []}
    steps = {"wright": [], "sigma = 0": []}
    for _ in range(200):
        n, m = rng.integers(2, 12), rng.integers(4, 60)
        root = rng.standard_normal((n, n))
        H, f = root @ root.T + 0.1 * np.eye(n), rng.standard_normal(n)
        M, b = rng.standard_normal((m, n)), rng.uniform(0.1, 1, m)
        for name in counts:
            iterations, step = _newton(H, f, M, b, name == "wright")
            counts[name].append(iterations)
            steps[name].append(step)
    simulation = EXAMPLES["linear/rossiter-mimo"]()
    controller = simulation.controller
    slack = {}
    for tolerance in (1e-6, 1e-12):
        runs = [simulation.solve(controller=controller.with_changes(options=replace(
            controller.options, solver="wright", max_iterations=100, tolerance=tolerance,
            normalise_slacks=scaled))) for scaled in (False, True)]
        slack[tolerance] = np.abs(runs[0].u - runs[1].u).max()
    record("d_numerics", median_and_largest_iterations_and_failures={
        k: [np.median(v), max(v), sum(i >= 200 for i in v)] for k, v in counts.items()},
        median_and_smallest_step={
            k: [np.median(np.concatenate(v)), min(map(min, v))] for k, v in steps.items()},
        input_difference_normalised_slacks=slack)


def _newton(H, f, M, b, centre):
    """The method of chapter 7 with a record of the step lengths."""
    z, lam, t = np.zeros(f.size), np.ones(b.size), np.ones(b.size)
    mu, sigma, steps = lam @ t / b.size, 0.1 if centre else 0.0, []
    for iteration in range(1, 201):
        r_dual, r_primal = -(H @ z + f + M.T @ lam), b - M @ z
        centring, weight = sigma * mu / lam, lam / t
        try:
            dz = np.linalg.solve(H + M.T @ (weight[:, None] * M),
                                 r_dual + M.T @ (weight * (r_primal - centring)))
        except np.linalg.LinAlgError:
            return 200, steps
        dlam = weight * (M @ dz - r_primal + centring)
        dt = -t + centring - dlam / weight
        value, change = np.r_[lam, t], np.r_[dlam, dt]
        falling = change < 0
        alpha = min(1.0, 0.9995 * np.min(-value[falling] / change[falling], initial=np.inf))
        steps.append(alpha)
        z, lam, t = z + alpha * dz, lam + alpha * dlam, t + alpha * dt
        mu, old = lam @ t / b.size, mu
        sigma = min((mu / old) ** 3, 0.99999) if centre else 0.0
        residual = max(np.abs(H @ z + f + M.T @ lam).max(), np.abs(M @ z + t - b).max())
        if mu < 1e-8 and residual < 1e-8:
            break
    return iteration, steps


def servo() -> None:
    """Twisted shaft at the start, which the controller does not know."""
    simulation = EXAMPLES["documentation/servo"]()
    plant = simulation.plant
    x0 = np.zeros(plant.n_states)
    x0[0] = 0.1
    result = replace(simulation, plant=plant.with_initial_state(x0)).solve() if hasattr(
        simulation, "__dataclass_fields__") else Simulation(
        simulation.controller, plant.with_initial_state(x0), simulation.n_samples,
        simulation.setpoint).solve()
    C = simulation.controller.model.C
    torque = result.plant_state @ C[1]
    predicted = result.model_output[:, 1]
    k = min(len(torque), len(predicted))
    error = np.abs(torque[:k] - predicted[:k])
    record("d_servo", initial=[torque[0], predicted[0]], largest_torque=np.abs(torque).max(),
           largest_error_after_sample={m: error[m:].max() for m in (0, 1, 2, 5, 10, 20, 50)},
           torque_0_to_5=torque[:6], predicted_0_to_5=predicted[:6])


if __name__ == "__main__":
    basics()
    numerics()
    pendulum()
    servo()
    demonstration()
    embedded()
    charging()
