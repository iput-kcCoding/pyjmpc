"""Fast charging of one cell: linear MPC, nonlinear MPC with acados, and CC-CV."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from pyjmpc import Simulation
from pyjmpc.battery import (
    ChargingModel,
    ChargingSetup,
    ConstantCurrentConstantVoltage,
    ScheduledController,
    charging_controller,
)

RESULTS = Path(__file__).parent / "results"
START, TARGET = 0.1, 0.8
# Key figures cover the charge up to this state of charge
END = 0.9
MISMATCH = {"Resistance scale": 1.2, "Cell cooling conductance [W.K-1]": 0.05}
PLANTS = {"nominal": ChargingModel(), "mismatch": ChargingModel(MISMATCH)}


def charge(controller, plant, setup, minutes=60, reference=None, noise=None):
    """Simulate a charge and return the result with its key figures."""
    n = int(minutes * 60 / setup.sample_time)
    reference = reference or controller
    simulation = Simulation(
        reference,
        plant.plant(START),
        n,
        [setup.current_limit],
        output_disturbance=noise,
    )
    result = simulation.solve(controller=None if controller is reference else controller)
    soc = result.plant_state[:, 0]
    reached = soc >= TARGET
    end = int(np.argmax(reached)) if reached.any() else n
    minutes_to_target = float("nan")
    if reached.any():
        fraction = (TARGET - soc[end - 1]) / (soc[end] - soc[end - 1])
        minutes_to_target = (end - 1 + fraction) * setup.sample_time / 60
    lookup = plant.lookup()
    outputs = np.array([plant.equations(x, 0, lookup)[1] for x in result.plant_state])
    k = int(np.argmax(soc >= END)) + 1 if (soc >= END).any() else n + 1
    charge_balance = np.trapezoid(outputs[:k, 0], result.time[:k]) / 3600
    times = 1e6 * result.solve_time[1:k]
    figures = {
        "Time to 80 % SOC [min]": minutes_to_target,
        "Largest voltage [V]": float(outputs[:k, 1].max()),
        "Largest temperature [degC]": float(outputs[:k, 2].max() - 273.15),
        "Largest current [A]": float(outputs[:k, 0].max()),
        "Failures": int((result.status[:k] < 0).sum()),
        "Iterations, largest": int(result.iterations[:k].max()),
        "Iterations, mean": float(result.iterations[1:k].mean()),
        "Mean time [us]": float(times.mean()),
        "99 % time [us]": float(np.quantile(times, 0.99)),
        "Largest time [us]": float(times.max()),
        "Charge from SOC [A.h]": float((soc[k - 1] - soc[0]) * 5.1532),
        "Charge from current [A.h]": float(charge_balance),
    }
    return result, outputs, figures


def constant_current_limit(plant, reference, setup, limit=45.0):
    """Largest constant current whose CC-CV charge respects the temperature limit."""
    low, high = 1.0, setup.current_limit
    for _ in range(12):
        current = (low + high) / 2
        charger = ConstantCurrentConstantVoltage(reference, current)
        figures = charge(charger, plant, setup, reference=reference)[2]
        if figures["Largest temperature [degC]"] <= limit:
            low = current
        else:
            high = current
    return low


def closed_loops(directory):
    """Compare all chargers on both plants."""
    from pyjmpc.battery.acados_controller import NonlinearChargingController

    model, setup = PLANTS["nominal"], ChargingSetup()
    linear = charging_controller(model, setup=setup)
    nonlinear = NonlinearChargingController(model, START, setup, directory=directory)
    grid = np.arange(0.1, 0.95, 0.1)
    scheduled = ScheduledController(model, grid, START, setup)
    # The designer of the CC-CV charger knows only the nominal cell
    current = constant_current_limit(model, linear, setup)
    chargers = {
        "Linear MPC": linear,
        "Scheduled MPC": scheduled,
        "Nonlinear MPC (acados)": nonlinear,
        f"CC-CV {current:.2f} A": ConstantCurrentConstantVoltage(linear, current),
        "CC-CV 3.40 A (datasheet)": ConstantCurrentConstantVoltage(linear, 3.395),
    }
    table, arrays = {}, {}
    for plant_name, plant in PLANTS.items():
        for name, charger in chargers.items():
            result, outputs, figures = charge(charger, plant, setup, 90, linear)
            table[f"{plant_name}/{name}"] = figures
            key = f"{plant_name}/{name}"
            arrays[key] = np.c_[result.time, result.plant_state[:, 0], outputs]
    np.savez_compressed(RESULTS / "closed_loops.npz", **arrays)
    return table


def linear_check(directory):
    """Solve the same linear programme with jMPC's solver and with acados."""
    from pyjmpc.battery.acados_controller import linear_reference_solver
    from pyjmpc.controller import Constraints

    setup = ChargingSetup(control_horizon=30)
    soft = charging_controller(PLANTS["nominal"], setup=setup, tolerance=1e-9)
    limits = Constraints(
        inputs=[[0, setup.current_limit, setup.current_step]],
        outputs=[[-np.inf, np.inf], [-np.inf, 4.2], [-np.inf, 318.15]],
    )
    hard = soft.with_changes(constraints=limits)
    # Operating conditions come from a closed loop with soft limits
    recorded = charge(soft, PLANTS["nominal"], setup, 60)[0]
    table = {}
    for qp in ("PARTIAL_CONDENSING_HPIPM", "FULL_CONDENSING_HPIPM"):
        solve = linear_reference_solver(hard, qp, directory)
        differences, active, times, skipped = [], 0, [], 0
        n = hard.model.n_states
        for k in range(1, 700, 3):
            soft_step = recorded.plant_output[k]
            x = np.diff(recorded.model_state, axis=0)[k - 1]
            hard._dx = np.append(x, recorded.model_output[k] - hard.model.y_op)
            hard._u = recorded.u[k] - hard.model.u_op
            hard._warm = (None, None, None)
            u_last = hard._u.copy()
            innovation = soft_step - hard.model.y_op - hard._dx[n:]
            dx = hard._dx.copy()
            dx[:n] += hard.L @ innovation
            dx[n:] += innovation
            action = hard.step(soft_step, [setup.current_limit])
            du, solver = solve(dx, u_last, [setup.current_limit])
            if action.status < 0 or solver.get_status() != 0:
                skipped += 1
                continue
            z = hard.last_problem["z"]
            differences.append(np.abs(z - du[:, 0]).max())
            active += action.status == 1
            times.append(1e6 * solver.get_stats("time_qp"))
        table[qp] = {
            "Problems": len(differences),
            "With active limits": int(active),
            "Infeasible or failed": skipped,
            "Largest difference [A]": float(np.max(differences)),
            "Median difference [A]": float(np.median(differences)),
        }
    return table


def ipopt_check(directory):
    """Solve one nonlinear programme to convergence with acados and with IPOPT."""
    import casadi as ca

    from pyjmpc.battery.acados_controller import NonlinearChargingController

    model, setup = PLANTS["nominal"], ChargingSetup()
    controller = NonlinearChargingController(model, START, setup, directory=directory)
    N, table = setup.prediction_horizon, {}
    step, output = controller._predict, controller._output
    for label, x0, u0 in (
        ("temperature limit", [0.47, 0.06, 0.09, 317.6, 7.7], 7.7),
        ("voltage limit", [0.90, 0.045, 0.02, 316.0, 5.2], 5.2),
    ):
        x0 = np.array(x0)
        opti = ca.Opti()
        X, U = opti.variable(5, N + 1), opti.variable(N)
        E = opti.variable(2, N)
        opti.subject_to(X[:, 0] == x0)
        cost, last = 0, u0
        weights = N * np.array([1e5, 1e3])
        for k in range(N):
            opti.subject_to(X[:, k + 1] == step(X[:, k], U[k]))
            opti.subject_to(opti.bounded(-2, U[k] - last, 2))
            opti.subject_to(opti.bounded(0, U[k], setup.current_limit))
            y = output(X[:, k + 1])
            opti.subject_to(y[1] <= 4.2 + E[0, k])
            opti.subject_to((y[2] - 318.15) / 10 <= E[1, k] / 10)
            opti.subject_to(E[:, k] >= 0)
            stage = (U[k] - last) ** 2 + (X[4, k + 1] - setup.current_limit) ** 2
            cost += (stage + weights[0] * E[0, k] ** 2 + weights[1] * E[1, k] ** 2) / 2
            last = U[k]
        opti.minimize(cost)
        opti.set_initial(X, np.tile(x0[:, None], N + 1))
        opti.set_initial(U, u0)
        options = {"print_time": False, "ipopt": {"print_level": 0, "tol": 1e-10}}
        opti.solver("ipopt", options)
        solution = opti.solve()
        reference = np.array(solution.value(U)).ravel()

        solver = controller.solver
        controller.reset()
        state = np.append(x0, u0)
        solver.set(0, "lbx", state)
        solver.set(0, "ubx", state)
        for k in range(1, N + 1):
            target = [setup.current_limit, 0.0] if k < N else [setup.current_limit]
            solver.set(k, "yref", np.array(target))
        for k in range(N + 1):
            solver.set(k, "x", state)
        first = None
        for _ in range(30):
            solver.solve()
            du = np.array([solver.get(k, "u")[0] for k in range(N)])
            first = du if first is None else first
        table[label] = {
            "IPOPT iterations": int(solution.stats()["iter_count"]),
            "IPOPT cost": float(solution.value(cost)),
            "acados cost": float(solver.get_cost()),
            "Largest difference of the commands [A]": float(
                np.abs(u0 + np.cumsum(du) - reference).max()
            ),
            "First command, IPOPT [A]": float(reference[0]),
            "First command, acados [A]": float(u0 + du[0]),
            "First command after one iteration [A]": float(u0 + first[0]),
        }
    return table


def timing(directory, horizons=(10, 20, 30, 60)):
    """Measure the solution times over the horizon."""
    from pyjmpc.battery.acados_controller import NonlinearChargingController

    model, table = PLANTS["nominal"], {}
    keys = ["Mean time [us]", "99 % time [us]", "Largest time [us]"]
    keys += ["Iterations, mean", "Iterations, largest", "Time to 80 % SOC [min]"]
    for horizon in horizons:
        blocks = {
            10: [1, 1, 2, 2, 4],
            20: [1, 1, 2, 4, 4, 8],
            30: [1, 1, 2, 4, 8, 14],
            60: [1, 1, 2, 4, 8, 14, 30],
        }[horizon]
        setup = ChargingSetup(prediction_horizon=horizon, control_horizon=blocks)
        linear = charging_controller(model, setup=setup)
        runs = {"Linear, blocks, Python": linear, "Linear, blocks, C": "compiled"}
        full = linear.with_changes(control_horizon=horizon)
        runs["Linear, all moves, C"] = full
        for qp in ("PARTIAL_CONDENSING_HPIPM", "FULL_CONDENSING_HPIPM"):
            runs[f"acados {qp}"] = NonlinearChargingController(
                model, START, setup, qp, directory
            )
        for name, controller in runs.items():
            if name.endswith(", C"):
                from pyjmpc.codegen import CompiledController

                source = linear if controller == "compiled" else controller
                controller = CompiledController(source)
            best = None
            # The smallest of three runs suppresses the influence of other processes
            for _ in range(3):
                figures = charge(controller, model, setup, 40, linear)[2]
                if best is None or figures["99 % time [us]"] < best["99 % time [us]"]:
                    best = figures
            table[f"{horizon}/{name}"] = {key: best[key] for key in keys}
    return table


def sensitivity():
    """Vary the sample time, the horizon, the linearisation point and the noise."""
    table = {}
    for plant_name, plant in PLANTS.items():
        for Ts, N in ((2.0, 75), (5.0, 10), (5.0, 30), (5.0, 60), (10.0, 15), (20.0, 8)):
            setup = ChargingSetup(sample_time=Ts, prediction_horizon=N, control_horizon=6)
            controller = charging_controller(PLANTS["nominal"], setup=setup)
            figures = charge(controller, plant, setup)[2]
            table[f"{plant_name}/Ts = {Ts:g} s, N = {N}"] = figures
        setup = ChargingSetup()
        for soc in (0.2, 0.5, 0.8):
            controller = charging_controller(PLANTS["nominal"], soc, setup)
            figures = charge(controller, plant, setup)[2]
            table[f"{plant_name}/linearised at SOC {soc}"] = figures
        rng = np.random.default_rng(1)
        noise = rng.standard_normal((720, 3)) * [0.02, 0.001, 0.05]
        controller = charging_controller(PLANTS["nominal"], setup=setup)
        figures = charge(controller, plant, setup, noise=noise)[2]
        table[f"{plant_name}/with noise"] = figures
    return table


def embedded():
    """Memory of the generated single precision controller and its accuracy."""
    from pyjmpc.codegen import CompiledController, generate_code

    setup = ChargingSetup()
    controller = charging_controller(PLANTS["nominal"], setup=setup)
    code = generate_code(controller, "single")
    reference = charge(controller, PLANTS["nominal"], setup)[1]
    single = CompiledController(controller, "single")
    outputs = charge(single, PLANTS["nominal"], setup, reference=controller)[1]
    difference = np.abs(outputs[:420] - reference[:420]).max(axis=0)
    names = ["Current [A]", "Voltage [V]", "Temperature [K]"]
    return {
        "Memory": dict(code.memory),
        "Largest difference": dict(zip(names, difference.tolist(), strict=True)),
    }


STUDIES = {
    "closed_loops": closed_loops,
    "linear_check": linear_check,
    "ipopt_check": ipopt_check,
    "timing_short": lambda directory: timing(directory, (10, 20)),
    "timing_long": lambda directory: timing(directory, (30, 60)),
    "sensitivity": lambda directory: sensitivity(),
    "embedded": lambda directory: embedded(),
}


def main() -> None:
    """Run the chosen parts and store their tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=list(STUDIES))
    parser.add_argument("--build", default="/tmp/acados_build")
    arguments = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    directory = Path(arguments.build) / arguments.part
    table = STUDIES[arguments.part](directory)
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    model = next(line for line in cpu.splitlines() if "Model name" in line)
    record = {
        "Processor": model.split(":")[1].strip(),
        "Python": platform.python_version(),
        "Results": table,
    }
    path = RESULTS / f"{arguments.part}.json"
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
