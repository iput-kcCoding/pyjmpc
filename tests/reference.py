"""The simulations with which jMPC tests its installation, and their MATLAB results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

import pyjmpc

DATA = Path(__file__).parent / "data"


def pendulum(t, x, u, p):
    M, m, length, g = p["M"], p["m"], p["l"], p["g"]
    s, c = np.sin(x[2]), np.cos(x[2])
    d = M + m - m * c**2
    return [
        x[1],
        (length * m * s * x[3] ** 2 + u[0] - g * m * c * s) / d,
        x[3],
        -(length * m * c * s * x[3] ** 2 + u[0] * c - g * (m + M) * s) / (length * d),
    ]


def reactor(t, x, u, p):
    r = 7.2e10 * np.exp(-7.2752e4 / (8.31451 * x[1])) * x[0]
    return [
        u[0] - x[0] - r,
        u[1]
        - x[1]
        + 5e4 / (0.239 * 1000) * r
        + 5e4 / (0.239 * 1000 * 100) * (u[2] - x[1]),
    ]


def load_case(number: int, solver: str = "mehrotra", **options):
    """Return the simulation and the recorded MATLAB trajectories of one case."""
    case = loadmat(DATA / f"case{number}.mat", simplify_cells=True)
    s = case["Model"]
    n = np.atleast_2d(s["A"]).shape[0]
    B = np.reshape(s["B"], (n, -1))
    C = np.reshape(s["C"], (-1, n))
    linearised = np.any(np.atleast_1d(s["linearized"]))
    point = {"u_op": s["u_op"], "x_op": s["x_op"]} if linearised else {}
    model = pyjmpc.StateSpace(
        np.reshape(s["A"], (n, n)), B, C, sample_time=s["Ts"], x0=s["x0"], **point
    )
    disturbances = np.atleast_1d(s["meas_dist"]).astype(int) - 1
    if disturbances.size:
        model = model.with_measured_disturbances(disturbances)
    measured = np.atleast_1d(s["meas_out"]).astype(int) - 1
    unmeasured = np.setdiff1d(np.arange(len(C)), measured)
    if unmeasured.size:
        model = model.with_unmeasured_outputs(unmeasured)
    con = case["con"] if isinstance(case["con"], dict) else {}
    limits = pyjmpc.Constraints(
        inputs=con["u"] if np.size(con.get("u", [])) else None,
        outputs=con["y"] if np.size(con.get("y", [])) else None,
        soft_weights=con["slack"] if np.size(con.get("slack", [])) else None,
    )
    opts = case["opts"] if isinstance(case["opts"], dict) else {}
    initial = opts.get("InitialU", [])
    controller = pyjmpc.ModelPredictiveController(
        model,
        case["Np"],
        case["Nc"],
        case["uwt"],
        case["ywt"],
        limits,
        np.reshape(case["Kest"], (n, -1)) if np.size(case["Kest"]) else None,
        pyjmpc.ControllerOptions(
            look_ahead=bool(np.any(opts.get("LookAhead", 0))),
            initial_input=initial if np.size(initial) else None,
            solver=solver,
            **options,
        ),
    )
    p = case["Plant"]
    if number == 9:
        parameters = {"M": 0.455, "m": 0.21, "l": 0.305, "g": 9.81}
        plant = pyjmpc.NonlinearModel(pendulum, [[1, 0, 0, 0], [0, 0, 1, 0]], parameters)
    elif number == 10:
        plant = pyjmpc.NonlinearModel(reactor, np.eye(2), x0=p["x0"], method="LSODA")
    else:
        n_plant = np.atleast_2d(p["A"]).shape[0]
        plant = pyjmpc.StateSpace(
            np.reshape(p["A"], (n_plant, n_plant)),
            np.reshape(p["B"], (n_plant, -1)),
            np.reshape(p["C"], (-1, n_plant)),
            sample_time=p["Ts"],
            x0=p["x0"],
        )

    def optional(name):
        value = np.asarray(case[name], dtype=float)
        return value if value.size and np.any(value) else None

    simulation = pyjmpc.Simulation(
        controller,
        plant,
        case["T"],
        case["setp"],
        optional("udist"),
        optional("mdist"),
        optional("ydist"),
    )
    return simulation, case["ref"]
