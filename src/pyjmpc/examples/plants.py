"""Differential equations and parameters of the nonlinear example plants."""

from __future__ import annotations

import numpy as np

from pyjmpc.models import NonlinearModel, StateSpace

HELICOPTER = {
    "Elevation inertia [kg.m2]": 0.91,
    "Arm length [m]": 0.66,
    "Motor force constant [N.V-1]": 0.5,
    "Effective gravity force [N]": 0.5,
    "Pitch inertia [kg.m2]": 0.0364,
    "Pitch arm length [m]": 0.177,
    "Rotation inertia [kg.m2]": 0.91,
}


def helicopter_rhs(t, x, u, p):
    """3-DOF helicopter. State: elevation, rotation and pitch, each with its rate."""
    la, Kf = p["Arm length [m]"], p["Motor force constant [N.V-1]"]
    Fg, Je = p["Effective gravity force [N]"], p["Elevation inertia [kg.m2]"]
    pitch_gain = Kf * p["Pitch arm length [m]"] / p["Pitch inertia [kg.m2]"]
    return [
        x[1],
        Kf * la / Je * (u[0] + u[1]) * np.cos(x[4]) - la * Fg / Je,
        x[3],
        -Fg * la / p["Rotation inertia [kg.m2]"] * np.sin(x[4]),
        x[5],
        pitch_gain * (u[0] - u[1]),
    ]


def helicopter() -> tuple[NonlinearModel, np.ndarray]:
    """Return the helicopter and the voltages [V] at which it hovers."""
    C = np.zeros((3, 6))
    C[0, 0] = C[1, 2] = C[2, 4] = 1
    p = HELICOPTER
    hover = p["Effective gravity force [N]"] / (2 * p["Motor force constant [N.V-1]"])
    return NonlinearModel(helicopter_rhs, C, p), np.array([hover, hover])


TANKS = {
    "Tank area [cm2]": 15.5179,
    "Outlet area [cm2]": 0.1781,
    "Gravitational acceleration [cm.s-2]": 981.0,
    "Pump 1 constant [cm3.s-1.V-1]": 4.35,
    "Pump 2 constant [cm3.s-1.V-1]": 4.39,
    "Pump 1 share to the lower tank": 0.36,
    "Pump 2 share to the lower tank": 0.36,
}


def tanks_rhs(t, x, u, p):
    """Four coupled tanks. State: levels 1, 2 (bottom) and 3, 4 (top) in cm."""
    A, a = p["Tank area [cm2]"], p["Outlet area [cm2]"]
    k1, k2 = p["Pump 1 constant [cm3.s-1.V-1]"], p["Pump 2 constant [cm3.s-1.V-1]"]
    g1, g2 = p["Pump 1 share to the lower tank"], p["Pump 2 share to the lower tank"]
    # An integrator may try a slightly negative level when a tank is empty
    level = np.maximum(x, 0)
    out = a / A * np.sqrt(2 * p["Gravitational acceleration [cm.s-2]"] * level)
    return [
        -out[0] + out[2] + g1 * k1 / A * u[0],
        -out[1] + out[3] + g2 * k2 / A * u[1],
        -out[2] + (1 - g2) * k2 / A * u[1],
        -out[3] + (1 - g1) * k1 / A * u[0],
    ]


def tanks(n_measured: int = 4) -> NonlinearModel:
    """Return the quadruple tank with the first ``n_measured`` levels as outputs."""
    x0 = np.full(4, 1.0)
    return NonlinearModel(tanks_rhs, np.eye(n_measured, 4), TANKS, x0)


PENDULUM = {
    "Cart mass [kg]": 0.455,
    "Pendulum mass [kg]": 0.21,
    "Distance to the centre of mass [m]": 0.305,
    "Gravitational acceleration [m.s-2]": 9.81,
}


def pendulum_rhs(t, x, u, p):
    """Inverted pendulum. State: cart position and speed, angle and its rate."""
    M, m = p["Cart mass [kg]"], p["Pendulum mass [kg]"]
    length, g = (
        p["Distance to the centre of mass [m]"],
        p["Gravitational acceleration [m.s-2]"],
    )
    s, c = np.sin(x[2]), np.cos(x[2])
    mass = M + m * s**2
    return [
        x[1],
        (length * m * s * x[3] ** 2 + u[0] - g * m * c * s) / mass,
        x[3],
        ((M + m) * g * s - length * m * c * s * x[3] ** 2 - u[0] * c) / (length * mass),
    ]


def pendulum() -> NonlinearModel:
    """Return the pendulum with cart position [m] and angle [rad] as outputs."""
    return NonlinearModel(pendulum_rhs, [[1, 0, 0, 0], [0, 0, 1, 0]], PENDULUM)


REACTOR = {
    "Flow rate [m3.min-1]": 100.0,
    "Volume [m3]": 100.0,
    "Rate constant [min-1]": 7.2e10,
    "Activation energy [J.mol-1]": 7.2752e4,
    "Gas constant [J.mol-1.K-1]": 8.31451,
    "Heat of reaction [J.mol-1]": 5e4,
    "Heat capacity [J.g-1.K-1]": 0.239,
    "Density [g.m-3]": 1000.0,
    "Heat transfer coefficient times area [J.min-1.K-1]": 5e4,
}


def reactor_rhs(t, x, u, p):
    """Stirred tank reactor. State: concentration [mol.m-3], temperature [K]."""
    V, q = p["Volume [m3]"], p["Flow rate [m3.min-1]"]
    heat_capacity = p["Heat capacity [J.g-1.K-1]"] * p["Density [g.m-3]"]
    UA = p["Heat transfer coefficient times area [J.min-1.K-1]"]
    E_R = p["Activation energy [J.mol-1]"] / p["Gas constant [J.mol-1.K-1]"]
    rate = p["Rate constant [min-1]"] * np.exp(-E_R / x[1]) * x[0]
    return [
        q / V * (u[0] - x[0]) - rate,
        q / V * (u[1] - x[1])
        + p["Heat of reaction [J.mol-1]"] / heat_capacity * rate
        + UA / (heat_capacity * V) * (u[2] - x[1]),
    ]


def reactor() -> tuple[NonlinearModel, np.ndarray, np.ndarray]:
    """Return the reactor and the input and state of its unstable operating point."""
    x_op = np.array([0.5, 350.0])
    plant = NonlinearModel(reactor_rhs, np.eye(2), REACTOR, x_op, method="LSODA")
    return plant, np.array([1.0, 350.0, 300.0]), x_op


COLUMN = {
    "Feed tray": 17,
    "Relative volatility": 1.6,
    "Tray holdup [mol]": 0.25,
    "Condenser holdup [mol]": 0.5,
    "Reboiler holdup [mol]": 1.0,
}


def column_rhs(t, x, u, p):
    """Binary distillation column. State: liquid mole fraction on each of 32 trays."""
    f = p["Feed tray"] - 1
    alpha, holdup = p["Relative volatility"], p["Tray holdup [mol]"]
    feed, composition, reflux_ratio = u
    distillate = 0.5 * feed
    liquid = reflux_ratio * distillate
    vapour = liquid + distillate
    stripping = feed + liquid
    y = x * alpha / (1 + (alpha - 1) * x)
    dx, dy = -np.diff(x), -np.diff(y)
    rate = np.empty_like(x)
    rate[0] = vapour * (y[1] - x[0]) / p["Condenser holdup [mol]"]
    rate[1:f] = (liquid * dx[: f - 1] - vapour * dy[1:f]) / holdup
    rate[f] = (
        feed * composition + liquid * x[f - 1] - stripping * x[f] - vapour * dy[f]
    ) / holdup
    rate[f + 1 : -1] = (stripping * dx[f:-1] - vapour * dy[f + 1 :]) / holdup
    bottom = feed - distillate
    rate[-1] = (stripping * x[-2] - bottom * x[-1] - vapour * y[-1]) / p[
        "Reboiler holdup [mol]"
    ]
    return rate


def column() -> tuple[NonlinearModel, np.ndarray, np.ndarray]:
    """Return the column and the input and state of its operating point."""
    C = np.zeros((3, 32))
    C[0, 0] = C[1, COLUMN["Feed tray"] - 1] = C[2, -1] = 1
    u_op = np.array([24 / 60, 0.5, 3.0])
    plant = NonlinearModel(column_rhs, C, COLUMN, np.linspace(0.95, 0.05, 32), "BDF")
    x_op = plant.steady_state(u_op)
    return plant.with_initial_state(x_op), u_op, x_op


def quanser_helicopter_parameters() -> dict[str, float]:
    """Parameters of the laboratory helicopter in the embedded example of jMPC."""
    inch = 0.0254
    m_h, m_w, g = 1.15, 1.87, 9.81
    m_f = m_h / 2
    Lh, La, Lw = 7 * inch, 26 * inch, 18.5 * inch
    return {
        "Propeller force constant [N.V-1]": 0.1188,
        "Helicopter mass [kg]": m_h,
        "Counterweight mass [kg]": m_w,
        "Pitch arm length [m]": Lh,
        "Arm length [m]": La,
        "Counterweight arm length [m]": Lw,
        "Gravitational acceleration [m.s-2]": g,
        "Elevation inertia [kg.m2]": 0.91,
        "Pitch inertia [kg.m2]": 0.0364,
        "Travel inertia [kg.m2]": 2 * m_f * La**2 + 2 * m_f * Lh**2 + m_w * Lw**2,
        "Gravity torque [N.m]": g * (Lw * m_w - 2 * La * m_f),
    }


def quanser_helicopter_rhs(t, x, u, p):
    """Laboratory helicopter. State: elevation, pitch, rotation, then their rates."""
    Kf, La = p["Propeller force constant [N.V-1]"], p["Arm length [m]"]
    total = Kf * La * (u[0] + u[1])
    gravity = p["Gravity torque [N.m]"]
    return [
        x[3],
        x[4],
        x[5],
        (total * np.cos(x[1]) - gravity) / p["Elevation inertia [kg.m2]"],
        Kf * p["Pitch arm length [m]"] / p["Pitch inertia [kg.m2]"] * (u[0] - u[1]),
        -total * np.sin(x[1]) / p["Travel inertia [kg.m2]"],
    ]


def quanser_helicopter() -> tuple[NonlinearModel, StateSpace]:
    """Return the nonlinear laboratory helicopter and the linear model of jMPC."""
    p = quanser_helicopter_parameters()
    m_f, m_w = p["Helicopter mass [kg]"] / 2, p["Counterweight mass [kg]"]
    La, Lh = p["Arm length [m]"], p["Pitch arm length [m]"]
    Lw, Kf = p["Counterweight arm length [m]"], p["Propeller force constant [N.V-1]"]
    A, B, C = np.zeros((6, 6)), np.zeros((6, 2)), np.eye(3, 6)
    A[0, 3] = A[1, 4] = A[2, 5] = 1
    A[5, 1] = -p["Gravity torque [N.m]"] / p["Travel inertia [kg.m2]"]
    B[3] = La * Kf / (m_w * Lw**2 + 2 * m_f * La**2)
    B[4] = 0.5 * Kf / m_f / Lh * np.array([1, -1])
    hover = 0.5 * p["Gravity torque [N.m]"] / (La * Kf)
    model = StateSpace(A, B, C, u_op=[hover, hover], x_op=np.zeros(6))
    return NonlinearModel(quanser_helicopter_rhs, C, p), model
