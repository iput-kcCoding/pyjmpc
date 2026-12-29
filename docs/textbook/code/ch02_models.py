"""Chapter 2: discretisation, dead time and linearisation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from bookutils import BLUE, GREEN, INK, MUTE, ORANGE, WIDTH, record, save

from pyjmpc.examples import plants
from pyjmpc.models import StateSpace, TransferFunction


def discretisation() -> None:
    """Compare the zero order hold with the Euler method."""
    # snippet: zoh
    continuous = StateSpace([[0, 1], [-1 / 0.7, -0.2 / 0.7]], [[0], [1 / 0.7]], [[2, 0]])
    exact = continuous.to_discrete(sample_time=0.5)
    euler_A = np.eye(2) + 0.5 * continuous.A
    print(np.abs(np.linalg.eigvals(exact.A)))  # damped, like the plant
    print(np.abs(np.linalg.eigvals(euler_A)))  # outside the unit circle
    # snippet: end
    euler = StateSpace(euler_A, 0.5 * continuous.B, continuous.C, sample_time=0.5)
    fine = continuous.to_discrete(0.01).step_response(1200)[:, 0, 0]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.2))
    axes[0].plot(np.arange(1201) * 0.01, fine, color=MUTE, lw=1, label="continuous")
    for model, colour, label in ((exact, BLUE, "zero order hold"), (euler, ORANGE, "Euler")):
        y = model.step_response(24)[:, 0, 0]
        axes[0].plot(np.arange(25) * 0.5, y, "o", ms=3.5, color=colour, label=label)
    axes[0].set(xlabel="Time [s]", title="Step response, $T_s=0.5$ s", ylim=(-3, 11))
    axes[0].legend(ncol=1, loc="upper left")

    # A dead time of 0.37 s sampled every 0.25 s is exact at the samples
    system = TransferFunction([2], [0.7, 0.2, 1], delay=0.37)
    model = system.to_discrete(0.25)
    y = model.step_response(40)[:, 0, 0]
    time = np.arange(41) * 0.25
    reference = np.interp(time - 0.37, np.arange(1201) * 0.01, fine, left=0)
    axes[1].plot(np.arange(1201) * 0.01 + 0.37, fine, color=MUTE, lw=1, label="exact")
    axes[1].plot(time, y, "o", ms=3.5, color=BLUE, label="discrete model")
    axes[1].set(xlabel="Time [s]", title="Dead time 0.37 s, $T_s=0.25$ s", xlim=(0, 10))
    axes[1].legend()
    figure.tight_layout(pad=0.5)
    save(figure, "discretisation")
    record(
        "ch02_discretisation",
        exact_radius=np.abs(np.linalg.eigvals(exact.A)).max(),
        euler_radius=np.abs(np.linalg.eigvals(euler_A)).max(),
        dead_time_states=model.n_states,
        dead_time_error=np.abs(y - reference).max(),
    )


def reactor_equilibria() -> None:
    """Steady states of the reactor and the poles of its linearisation."""
    plant, u_op, _ = plants.reactor()
    p = plant.parameters
    heat = p["Heat capacity [J.g-1.K-1]"] * p["Density [g.m-3]"]
    temperature = np.linspace(300, 400, 401)
    E_R = p["Activation energy [J.mol-1]"] / p["Gas constant [J.mol-1.K-1]"]
    k = p["Rate constant [min-1]"] * np.exp(-E_R / temperature)
    c = u_op[0] / (1 + k)
    ua = p["Heat transfer coefficient times area [J.min-1.K-1]"] / (heat * 100)
    generated = p["Heat of reaction [J.mol-1]"] / heat * k * c
    jacket = temperature - (u_op[1] - temperature + generated) / ua
    poles = []
    for T, concentration, Tc in zip(temperature, c, jacket, strict=True):
        A = plant.linearise([1, 350, Tc], [concentration, T]).A
        poles.append(np.linalg.eigvals(A).real.max())
    poles = np.array(poles)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True)
    unstable = poles > 0
    axes[0].plot(np.where(unstable, np.nan, jacket), temperature, color=BLUE, label="stable")
    axes[0].plot(np.where(unstable, jacket, np.nan), temperature, color=ORANGE, label="unstable")
    axes[0].plot(300, 350, "o", color=INK, ms=4)
    axes[0].annotate("operating point", (300, 350), (303, 341), fontsize=7.5)
    axes[0].set(
        xlabel="Jacket temperature [K]", ylabel="Reactor temperature [K]",
        title="Steady states",
    )
    axes[0].legend(loc="lower right")
    axes[1].plot(poles, temperature, color=GREEN)
    axes[1].axvline(0, color=MUTE, lw=0.8)
    axes[1].plot(np.interp(350, temperature, poles), 350, "o", color=INK, ms=4)
    axes[1].set(xlabel="Largest real part of the poles [1/min]", title="Linearisation")
    figure.tight_layout(pad=0.5)
    save(figure, "reactor_equilibria")
    A = plant.linearise(u_op, [0.5, 350]).A
    inside = temperature[unstable]
    record(
        "ch02_reactor",
        A=A,
        poles=[str(np.round(v, 3)) for v in np.linalg.eigvals(A)],
        unstable_from=inside.min(),
        unstable_to=inside.max(),
        jacket_range_multiple=[jacket[unstable].min(), jacket[unstable].max()],
        jacket_at_350=float(np.interp(350, temperature, jacket)),
    )


if __name__ == "__main__":
    discretisation()
    reactor_equilibria()
