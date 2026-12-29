"""Regenerate the figures of the manual from the package."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyjmpc.examples import documentation, linear, nonlinear
from pyjmpc.examples.diagrams import closed_loop_diagram, pendulum_demo
from pyjmpc.plotting import (
    HelicopterAnimation,
    PendulumAnimation,
    ReactorAnimation,
    ScrollPlot,
    compare_results,
    plot_result,
    plot_timing,
)

FIGURES = Path(__file__).parents[1] / "figures"


def save(figure, name: str) -> None:
    """Write one figure as PDF."""
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Write all figures."""
    simulation = linear.oscillatory_siso()
    result = simulation.solve()
    save(plot_result(simulation.controller, result, detail=True), "siso_detail")
    save(plot_result(simulation.controller, result), "siso")
    save(plot_timing(result), "siso_timing")
    simulation = nonlinear.stirred_tank_reactor()
    save(plot_result(simulation.controller, simulation.solve()), "reactor")
    results = {
        "with estimator": documentation.quadruple_tank(True).solve(),
        "without": documentation.quadruple_tank(True, False).solve(),
    }
    save(compare_results(results), "tank_estimator")

    demo = pendulum_demo()
    recorded = demo.solve()
    view = PendulumAnimation()
    k = 20
    view.draw(recorded.time[k], *recorded.plant_output[k], recorded.setpoint[k, 0])
    save(view.figure, "animation_pendulum")
    view = HelicopterAnimation()
    view.draw(12.0, 0.35, 0.6, -0.4)
    save(view.figure, "animation_helicopter")
    view = ReactorAnimation()
    view.draw(3.0, 0.42, 365.0, 312.0)
    save(view.figure, "animation_reactor")

    plot = ScrollPlot(["Cart position [m]", "Cart force [N]"], window=6)
    simulation = nonlinear.inverted_pendulum()
    diagram = closed_loop_diagram(simulation)

    def show(k, signals):
        if k >= 0:
            values = [signals["plant.y"][0], signals["controller.u"][0]]
            plot.update(k * diagram.sample_time, values)

    diagram.run(150, callback=show)
    save(plot.figure, "scroll")


if __name__ == "__main__":
    main()
