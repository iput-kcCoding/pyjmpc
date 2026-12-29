"""All examples of jMPC. Each function returns a simulation that is ready to run."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from pyjmpc.examples import documentation, embedded, linear, nonlinear
from pyjmpc.simulation import Simulation

EXAMPLES: dict[str, Callable[[], Simulation]] = {
    "linear/oscillatory-siso": linear.oscillatory_siso,
    "linear/rossiter-mimo": linear.rossiter_mimo,
    "linear/cessna": linear.cessna,
    "linear/helicopter": linear.helicopter,
    "linear/wood-berry": linear.wood_berry,
    "linear/quadruple-tank": linear.quadruple_tank,
    "linear/quadcopter": linear.quadcopter,
    "nonlinear/helicopter": nonlinear.helicopter,
    "nonlinear/quadruple-tank": nonlinear.quadruple_tank,
    "nonlinear/inverted-pendulum": nonlinear.inverted_pendulum,
    "nonlinear/reactor": nonlinear.stirred_tank_reactor,
    "nonlinear/distillation": nonlinear.distillation_column,
    "documentation/quadruple-tank": documentation.quadruple_tank,
    "documentation/quadruple-tank-disturbed": partial(
        documentation.quadruple_tank, disturbed=True
    ),
    "documentation/quadruple-tank-no-estimator": partial(
        documentation.quadruple_tank, disturbed=True, with_estimator=False
    ),
    "documentation/servo-untuned": partial(documentation.servomechanism, tuned=False),
    "documentation/servo": documentation.servomechanism,
    "documentation/helicopter": documentation.helicopter,
    "documentation/helicopter-nonlinear": partial(
        documentation.helicopter, nonlinear_plant=True
    ),
    "documentation/reactor": documentation.stirred_tank_reactor,
    "documentation/distillation": documentation.distillation_column,
    "embedded/laboratory-helicopter": embedded.laboratory_helicopter,
}

__all__ = ["EXAMPLES"]
