from __future__ import annotations

import numpy as np
import pytest

from pyjmpc import Simulation
from pyjmpc.battery import (
    ChargingModel,
    ChargingSetup,
    ConstantCurrentConstantVoltage,
    ScheduledController,
    charging_controller,
)


@pytest.fixture(scope="module")
def cell():
    return ChargingModel()


def test_symbolic_and_numeric_equations_agree(cell):
    casadi = pytest.importorskip("casadi")
    x, u = casadi.MX.sym("x", 5), casadi.MX.sym("u")
    rhs, outputs = cell.equations(
        casadi.vertsplit(x), u, cell.lookup_casadi(), casadi.exp
    )
    function = casadi.Function("f", [x, u], [casadi.vertcat(*rhs, *outputs)])
    for soc in (0.02, 0.33, 0.97):
        point = np.array([soc, 0.02, 0.03, 310, 4.0])
        expected = np.hstack(cell.equations(point, 5.0, cell.lookup()))
        np.testing.assert_allclose(
            np.ravel(function(point, 5.0)), expected, rtol=1e-11, atol=1e-14
        )


@pytest.mark.parametrize("scheduled", [False, True])
def test_charge_respects_the_limits(cell, scheduled):
    setup = ChargingSetup()
    reference = charging_controller(cell, setup=setup)
    controller = ScheduledController(cell, [0.2, 0.5, 0.8], 0.1, setup)
    simulation = Simulation(reference, cell.plant(0.1), 480, [setup.current_limit])
    result = simulation.solve(controller=controller if scheduled else None)
    soc, (current, voltage, temperature) = result.plant_state[:, 0], result.plant_output.T
    assert (result.status >= 0).all()
    assert voltage.max() < setup.voltage_limit + 5e-3
    assert temperature.max() < setup.temperature_limit + 0.1
    assert current.max() < setup.current_limit + 1e-3
    assert soc[400] > 0.8
    # Charge balance of the cell
    charge = np.trapezoid(current, result.time) / 3600
    np.testing.assert_allclose(charge, (soc[-1] - soc[0]) * 5.1532, rtol=1e-3)


def test_constant_current_constant_voltage(cell):
    setup = ChargingSetup()
    reference = charging_controller(cell, setup=setup)
    charger = ConstantCurrentConstantVoltage(reference, 3.395)
    simulation = Simulation(reference, cell.plant(0.1), 1080, [setup.current_limit])
    voltage = simulation.solve(controller=charger).plant_output[:, 1]
    assert 4.199 < voltage.max() < 4.21


def test_unknown_parameter():
    with pytest.raises(KeyError, match="Capacity"):
        ChargingModel({"Capacity": 5})
