from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline

from pyjmpc.battery.parameters import LG_M50, read_table
from pyjmpc.models import NonlinearModel

GAS_CONSTANT = 8.314462618

STATE_NAMES = (
    "SOC",
    "RC1 voltage [V]",
    "RC2 voltage [V]",
    "Cell temperature [K]",
    "Charge current [A]",
)
OUTPUT_NAMES = ("Charge current", "Cell voltage", "Cell temperature")
OUTPUT_UNITS = ("A", "V", "K")

_RC_NAMES = (
    "Ohmic resistance [Ohm]",
    "RC1 resistance [Ohm]",
    "RC2 resistance [Ohm]",
    "RC1 capacitance [F]",
    "RC2 capacitance [F]",
)


class ChargingModel:
    """
    Thevenin cell with two RC pairs, one temperature and a first order charger.

    The current is positive on charge. It is a state, because the charger needs a moment
    to follow its command. The voltage therefore does not depend directly on the input,
    as the controller requires.

    Parameters
    ----------
    parameters : mapping, optional
        Values that replace those of ``LG_M50``.
    """

    def __init__(self, parameters: Mapping[str, float] | None = None):
        changes = dict(parameters or {})
        unknown = set(changes) - set(LG_M50)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        self.parameters = LG_M50 | changes
        table = read_table("ocv_lgm50.csv")
        self.tables = [(table["SOC"], table["Open-circuit voltage [V]"])]
        table, grid = read_table("rc_lgm50.csv"), np.linspace(0, 1, 41)
        soc = np.clip(grid, table["SOC"][0], table["SOC"][-1])
        for name in _RC_NAMES:
            # A monotone interpolant first, so that the smooth spline does not overshoot
            smooth = PchipInterpolator(table["SOC"], np.log(table[name]))
            self.tables.append((grid, np.exp(smooth(soc))))

    def lookup(self) -> Callable[[Any], list]:
        """Return ``f(soc)`` with open-circuit voltage and RC values, for NumPy."""
        splines = [make_interp_spline(x, y, k=3) for x, y in self.tables]
        return lambda soc: [s(np.clip(soc, 0, 1)) for s in splines]

    def lookup_casadi(self) -> Callable[[Any], list]:
        """Return the same function for CasADi expressions."""
        import casadi

        splines = [casadi.interpolant("table", "bspline", [x], y) for x, y in self.tables]
        return lambda soc: [s(casadi.fmin(casadi.fmax(soc, 0), 1)) for s in splines]

    def equations(self, x, u, lookup, exp=np.exp) -> tuple[list, list]:
        """
        Evaluate the model, with numbers or with symbols.

        Parameters
        ----------
        x : sequence
            State of charge, two RC voltages [V], temperature [K] and current [A].
        u : object
            Commanded charge current [A].
        lookup : callable
            Result of :meth:`lookup` or :meth:`lookup_casadi`.
        exp : callable, optional
            Exponential function that belongs to the type of ``x``.

        Returns
        -------
        tuple of list
            State derivative, and the outputs current, voltage and temperature.
        """
        p = self.parameters
        soc, v_1, v_2, temperature, current = x[0], x[1], x[2], x[3], x[4]
        activation = p["Resistance activation energy [J.mol-1]"] / GAS_CONSTANT
        factor = p["Resistance scale"] * exp(
            activation * (1 / temperature - 1 / p["Reference temperature [K]"])
        )
        ocv, r_0, r_1, r_2, c_1, c_2 = lookup(soc)
        r_0, r_1, r_2 = r_0 * factor, r_1 * factor, r_2 * factor
        # Reversible heat is neglected
        heating = r_0 * current**2 + v_1**2 / r_1 + v_2**2 / r_2
        cooling = p["Cell cooling conductance [W.K-1]"] * (
            temperature - p["Ambient temperature [K]"]
        )
        heat_capacity = (
            p["Cell mass [kg]"] * p["Cell specific heat capacity [J.kg-1.K-1]"]
        )
        rhs = [
            current / (3600 * p["Cell capacity [A.h]"]),
            current / c_1 - v_1 / (r_1 * c_1),
            current / c_2 - v_2 / (r_2 * c_2),
            (heating - cooling) / heat_capacity,
            (u - current) / p["Charger time constant [s]"],
        ]
        voltage = ocv + r_0 * current + v_1 + v_2
        return rhs, [current, voltage, temperature]

    def initial_state(self, soc: float) -> np.ndarray:
        """Return the state of a rested cell at ambient temperature."""
        return np.array([soc, 0, 0, self.parameters["Ambient temperature [K]"], 0.0])

    def plant(self, soc: float) -> NonlinearModel:
        """
        Build the plant for :class:`pyjmpc.Simulation`.

        Parameters
        ----------
        soc : float
            Initial state of charge.
        """
        lookup = self.lookup()
        return NonlinearModel(
            lambda t, x, u, p: self.equations(x, u[0], lookup)[0],
            lambda t, x, u, p: self.equations(x, 0.0, lookup)[1],
            x0=self.initial_state(soc),
            method="LSODA",
        )
