from __future__ import annotations

from importlib import resources

import numpy as np

KELVIN = 273.15

#: Parameters of one LG M50 cell. [1] datasheet, [2] identified from the PyBaMM parameter
#: set "Chen2020", [A] assumption that should be replaced by a measurement
LG_M50 = {
    "Cell capacity [A.h]": 5.1532,  # [2]
    "Cell mass [kg]": 0.068,  # [A], close to the datasheet
    "Cell specific heat capacity [J.kg-1.K-1]": 900.0,  # [A]
    "Cell cooling conductance [W.K-1]": 0.06,  # [A]
    "Ambient temperature [K]": 25.0 + KELVIN,
    "Reference temperature [K]": 25.0 + KELVIN,  # [2]
    "Resistance activation energy [J.mol-1]": 20000.0,  # [A]
    "Charger time constant [s]": 2.0,  # [A]
    "Upper voltage cut-off [V]": 4.2,  # [1]
    "Resistance scale": 1.0,
}


def read_table(name: str) -> dict[str, np.ndarray]:
    """
    Read a table of the package.

    Parameters
    ----------
    name : str
        ``"ocv_lgm50.csv"`` or ``"rc_lgm50.csv"``.

    Returns
    -------
    dict
        One array per column.
    """
    text = (resources.files("pyjmpc.battery") / "data" / name).read_text("utf-8")
    header, *rows = text.strip().splitlines()
    values = np.array([[float(v) for v in row.split(",")] for row in rows])
    return dict(zip(header.split(","), values.T, strict=True))
