"""Apply the recorded charge currents to the Doyle-Fuller-Newman model of PyBaMM.

Run with a Python environment that contains PyBaMM. The equivalent circuit model cannot
see lithium plating, so this shows what the controller misses.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pybamm

RESULTS = Path(__file__).parent / "results"
CASES = ("nominal/Linear MPC", "nominal/CC-CV 3.40 A (datasheet)")


def main() -> None:
    """Simulate both profiles up to 80 % SOC and store voltage and anode potential."""
    recorded = np.load(RESULTS / "closed_loops.npz")
    arrays, table = {}, {}
    for case in CASES:
        time, soc, current, voltage, _ = recorded[case].T
        end = int(np.argmax(soc >= 0.8)) + 1
        time, current = time[:end], current[:end]
        parameters = pybamm.ParameterValues("Chen2020")
        parameters["Current function [A]"] = pybamm.Interpolant(
            time, -current, pybamm.t, interpolator="linear"
        )
        model = pybamm.lithium_ion.DFN()
        simulation = pybamm.Simulation(
            model, parameter_values=parameters, solver=pybamm.IDAKLUSolver()
        )
        solution = simulation.solve([0, time[-1]], t_interp=time, initial_soc=0.1)
        dfn_voltage = solution["Terminal voltage [V]"].entries
        plating = solution[
            "Negative electrode surface potential difference at separator interface [V]"
        ].entries
        n = min(len(dfn_voltage), end)
        arrays[case] = np.c_[time[:n], soc[:n], current[:n], voltage[:n]][:, :].copy()
        arrays[case] = np.c_[arrays[case], dfn_voltage[:n], plating[:n]]
        table[case] = {
            "RMS voltage difference [mV]": float(
                1e3 * np.sqrt(np.mean((dfn_voltage[:n] - voltage[:n]) ** 2))
            ),
            "Largest voltage difference [mV]": float(
                1e3 * np.abs(dfn_voltage[:n] - voltage[:n]).max()
            ),
            "Lowest anode potential [mV]": float(1e3 * plating[:n].min()),
            "Time below 0 V [min]": float((plating[:n] < 0).sum() * 5 / 60),
            "SOC at the first crossing": float(soc[:n][plating[:n] < 0][0])
            if (plating[:n] < 0).any()
            else None,
        }
    np.savez_compressed(RESULTS / "dfn.npz", **arrays)
    record = {"PyBaMM": pybamm.__version__, "Results": table}
    (RESULTS / "dfn.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
