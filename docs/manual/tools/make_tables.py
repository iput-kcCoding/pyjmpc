"""Run the validation and write its tables for the manual and the textbook."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
PACKAGE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "pyjmpc"
sys.path.insert(0, str(PACKAGE / "tests"))
RESULTS = PACKAGE / "studies" / "fast_charging" / "results"
CASES = (
    "SISO, input limits",
    "SISO, no limits active",
    "Aircraft, three outputs",
    "Two inputs, soft limits",
    "Helicopter",
    "Unconstrained",
    "Large model",
    "Disturbances",
    "Inverted pendulum (nonlinear)",
    "Stirred tank reactor (nonlinear)",
)


def number(value: float) -> str:
    """Format a small number for LaTeX."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def references() -> list[str]:
    """Compare with the MATLAB results of jMPC."""
    from reference import load_case

    rows = []
    for case in range(1, 11):
        cells = [str(case)]
        for mode in ("python", "compiled"):
            simulation, expected = load_case(case)
            if mode == "python":
                c = simulation.controller
                size = c.model.n_states, c.prediction_horizon, c.n_variables
                cells += [*map(str, size), str(c.n_constraints)]
            result = simulation.solve(mode)
            y = np.reshape(expected["yp"], result.plant_output.shape)
            cells.append(number(np.abs(result.plant_output - y).max()))
            if mode == "compiled":
                iterations = result.iterations.sum(), int(np.sum(expected["iter"]))
                cells += [f"{iterations[0]}/{iterations[1]}"]
        rows.append(" & ".join(cells) + r" \\")
    return rows


def examples() -> list[str]:
    """Run all examples and list the size and the effort of each one."""
    from pyjmpc.examples import EXAMPLES

    rows = []
    for name, build in EXAMPLES.items():
        simulation = build()
        c = simulation.controller
        result, fast = simulation.solve(), simulation.solve("compiled")
        sizes = c.model.n_states, c.prediction_horizon, c.n_variables, c.n_constraints
        times = [1e6 * r.solve_time[1:].mean() for r in (result, fast)]
        active = int((result.status != 0).sum())
        rows.append(
            rf"\code{{{name}}} & {' & '.join(map(str, sizes))} & "
            rf"{active}/{simulation.n_samples} & {result.iterations.max()} & "
            rf"{times[0]:.0f} & {times[1]:.1f} \\"
        )
    return rows


def study() -> dict[str, list[str]]:
    """Format the tables of the battery study."""

    def load(name):
        return json.loads((RESULTS / f"{name}.json").read_text())["Results"]

    keys = ["Time to 80 % SOC [min]", "Largest voltage [V]"]
    keys += ["Largest temperature [degC]", "Failures"]

    def row(label, figures):
        t, v, T, failures = (figures[key] for key in keys)
        return rf"{label} & {t:.2f} & {v:.4f} & {T:.2f} & {failures} \\".replace("%", r"\%")

    loops = [row(k.split("/")[1], v) for k, v in load("closed_loops").items()]
    middle = len(loops) // 2
    sensitivity = load("sensitivity")
    varied = [
        row(k.split("/")[1], v) for k, v in sensitivity.items() if "nominal" in k
    ]
    varied_mismatch = [
        row(k.split("/")[1], v) for k, v in sensitivity.items() if "mismatch" in k
    ]
    timing = []
    for key, v in (load("timing_short") | load("timing_long")).items():
        horizon, name = key.split("/")
        name = name.replace("_", " ").lower().replace("acados", "acados,")
        name = name.replace("hpipm", "HPIPM").replace("python", "Python")
        name = name[0].upper() + name[1:] if not name.startswith("acados") else name
        name = name.removesuffix(", c") + ", C" if name.endswith(", c") else name
        timing.append(
            rf"{horizon} & {name} & {v['Mean time [us]']:.0f} & "
            rf"{v['99 % time [us]']:.0f} & {v['Largest time [us]']:.0f} & "
            rf"{v['Iterations, mean']:.1f} & {v['Iterations, largest']} \\"
        )
    return {
        "study_nominal": loops[:middle],
        "study_mismatch": loops[middle:],
        "study_sensitivity": varied,
        "study_sensitivity_mismatch": varied_mismatch,
        "study_timing": timing,
    }


def main() -> None:
    """Write one file per table."""
    output = ROOT / "tables"
    output.mkdir(exist_ok=True)
    tables = {"references": references(), "examples": examples()} | study()
    for name, rows in tables.items():
        (output / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
