"""Chapters 15 and 16: figures of the fast charging study, from its stored results."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from bookutils import BLUE, GREEN, INK, MUTE, ORANGE, WIDTH, YELLOW, record, save

from pyjmpc.battery import ChargingModel

DEFAULT = Path(__file__).parents[1] / "data"
RESULTS = Path(os.environ.get("CHARGING_RESULTS", DEFAULT))
STYLE = {
    "Linear MPC": (BLUE, "-"),
    "Nonlinear MPC (acados)": (ORANGE, "--"),
    "CC-CV 6.48 A": (GREEN, "-"),
    "CC-CV 3.40 A (datasheet)": (YELLOW, "-"),
}


def cell() -> None:
    """Open-circuit voltage and resistances of the cell model."""
    model = ChargingModel()
    soc = np.linspace(0.02, 1, 300)
    ocv, r_0, r_1, r_2, _, _ = model.lookup()(soc)
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0))
    axes[0].plot(soc, ocv)
    axes[0].set(title="Open-circuit voltage [V]", xlabel="SOC")
    for r, label in ((r_0, "$R_0$"), (r_1, "$R_1$"), (r_2, "$R_2$")):
        axes[1].plot(soc, 1e3 * r, label=label)
    axes[1].set(title="Resistance at 25 °C [mΩ]", xlabel="SOC", ylim=(0, 60))
    axes[1].legend(ncol=3, columnspacing=0.8, handlelength=1.2, loc="upper center")
    slope = np.gradient(ocv, soc)
    axes[2].plot(soc, slope)
    axes[2].axvline(0.5, color=MUTE, ls="--", lw=0.9)
    axes[2].set(title="Slope of the voltage [V]", xlabel="SOC", ylim=(0, 4))
    figure.tight_layout(pad=0.5)
    save(figure, "cell")
    record("ch15_cell", slope_at_half=float(np.interp(0.5, soc, slope)),
           slope_min_max=[float(slope[(soc > 0.1) & (soc < 0.9)].min()),
                          float(slope[(soc > 0.1) & (soc < 0.9)].max())])


def charging() -> None:
    """Closed loops for the nominal and for the wrong model."""
    data = np.load(RESULTS / "closed_loops.npz")
    for case in ("nominal", "mismatch"):
        figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.6), sharex=True)
        for name, (colour, line) in STYLE.items():
            time, soc, current, voltage, temperature = data[f"{case}/{name}"].T
            end = int(np.argmax(soc >= 0.8)) + 1
            if temperature.max() > 200:
                temperature = temperature - 273.15
            for axis, series in zip(axes.flat, (current, voltage, temperature, soc), strict=True):
                axis.plot(time[:end] / 60, series[:end], color=colour, ls=line, label=name)
        for axis, title, limit in zip(
            axes.flat, ("Charge current [A]", "Cell voltage [V]", "Cell temperature [°C]", "SOC"),
            (7.73, 4.2, 45, None), strict=True):
            axis.set_title(title)
            if limit:
                axis.axhline(limit, color=INK, ls=":", lw=1)
        for axis in axes[1]:
            axis.set_xlabel("Time [min]")
        axes[1, 1].legend(loc="lower right", fontsize=7)
        figure.tight_layout(pad=0.5)
        save(figure, f"charging_{case}")


def plating() -> None:
    """Anode potential that the electrochemical model predicts for two profiles."""
    data = np.load(RESULTS / "dfn.npz")
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    for key in data:
        name = key.split("/")[1]
        time, soc, _, voltage, dfn_voltage, anode = data[key].T
        colour = STYLE[name][0]
        axes[0].plot(soc, voltage, color=colour, label=name)
        axes[0].plot(soc, dfn_voltage, color=colour, ls="--")
        axes[1].plot(soc, 1e3 * anode, color=colour, label=name)
    axes[1].axhline(0, color=INK, ls=":", lw=1)
    axes[0].set(title="Voltage [V], dashed: electrochemical", xlabel="SOC")
    axes[1].set(title="Anode potential at the separator [mV]", xlabel="SOC", ylim=(-50, 120))
    axes[1].legend()
    figure.tight_layout(pad=0.5)
    save(figure, "plating")


def timing() -> None:
    """Computing time against the horizon."""
    entries = {}
    for part in ("short", "long"):
        entries |= json.loads((RESULTS / f"timing_{part}.json").read_text())["Results"]
    print(json.dumps(entries)[:700])
    names = {
        "Linear, blocks, Python": (GREEN, "Linear, 6 blocks, Python"),
        "Linear, blocks, C": (BLUE, "Linear, 6 blocks, C"),
        "Linear, all moves, C": (ORANGE, "Linear, all moves, C"),
        "acados, partial condensing HPIPM": (YELLOW, "Nonlinear, acados"),
    }
    figure, axis = plt.subplots(figsize=(0.7 * WIDTH, 2.4))
    rows = [line.split(" & ") for line in
            (Path(__file__).parents[1] / "tables/study_timing.tex").read_text().splitlines()]
    for key, (colour, label) in names.items():
        N = [int(r[0]) for r in rows if r[1] == key]
        axis.loglog(N, [float(r[2]) for r in rows if r[1] == key], "o-", ms=3, color=colour, label=label)
        axis.loglog(N, [float(r[3]) for r in rows if r[1] == key], ls=":", color=colour, lw=1)
    axis.set(xlabel="Prediction horizon", title="Computing time [µs], mean (line) and 99 % (dotted)",
             xticks=[10, 20, 30, 60], xticklabels=["10", "20", "30", "60"])
    axis.minorticks_off()
    axis.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    save(figure, "timing")


if __name__ == "__main__":
    cell()
    charging()
    plating()
    timing()
