from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pyjmpc.solvers import ExitFlag


@dataclass
class SimulationResult:
    """
    Closed loop trajectories, with one row per sample and in plant units.

    Row 0 is the initial condition. Row ``k + 1`` holds the input that the controller
    computed at sample ``k`` and the state and output that follow from it.

    Attributes
    ----------
    time : numpy.ndarray
        Time, in ``time_unit``.
    setpoint : numpy.ndarray
        Setpoints of the controlled outputs.
    u, du : numpy.ndarray
        All inputs, and the changes of the manipulated ones.
    plant_output, plant_state, model_output, model_state : numpy.ndarray
        Trajectories of the plant and of the internal model.
    status, iterations, solve_time : numpy.ndarray
        Solver statistics, time in seconds.
    mode : str
        ``"python"`` or ``"compiled"``.
    time_unit : str
        Unit of the time axis.
    """

    time: np.ndarray
    setpoint: np.ndarray
    u: np.ndarray
    du: np.ndarray
    plant_output: np.ndarray
    plant_state: np.ndarray
    model_output: np.ndarray
    model_state: np.ndarray
    status: np.ndarray
    iterations: np.ndarray
    solve_time: np.ndarray
    mode: str
    input_labels: list[str] = field(default_factory=list)
    output_labels: list[str] = field(default_factory=list)
    measured_outputs: np.ndarray = field(default_factory=lambda: np.arange(0))
    controlled_outputs: np.ndarray = field(default_factory=lambda: np.arange(0))
    time_unit: str = "s"

    def __post_init__(self):
        self._series = {f"Time [{self.time_unit}]": self.time}
        for i, label in enumerate(self.input_labels):
            self._series[label] = self.u[:, i]
        for i, label in enumerate(self.output_labels):
            self._series[f"Model: {label}"] = self.model_output[:, i]
        for i, output in enumerate(self.controlled_outputs):
            label = self.output_labels[output]
            self._series[f"Setpoint: {label}"] = self.setpoint[:, i]
        for i, output in enumerate(self.measured_outputs):
            self._series[self.output_labels[output]] = self.plant_output[:, i]
        self._series["QP iterations"] = self.iterations
        self._series["Solve time [s]"] = self.solve_time

    def keys(self) -> list[str]:
        """Names that can be used as ``result[name]``."""
        return list(self._series)

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self._series[name]
        except KeyError:
            raise KeyError(f"{name!r}. Available: {', '.join(self._series)}") from None

    def summary(self) -> dict[str, float]:
        """
        Solver statistics of the run.

        Returns
        -------
        dict
            Iterations, failures and the mean, 99th percentile and maximum time.
        """
        time = 1e6 * self.solve_time[1:]
        active = self.status[1:] != ExitFlag.UNCONSTRAINED
        return {
            "Samples": len(time),
            "Samples with active constraints": int(np.sum(active)),
            "QP iterations in total": int(np.sum(self.iterations)),
            "QP iterations per sample, maximum": int(np.max(self.iterations)),
            "QP failures": int(np.sum(self.status < 0)),
            "Mean solve time [us]": float(np.mean(time)),
            "99th percentile solve time [us]": float(np.percentile(time, 99)),
            "Maximum solve time [us]": float(np.max(time)),
        }

    def to_csv(self, path: str) -> None:
        """Write all series to a CSV file whose header holds names and units."""
        header = ",".join(f'"{name}"' for name in self._series)
        data = np.column_stack(list(self._series.values()))
        np.savetxt(path, data, delimiter=",", header=header, comments="")
