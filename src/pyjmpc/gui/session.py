from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from pyjmpc.controller import Constraints, ControllerOptions, ModelPredictiveController
from pyjmpc.exceptions import ModelError
from pyjmpc.models import StateSpace, TransferFunction


@dataclass
class Setup:
    """
    Everything the graphical interface edits (``jGUI`` in jMPC).

    ``plant`` and ``model`` are dictionaries. Continuous transfer functions have the keys
    ``numerator``, ``denominator`` and optionally ``delay``; continuous state space
    models have ``A``, ``B`` and ``C``.
    """

    name: str
    plant: dict
    model: dict
    sample_time: float = 0.1
    prediction_horizon: int = 10
    control_horizon: list[int] = field(default_factory=lambda: [5])
    input_weights: list[float] = field(default_factory=lambda: [1.0])
    output_weights: list[float] = field(default_factory=lambda: [1.0])
    input_limits: list[list[float]] = field(default_factory=list)
    output_limits: list[list[float]] = field(default_factory=list)
    soft_weight: float | None = None
    estimator: float | None = 0.8
    setpoint: list[float] = field(default_factory=lambda: [1.0])
    solver: str = "mehrotra"
    window: float = 4.0
    notes: str = ""

    def save(self, path: str | Path) -> None:
        """Write the setup to a JSON file."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Setup:
        """Read a setup from a JSON file."""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def continuous_model(description: dict) -> StateSpace | TransferFunction:
    """Create the continuous model that a dictionary describes."""
    if "numerator" in description:
        return TransferFunction(**description)
    if {"A", "B", "C"} <= set(description):
        return StateSpace(**description)
    raise ModelError("A model needs numerator and denominator, or A, B and C")


def suggest_sample_time(description: dict) -> float:
    """
    Propose a sample time [s] of a tenth of the dominant time constant.

    Parameters
    ----------
    description : dict
        A model as in :class:`Setup`.
    """
    model = continuous_model(description)
    if isinstance(model, TransferFunction):
        poles = np.concatenate([np.roots(d) for row in model.denominator for d in row])
    else:
        poles = np.linalg.eigvals(model.A)
    speeds = np.abs(poles)
    speeds = speeds[speeds > 1e-6 * max(1.0, speeds.max())]
    if speeds.size == 0:
        return 0.1
    return float(f"{0.1 / speeds.min():.1g}")


def build_controller(setup: Setup) -> tuple[StateSpace, ModelPredictiveController]:
    """
    Create the discrete plant and the controller of a setup.

    Returns
    -------
    tuple
        The plant and the controller.
    """
    plant = continuous_model(setup.plant).to_discrete(setup.sample_time)
    model = continuous_model(setup.model).to_discrete(setup.sample_time)
    if (plant.n_inputs, plant.n_outputs) != (model.n_inputs, model.n_outputs):
        raise ModelError("Plant and model have different numbers of inputs or outputs")
    gain = None
    if setup.estimator:
        gain = model.kalman_gain(Q=setup.estimator * np.eye(model.n_states))
    outputs = setup.output_limits or None
    soft = None
    if setup.soft_weight and outputs:
        limited = np.any(np.isfinite(outputs), axis=1)
        soft = np.where(limited, setup.soft_weight, np.inf)
    horizon = setup.control_horizon
    controller = ModelPredictiveController(
        model,
        setup.prediction_horizon,
        horizon[0] if len(horizon) == 1 else horizon,
        setup.input_weights,
        setup.output_weights,
        Constraints(setup.input_limits or None, outputs, soft),
        gain,
        ControllerOptions(solver=setup.solver),
    )
    return plant, controller


@dataclass
class Sample:
    """One sample of a running session, with the plan of the controller."""

    time: float
    y: np.ndarray
    u: np.ndarray
    setpoint: np.ndarray
    predicted_y: np.ndarray
    planned_u: np.ndarray
    status: int
    iterations: int


class InteractiveSession:
    """
    Closed loop that runs sample by sample while the user changes the setpoint.

    Parameters
    ----------
    setup : :class:`Setup`
        The controller and the plant.
    seed : int, optional
        Seed of the measurement noise.
    """

    def __init__(self, setup: Setup, seed: int = 0):
        self.setup = setup
        self.plant, self.controller = build_controller(setup)
        self.setpoint = np.array(setup.setpoint, dtype=float)
        controlled = self.controller.controlled_outputs
        if self.setpoint.size == self.plant.n_outputs:
            self.setpoint = self.setpoint[controlled]
        self.noise = np.zeros(self.plant.n_outputs)
        self.load = np.zeros(self.plant.n_inputs)
        self._random = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        """Return to the initial state."""
        self.controller.reset()
        self.x = self.plant.x0.copy()
        self.k = 0
        self.history: list[Sample] = []

    def step(self) -> Sample:
        """Advance the loop by one sample."""
        controller = self.controller
        noise = self.noise * self._random.standard_normal(self.noise.size)
        y = self.plant.C @ self.x + noise
        before = controller._u.copy()
        action = controller.step(y, self.setpoint)
        # Optimal moves of all blocks, spread over the horizon for the plot
        m = action.u.size
        moves = controller.last_problem["z"][: len(controller.moves) * m].reshape(-1, m)
        planned = np.zeros((controller.prediction_horizon, m))
        planned[controller.moves] = moves
        planned_u = before + np.cumsum(planned, axis=0)
        later = moves.copy()
        later[0] = 0
        predicted_y = self._predict(action, later)
        self.x, _ = self.plant.step(self.x, action.u + self.load)
        sample = Sample(
            time=self.k * controller.sample_time,
            y=y,
            u=action.u,
            setpoint=self.setpoint.copy(),
            predicted_y=predicted_y,
            planned_u=planned_u,
            status=int(action.status),
            iterations=action.iterations,
        )
        self.k += 1
        self.history.append(sample)
        return sample

    def _predict(self, action, later) -> np.ndarray:
        """Outputs over the horizon if the present plan is carried out."""
        controller, model = self.controller, self.controller.model
        dx = controller._dx.astype(float)
        outputs = [dx[model.n_states :].copy()]
        for i in range(1, controller.prediction_horizon):
            dx = controller.A_model @ dx
            if i in controller.moves:
                dx = dx + controller.Bu_model @ later[controller.moves.index(i)]
            outputs.append(dx[model.n_states :].copy())
        return np.array(outputs) + model.y_op


_INF = float("inf")

#: The demonstrations that ship with the interface of jMPC, and the first script example
EXAMPLES = {
    setup.name: setup
    for setup in (
        Setup(
            name="Oscillatory SISO system",
            plant={"numerator": [2], "denominator": [0.7, 0.2, 1]},
            model={"numerator": [2], "denominator": [0.7, 0.2, 1]},
            prediction_horizon=8,
            control_horizon=[4, 2, 2],
            input_weights=[0.5],
            output_weights=[0.5],
            input_limits=[[-_INF, _INF, 0.2]],
            output_limits=[[-_INF, 2.0]],
            estimator=1.0,
            window=8.0,
            notes="One lightly damped mode. The input may change by 0.2 per sample.",
        ),
        Setup(
            name="Minimise use of input 2",
            plant={
                "numerator": [[[1, -1], [1, 2]]],
                "denominator": [[[1, 1], [1, 4, 5]]],
            },
            model={
                "numerator": [[[1.2, -1.1], [1.5, 2.2]]],
                "denominator": [[[1.4, 1.7], [1.2, 4.4, 5.1]]],
            },
            prediction_horizon=30,
            input_weights=[0.1, 0.2],
            output_weights=[0.1],
            input_limits=[[-5, 5, 2.5], [-5, 5, 2.5]],
            output_limits=[[-5, 5]],
            notes="Two inputs, one output, with a mismatch between plant and model. "
            "Input 1 first acts in the wrong direction. With the horizon 10 of jMPC the "
            "controller does not see beyond that and drives the output away.",
        ),
        Setup(
            name="Minimise interaction",
            plant={
                "numerator": [
                    [[1, -1], [1, 2], [0.2, 1]],
                    [[0.5, -2], [0.6, 2.7], [0.3, 1.4]],
                ],
                "denominator": [
                    [[1, 1], [1, 4, 5], [1.5, 2.2]],
                    [[1, 2], [1, 2, 5], [1.1, 2.7]],
                ],
            },
            model={
                "numerator": [
                    [[1.2, -1.1], [0.3, 1], [0.2, 1]],
                    [[0.5, -2], [0.6, 2.7], [0.3, 1.4]],
                ],
                "denominator": [
                    [[1.4, 1.7], [1.2, 4.4, 5.1], [1.2, 1.2]],
                    [[1, 2], [1, 2, 5], [1.1, 2.7]],
                ],
            },
            prediction_horizon=15,
            control_horizon=[10],
            input_weights=[2, 2, 2],
            output_weights=[1, 2],
            input_limits=[[-15, 15, 1], [-_INF, _INF, _INF], [-_INF, _INF, _INF]],
            output_limits=[[-5, 5], [-5, 5]],
            setpoint=[1, -1],
            notes="Three inputs and two outputs that act on each other.",
        ),
        Setup(
            name="Mismatched dead time",
            plant={
                "numerator": [[[1, -1], [1, 2]]],
                "denominator": [[[1, 1], [1, 4, 5]]],
                "delay": [[4.1, 5]],
            },
            model={
                "numerator": [[[1.2, -1.1], [1.5, 2.2]]],
                "denominator": [[[1.4, 1.7], [1.2, 4.4, 5.1]]],
                "delay": [[4.2, 5.4]],
            },
            sample_time=0.5,
            prediction_horizon=30,
            control_horizon=[20],
            input_weights=[1, 1],
            output_weights=[1],
            input_limits=[[-5, _INF, 2.5], [-5, _INF, 2.5]],
            output_limits=[[-5, 5]],
            window=25.0,
            notes="Dead time of plant and model differ. The horizon must exceed it.",
        ),
        Setup(
            name="Jet transport aircraft",
            plant={
                "A": [
                    [-0.0558, -0.9968, 0.0802, 0.0415],
                    [0.5980, -0.1150, -0.0318, 0],
                    [-3.0500, 0.3880, -0.4650, 0],
                    [0, 0.0805, 1.0, 0],
                ],
                "B": [[0.0073, 0], [-0.4750, 0.0077], [0.1530, 0.1430], [0, 0]],
                "C": [[0, 1, 0, 0], [0, 0, 0, 1]],
            },
            model={
                "A": [
                    [-0.0558, -0.9968, 0.0802, 0.0415],
                    [0.5980, -0.1150, -0.0318, 0],
                    [-3.0500, 0.3880, -0.4650, 0],
                    [0, 0.0805, 1.0, 0],
                ],
                "B": [[0.0073, 0], [-0.4750, 0.0077], [0.1530, 0.1430], [0, 0]],
                "C": [[0, 1, 0, 0], [0, 0, 0, 1]],
            },
            sample_time=0.33,
            input_weights=[1, 1],
            output_weights=[1, 1],
            input_limits=[[-5, 5, 2.5], [-5, 5, 2.5]],
            output_limits=[[-10, 10], [-10, 10]],
            setpoint=[0, 0.2],
            window=25.0,
            notes="Mach 0.8 at 40 000 ft. Inputs: rudder, aileron. "
            "Outputs: yaw rate, bank angle.",
        ),
    )
}
