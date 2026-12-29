from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from pyjmpc.controller import ModelPredictiveController
from pyjmpc.exceptions import ModelError
from pyjmpc.models import NonlinearModel, StateSpace


class Block(ABC):
    """
    One element of a :class:`BlockDiagram`.

    Subclasses list their ports in ``inputs`` and ``outputs``. A block whose outputs
    depend on its inputs in the same sample must set ``feedthrough`` to True.

    Parameters
    ----------
    name : str
        Unique name in the diagram.
    """

    inputs: Sequence[str] = ()
    outputs: Sequence[str] = ("y",)
    feedthrough = True

    def __init__(self, name: str):
        self.name = name

    def reset(self) -> None:
        """Return to the initial state."""

    @abstractmethod
    def output(self, k: int, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Compute the outputs at sample ``k``."""

    def update(self, k: int, inputs: dict[str, np.ndarray]) -> None:
        """Advance the state from sample ``k`` to ``k + 1``."""


class Source(Block):
    """
    Signal from a table with one row per sample (``From Workspace``).

    Parameters
    ----------
    name : str
        Name of the block.
    values : array_like
        The table. After its end the last row is held.
    preview : int, optional
        Number of rows to send at once, starting with the current one. A controller with
        look ahead needs the setpoints of its whole prediction horizon.
    """

    feedthrough = False

    def __init__(self, name: str, values: ArrayLike, preview: int = 1):
        super().__init__(name)
        self.preview = preview
        table = np.asarray(values, dtype=float)
        self.values = table[:, None] if table.ndim == 1 else np.atleast_2d(table)

    def output(self, k, inputs):
        rows = np.minimum(np.arange(k, k + self.preview), len(self.values) - 1)
        return {"y": self.values[rows].ravel()}


class Function(Block):
    """
    Static function of any number of signals (``Sum``, ``Gain``, ``Mux``, ...).

    Parameters
    ----------
    name : str
        Name of the block.
    function : callable
        Receives one array per input and returns an array.
    inputs : sequence of str
        Names of the input ports.
    """

    def __init__(
        self, name: str, function: Callable[..., ArrayLike], inputs: Sequence[str]
    ):
        super().__init__(name)
        self.function, self.inputs = function, tuple(inputs)

    def output(self, k, inputs):
        value = self.function(*(inputs[port] for port in self.inputs))
        return {"y": np.atleast_1d(np.asarray(value, dtype=float))}


class ControllerBlock(Block):
    """
    ``Discrete MPC Controller`` block.

    Inputs are ``yp``, ``setpoint`` and, if the model has measured disturbances,
    ``disturbance``. Outputs are ``u``, ``du``, ``ym``, ``xm``, ``iterations``,
    ``status`` and ``time``.

    Parameters
    ----------
    name : str
        Name of the block.
    controller : :class:`ModelPredictiveController`
        The controller. A compiled controller can be used as well.
    """

    outputs = ("u", "du", "ym", "xm", "iterations", "status", "time")

    def __init__(self, name: str, controller: ModelPredictiveController):
        super().__init__(name)
        self.controller = controller
        model = getattr(controller, "controller", controller).model
        has_disturbance = model.measured_disturbances.size > 0
        self.inputs = ("yp", "setpoint", *(["disturbance"] if has_disturbance else []))

    def reset(self) -> None:
        self.controller.reset()

    def output(self, k, inputs):
        action = self.controller.step(
            inputs["yp"], inputs["setpoint"], inputs.get("disturbance")
        )
        return {
            "u": np.asarray(action.u, dtype=float),
            "du": np.asarray(action.du, dtype=float),
            "ym": np.asarray(self.controller.model_output, dtype=float),
            "xm": np.asarray(self.controller.model_state, dtype=float),
            "iterations": np.array([action.iterations]),
            "status": np.array([int(action.status)]),
            "time": np.array([action.solve_time]),
        }


class PlantBlock(Block):
    """
    ``Discrete LTI Plant`` or ``Continuous ODE Plant`` block.

    Parameters
    ----------
    name : str
        Name of the block.
    plant : :class:`StateSpace` or :class:`NonlinearModel`
        The plant. Its input is held between the samples.
    sample_time : float, optional
        Sample time [s], needed for a nonlinear plant.
    """

    inputs = ("u",)
    outputs = ("y", "x")
    feedthrough = False

    def __init__(
        self,
        name: str,
        plant: StateSpace | NonlinearModel,
        sample_time: float | None = None,
    ):
        super().__init__(name)
        self.plant = plant
        if isinstance(plant, NonlinearModel) and not sample_time:
            raise ModelError("A nonlinear plant needs the sample time of the diagram")
        self.sample_time = sample_time
        self.reset()

    def reset(self) -> None:
        self.x = self.plant.x0.copy()

    def output(self, k, inputs):
        if isinstance(self.plant, StateSpace):
            y = self.plant.C @ self.x
        else:
            y = self.plant.output(self.x, np.zeros(1))
        return {"y": y, "x": self.x.copy()}

    def update(self, k, inputs):
        if isinstance(self.plant, StateSpace):
            self.x, _ = self.plant.step(self.x, inputs["u"])
        else:
            self.x, _ = self.plant.step(self.x, inputs["u"], self.sample_time)


class BlockDiagram:
    """
    Blocks and signals at one common sample time.

    This replaces the Simulink models of jMPC in the simplest useful way. Each sample
    first computes all outputs in the order of the signal flow and then advances all
    states. Loops without a state (algebraic loops) are rejected.

    Parameters
    ----------
    sample_time : float
        Sample time [s].
    """

    def __init__(self, sample_time: float):
        self.sample_time = sample_time
        self.blocks: dict[str, Block] = {}
        self.wires: dict[tuple[str, str], tuple[str, str]] = {}

    def add(self, *blocks: Block) -> None:
        """Add blocks to the diagram."""
        for block in blocks:
            if block.name in self.blocks:
                raise ModelError(f"A block named {block.name!r} exists already")
            self.blocks[block.name] = block

    def _port(self, name: str, direction: str) -> tuple[str, str]:
        block, _, port = name.partition(".")
        if block not in self.blocks:
            raise ModelError(f"Unknown block {block!r}")
        ports = getattr(self.blocks[block], direction)
        port = port or (ports[0] if ports else "")
        if port not in ports:
            raise ModelError(f"Block {block!r} has no port {port!r}, only {tuple(ports)}")
        return block, port

    def connect(self, source: str, target: str) -> None:
        """
        Connect an output to an input.

        Parameters
        ----------
        source, target : str
            ``"block.port"``. Without a port the first one is used.
        """
        end = self._port(target, "inputs")
        if end in self.wires:
            raise ModelError(f"Input {target!r} is connected already")
        self.wires[end] = self._port(source, "outputs")

    def _order(self) -> list[Block]:
        for block in self.blocks.values():
            for port in block.inputs:
                if (block.name, port) not in self.wires:
                    raise ModelError(f"Input {block.name}.{port} is not connected")
        order: list[Block] = []
        waiting = dict(self.blocks)
        while waiting:
            done = {block.name for block in order}
            ready = [
                block
                for block in waiting.values()
                if not block.feedthrough
                or all(self.wires[block.name, port][0] in done for port in block.inputs)
            ]
            if not ready:
                raise ModelError(f"Algebraic loop through {', '.join(waiting)}")
            order += ready
            for block in ready:
                del waiting[block.name]
        return order

    def run(
        self,
        n_samples: int,
        callback: Callable[[int, dict[str, np.ndarray]], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Simulate the diagram from its initial state.

        Parameters
        ----------
        n_samples : int
            Number of samples.
        callback : callable, optional
            Called with the sample number and all signals, for example to update a
            :class:`pyjmpc.plotting.ScrollPlot`.

        Returns
        -------
        dict
            One table per output, with keys ``"block.port"``, and ``"Time [s]"``.
        """
        order = self._order()
        for block in order:
            block.reset()
        log: dict[str, list[np.ndarray]] = {}
        for k in range(n_samples):
            signals: dict[str, np.ndarray] = {}

            def gather(block, signals=signals):
                wires = ((port, self.wires[block.name, port]) for port in block.inputs)
                return {port: signals[f"{name}.{out}"] for port, (name, out) in wires}

            for block in order:
                values = gather(block) if block.feedthrough else {}
                for port, value in block.output(k, values).items():
                    signals[f"{block.name}.{port}"] = value
            for block in order:
                block.update(k, gather(block))
            for name, value in signals.items():
                log.setdefault(name, []).append(value)
            if callback is not None:
                callback(k, signals)
        tables = {name: np.array(values) for name, values in log.items()}
        return {"Time [s]": np.arange(n_samples) * self.sample_time} | tables
