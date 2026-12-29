from __future__ import annotations

import ctypes
import struct
import subprocess
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

import numpy as np

from pyjmpc.codegen.generator import GeneratedCode, generate_code
from pyjmpc.compiler import build_shared_library, run_compiler
from pyjmpc.controller import ControlAction, ModelPredictiveController
from pyjmpc.exceptions import CodeGenerationError
from pyjmpc.solvers import ExitFlag


class _Info(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int), ("iterations", ctypes.c_int)]


class CompiledController:
    """
    Generated C code of a controller, loaded into Python (software in the loop).

    It has the same ``step`` and ``reset`` methods as the original controller.

    Parameters
    ----------
    controller : :class:`ModelPredictiveController`
        The controller to translate.
    precision : str, optional
        ``"double"`` or ``"single"``. Default follows the controller.
    """

    def __init__(
        self, controller: ModelPredictiveController, precision: str | None = None
    ):
        self.controller = controller
        self.code = generate_code(controller, precision)
        sources = {k: v for k, v in self.code.files.items() if k.startswith("mpc_")}
        self._library = build_shared_library(sources, self.code.flags)
        single = self.code.precision == "single"
        self._dtype = np.dtype(np.float32 if single else np.float64)
        pointer = np.ctypeslib.ndpointer(self._dtype, flags="C_CONTIGUOUS")
        self._library.mpc_step.argtypes = [*[pointer] * 4, ctypes.POINTER(_Info)]
        self._library.mpc_step.restype = None
        for name in ("mpc_get_model_output", "mpc_get_model_state"):
            getattr(self._library, name).argtypes = [pointer]
        self.reset()

    def reset(self) -> None:
        """Return to the initial state."""
        self._library.mpc_init()
        self._u = self.controller.u0.astype(float)

    def step(self, y, setpoint, disturbance=None) -> ControlAction:
        """Compute the input, see :meth:`ModelPredictiveController.step`."""
        model = self.controller.model
        y = np.ascontiguousarray(y, dtype=self._dtype).ravel()
        r = np.ascontiguousarray(setpoint, dtype=self._dtype).ravel()
        if disturbance is None or np.size(disturbance) == 0:
            disturbance = np.append(model.u_op[model.measured_disturbances], 0.0)
        d = np.ascontiguousarray(disturbance, dtype=self._dtype).ravel()
        if y.size != model.measured_outputs.size or r.size != self.controller.Fr.shape[1]:
            raise CodeGenerationError("Wrong number of measurements or setpoints")
        u = np.empty(model.manipulated_inputs.size, dtype=self._dtype)
        info = _Info()
        start = perf_counter()
        self._library.mpc_step(y, r, d, u, ctypes.byref(info))
        elapsed = perf_counter() - start
        deviation = u - model.u_op[model.manipulated_inputs]
        du, self._u = deviation - self._u, deviation
        return ControlAction(u, du, ExitFlag(info.status), info.iterations, elapsed)

    def _read(self, name: str, size: int) -> np.ndarray:
        values = np.empty(size, dtype=self._dtype)
        getattr(self._library, name)(values)
        return values

    @property
    def model_output(self) -> np.ndarray:
        return self._read("mpc_get_model_output", self.controller.model.n_outputs)

    @property
    def model_state(self) -> np.ndarray:
        return self._read("mpc_get_model_state", self.controller.model.n_states)


class ProcessorInTheLoop:
    """
    Controller that runs on another processor behind a byte stream.

    The protocol is described in ``main_pil.c`` of the generated code. The stream may be
    a ``serial.Serial`` object of pyserial or the pipes of a process on this computer.

    Parameters
    ----------
    controller : :class:`ModelPredictiveController`
        The controller that the generated code belongs to.
    reader, writer : binary file object
        Streams from and to the processor. They may be the same object.
    precision : str, optional
        Number format of the generated code.
    """

    def __init__(
        self,
        controller: ModelPredictiveController,
        reader: BinaryIO,
        writer: BinaryIO,
        precision: str = "single",
    ):
        self.controller = controller
        self._reader, self._writer = reader, writer
        self._dtype = np.dtype("<f4" if precision == "single" else "<f8")
        self._process: subprocess.Popen | None = None

    @classmethod
    def on_this_computer(
        cls,
        controller: ModelPredictiveController,
        code: GeneratedCode,
        directory: str | Path,
    ) -> ProcessorInTheLoop:
        """
        Build ``main_pil.c`` and run it in a process of its own.

        Use this to test the protocol before the hardware is connected.
        """
        directory = code.write(directory)
        sources = ["main_pil.c", "mpc_controller.c", "mpc_qp.c", "mpc_data.c"]
        arguments = ["-std=c99", "-O2", *code.flags, *sources, "-lm", "-o", "mpc_pil"]
        run_compiler(arguments, directory)
        process = subprocess.Popen(
            [str(directory.resolve() / "mpc_pil")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self = cls(controller, process.stdout, process.stdin, code.precision)
        self._process = process
        return self

    def close(self) -> None:
        """Stop the process started by :meth:`on_this_computer`."""
        if self._process is not None:
            self._process.stdin.close()
            self._process.wait(timeout=5)
            self._process.stdout.close()
            self._process = None

    def _receive(self, size: int) -> bytes:
        data = b""
        while len(data) < size:
            part = self._reader.read(size - len(data))
            if not part:
                raise CodeGenerationError("The processor stopped answering")
            data += part
        return data

    def reset(self) -> None:
        """Initialise the controller on the processor."""
        self._writer.write(b"I")
        self._writer.flush()
        if self._receive(1) != b"R":
            raise CodeGenerationError("Unexpected answer from the processor")
        self._u = self.controller.u0.astype(float)
        size = self.controller.model.n_outputs, self.controller.model.n_states
        self.model_output, self.model_state = (
            np.full(size[0], np.nan),
            np.full(size[1], np.nan),
        )

    def step(self, y, setpoint, disturbance=None) -> ControlAction:
        """Send one sample and wait for the input."""
        model = self.controller.model
        parts = [y, setpoint]
        if model.measured_disturbances.size:
            parts.append(disturbance)
        data = b"".join(np.asarray(p, dtype=self._dtype).tobytes() for p in parts)
        self._writer.write(b"S" + data)
        self._writer.flush()
        size = model.manipulated_inputs.size
        u = np.frombuffer(self._receive(size * self._dtype.itemsize), self._dtype)
        status, iterations, microseconds = struct.unpack("<iii", self._receive(12))
        deviation = u - model.u_op[model.manipulated_inputs]
        du, self._u = deviation - self._u, deviation
        return ControlAction(u, du, ExitFlag(status), iterations, 1e-6 * microseconds)
