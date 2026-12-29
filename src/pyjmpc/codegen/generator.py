from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pyjmpc.c_source import read_template
from pyjmpc.compiler import run_compiler
from pyjmpc.controller import ModelPredictiveController
from pyjmpc.exceptions import CodeGenerationError
from pyjmpc.simulation import Simulation, SimulationResult

LIBRARY_FILES = (
    "mpc_types.h",
    "mpc_qp.h",
    "mpc_qp.c",
    "mpc_controller.h",
    "mpc_controller.c",
)
_ENGINES = {"mehrotra": "mpc_qp_mehrotra", "wright": "mpc_qp_wright"}


@dataclass
class GeneratedCode:
    """
    Generated C sources and their memory use.

    Attributes
    ----------
    files : dict
        File names and contents.
    precision : str
        ``"double"`` or ``"single"``.
    memory : dict
        Size of the constant data, of the static variables and of the controller [byte].
        The program code and the stack are not included.
    """

    files: dict[str, str]
    precision: str
    memory: dict[str, int] = field(default_factory=dict)

    @property
    def flags(self) -> list[str]:
        """Compiler flags that select the number format."""
        return ["-DMPC_SINGLE"] if self.precision == "single" else []

    def write(self, directory: str | Path) -> Path:
        """Write all files to a directory, which is created if necessary."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in self.files.items():
            (directory / name).write_text(text, encoding="utf-8")
        return directory


def generate_code(
    controller: ModelPredictiveController,
    precision: str | None = None,
    result: SimulationResult | None = None,
    simulation: Simulation | None = None,
    test_threshold: float | None = None,
) -> GeneratedCode:
    """
    Generate a stand alone C99 controller (``embed`` in jMPC).

    The code uses static memory only and calls no library function except ``sqrt``,
    ``fabs`` and ``memcpy``/``memset``.

    Parameters
    ----------
    controller : :class:`ModelPredictiveController`
        The controller. Its solver must be one of the interior point solvers.
    precision : str, optional
        ``"double"`` or ``"single"``. Default follows the controller.
    result, simulation : optional
        A simulation and its result. If given, a test programme that replays the
        measurements and a processor in the loop programme are added.
    test_threshold : float, optional
        Largest accepted difference between the recorded and the computed input. Default
        is 1e-6 in double precision, and 2 % of the largest input in single precision.

    Returns
    -------
    :class:`GeneratedCode`
        The source files.
    """
    options = controller.options
    if precision is None:
        precision = "single" if options.single_precision else "double"
    if precision not in ("single", "double"):
        raise CodeGenerationError("precision must be 'single' or 'double'")
    solver = options.solver.lower().removeprefix("compiled").strip() or "mehrotra"
    if solver not in _ENGINES:
        raise CodeGenerationError(f"No C code exists for solver {options.solver!r}")
    header, source, memory = _data_files(controller, precision, _ENGINES[solver])
    files = {name: read_template(name) for name in LIBRARY_FILES}
    files |= {"mpc_data.h": header, "mpc_data.c": source}
    flag = " -DMPC_SINGLE" if precision == "single" else ""
    targets = "libmpc.a"
    if result is not None and simulation is not None:
        if test_threshold is None:
            largest = np.abs(result.u[:, controller.model.manipulated_inputs]).max()
            test_threshold = 1e-6 if precision == "double" else 0.02 * largest
        files["mpc_test_data.h"] = _test_data(simulation, result, test_threshold)
        files["main_test.c"] = read_template("main_test.c")
        files["main_pil.c"] = read_template("main_pil.c")
        targets += " mpc_test mpc_pil"
    files["Makefile"] = _MAKEFILE.format(flag=flag, targets=targets)
    return GeneratedCode(files, precision, memory)


_MAKEFILE = """\
CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra{flag}
OBJECTS = mpc_controller.o mpc_qp.o mpc_data.o

all: {targets}

libmpc.a: $(OBJECTS)
\tar rcs $@ $^

mpc_test: main_test.o libmpc.a
\t$(CC) $(CFLAGS) -o $@ $^ -lm

mpc_pil: main_pil.o libmpc.a
\t$(CC) $(CFLAGS) -o $@ $^ -lm

clean:
\trm -f *.o libmpc.a mpc_test mpc_pil

.PHONY: all clean
"""


def _number(value: float, precision: str) -> str:
    if np.isposinf(value) or np.isneginf(value):
        # No measurement or input of a real plant reaches this value
        value = np.copysign(1e30, value)
    text = f"{float(value):.9g}" if precision == "single" else repr(float(value))
    if not any(c in text for c in ".en"):
        text += ".0"
    return text + ("F" if precision == "single" else "")


def _array(name: str, value: np.ndarray, precision: str) -> str:
    numbers = [_number(v, precision) for v in np.asarray(value).ravel()]
    lines = [", ".join(numbers[i : i + 6]) for i in range(0, len(numbers), 6)]
    body = ",\n    ".join(lines)
    return f"const real_t {name}[{len(numbers)}] = {{\n    {body}}};\n"


def _data_files(controller: ModelPredictiveController, precision: str, solver: str):
    model, options = controller.model, controller.options
    manipulated, disturbances = model.manipulated_inputs, model.measured_disturbances
    measured = model.measured_outputs
    n, m = model.n_states, manipulated.size
    sizes = {
        "MPC_N_STATES": n,
        "MPC_N_OUTPUTS": model.n_outputs,
        "MPC_N_AUGMENTED": n + model.n_outputs,
        "MPC_N_MANIPULATED": m,
        "MPC_N_DISTURBANCES": disturbances.size,
        "MPC_N_MEASURED": measured.size,
        "MPC_N_SETPOINT": controller.Fr.shape[1],
        "MPC_N_VARIABLES": controller.n_variables,
        "MPC_N_CONSTRAINTS": controller.n_constraints,
        "MPC_WARM_START": int(options.warm_start),
        "MPC_INPUT_LIMITS": int(controller.has_input_limits),
        "MPC_ITERATION_LIMIT": options.max_iterations,
        "MPC_QP_SOLVER": solver,
    }
    tolerance = options.tolerance or (1e-4 if precision == "single" else 1e-6)
    arrays: Mapping[str, np.ndarray] = {
        "mpc_A_model": controller.A_model,
        "mpc_Bu_model": controller.Bu_model,
        "mpc_Bd_model": controller.Bd_model,
        "mpc_L": controller.L,
        "mpc_H": controller.H,
        "mpc_H_inv": controller.H_inv,
        "mpc_f0": controller.f0,
        "mpc_Fx": controller.Fx,
        "mpc_Fd": controller.Fd,
        "mpc_Fr": controller.Fr,
        "mpc_A": controller.A,
        "mpc_b0": controller.b0,
        "mpc_Bx": controller.Bx,
        "mpc_Bu": controller.Bu,
        "mpc_Bd": controller.Bd,
        "mpc_dx0": controller.dx0,
        "mpc_x0": model.x0 - model.x_op,
        "mpc_u0": controller.u0,
        "mpc_u_op": model.u_op[manipulated],
        "mpc_d_op": model.u_op[disturbances],
        "mpc_x_op": model.x_op,
        "mpc_y_op": model.y_op[measured],
        "mpc_y_op_full": model.y_op,
        "mpc_u_min": controller.u_limits[:, 0],
        "mpc_u_max": controller.u_limits[:, 1],
        "mpc_du_max": controller.u_limits[:, 2],
    }
    # C99 has no arrays of length zero, and the code does not use them
    arrays = {name: value for name, value in arrays.items() if np.size(value)}
    header = [
        "/* Sizes and constants of the controller, generated by pyjmpc. */",
        "#ifndef MPC_DATA_H",
        "#define MPC_DATA_H",
        "",
        '#include "mpc_types.h"',
        "",
        *(f"#define {name} {value}" for name, value in sizes.items()),
        f"#define MPC_TOLERANCE {_number(tolerance, precision)}",
        f"#define MPC_SAMPLE_TIME {_number(controller.sample_time, precision)}",
        "",
        f"extern const int mpc_measured[{measured.size}];",
        *(f"extern const real_t {k}[{np.size(v)}];" for k, v in arrays.items()),
        "",
        "#endif",
        "",
    ]
    indices = ", ".join(str(i) for i in measured)
    source = [
        "/* Controller data, generated by pyjmpc. */",
        '#include "mpc_data.h"',
        "",
        f"const int mpc_measured[{measured.size}] = {{{indices}}};",
        *(_array(name, value, precision) for name, value in arrays.items()),
    ]
    n_z, n_c, n_d = controller.n_variables, controller.n_constraints, disturbances.size
    variables = 2 * (n + model.n_outputs) + n + m + 2 * n_z + 2 * n_d
    if n_c:
        variables += 3 * n_c + n_z + n_z**2 + 3 * n_z + 6 * n_c
    size = 4 if precision == "single" else 8
    memory = {
        "Constants [byte]": size * sum(int(np.size(v)) for v in arrays.values()),
        "Static variables [byte]": size * variables,
    }
    memory["Total [byte]"] = sum(memory.values())
    return "\n".join(header), "\n".join(source), memory


def _test_data(simulation: Simulation, result: SimulationResult, threshold: float) -> str:
    controller = simulation.controller
    model, T = controller.model, simulation.n_samples
    # Predicted state increment and output with which each sample starts
    increment = np.zeros((T, controller.A_model.shape[0]))
    increment[0] = controller.dx0
    increment[1:, : model.n_states] = np.diff(result.model_state, axis=0)[: T - 1]
    increment[1:, model.n_states :] = result.model_output[1:T] - model.y_op
    manipulated = controller.model.manipulated_inputs
    if controller.options.look_ahead:
        Np = controller.prediction_horizon
        setpoint = np.array([simulation.setpoint[k : k + Np].ravel() for k in range(T)])
    else:
        setpoint = simulation.setpoint[:T]
    disturbance = simulation.measured_disturbance[:T]
    if disturbance.shape[1] == 0:
        disturbance = np.zeros((T, 1))
    tables = {
        "test_y": ("real_t", result.plant_output[:T]),
        "test_setpoint": ("real_t", setpoint),
        "test_disturbance": ("real_t", disturbance),
        "test_increment": ("real_t", increment),
        "test_u_old": ("real_t", result.u[:T, manipulated]),
        "test_u": ("double", result.u[1 : T + 1, manipulated]),
    }
    lines = [
        "/* Recorded closed loop, generated by pyjmpc. */",
        f"#define TEST_SAMPLES {T}",
        f"#define TEST_THRESHOLD {float(threshold)!r}",
    ]
    for name, (kind, table) in tables.items():
        rows = ",\n".join(
            "    {" + ", ".join(repr(float(v)) for v in row) + "}" for row in table
        )
        lines.append(f"static const {kind} {name}[{T}][{table.shape[1]}] = {{\n{rows}}};")
    return "\n".join(lines) + "\n"


def verify_code(code: GeneratedCode, directory: str | Path) -> str:
    """
    Compile the generated test programme with all warnings and run it.

    Parameters
    ----------
    code : :class:`GeneratedCode`
        Code that was generated with a simulation result.
    directory : str or Path
        Where to write and build the files.

    Returns
    -------
    str
        Report of the test programme.
    """
    import subprocess

    if "main_test.c" not in code.files:
        raise CodeGenerationError("Generate the code with a simulation result first")
    directory = code.write(directory)
    sources = ["main_test.c", "mpc_controller.c", "mpc_qp.c", "mpc_data.c"]
    warnings = ["-Wall", "-Wextra", "-Werror", "-pedantic"]
    run_compiler(
        ["-std=c99", "-O2", *warnings, *code.flags, *sources, "-lm", "-o", "mpc_test"],
        directory,
    )
    program = str(directory.resolve() / "mpc_test")
    result = subprocess.run([program], capture_output=True, text=True)
    if result.returncode:
        raise CodeGenerationError(f"The generated code failed its test:\n{result.stdout}")
    return result.stdout
