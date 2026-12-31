from __future__ import annotations

import re

import numpy as np
import pytest

from pyjmpc.codegen import ProcessorInTheLoop, generate_code, verify_code
from pyjmpc.examples import EXAMPLES
from pyjmpc.exceptions import CodeGenerationError
from pyjmpc.simulation import Simulation

# Soft limits, look ahead, measured disturbances and unmeasured outputs
NAMES = [
    "linear/oscillatory-siso",
    "linear/rossiter-mimo",
    "linear/helicopter",
    "linear/quadruple-tank",
    "nonlinear/reactor",
]


@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("name", NAMES)
def test_generated_code_passes_its_own_test(name, precision, tmp_path):
    simulation = EXAMPLES[name]()
    result = simulation.solve()
    if precision == "single" and name == "linear/rossiter-mimo":
        pytest.skip("The Hessian has a condition number of 1e7, too much for float32")
    # Single precision is compared with the scale of the inputs, up to 450 K here
    threshold = 1e-5 if precision == "double" else 3e-2 * np.abs(result.u).max()
    code = generate_code(simulation.controller, precision, result, simulation, threshold)
    assert "passed" in verify_code(code, tmp_path).lower()


def test_processor_in_the_loop_protocol(tmp_path):
    simulation = EXAMPLES["embedded/laboratory-helicopter"]()
    short = Simulation(simulation.controller, simulation.plant, 100, simulation.setpoint)
    code = generate_code(short.controller, "single", short.solve(), short)
    device = ProcessorInTheLoop.on_this_computer(short.controller, code, tmp_path)
    try:
        remote = short.solve(controller=device)
    finally:
        device.close()
    local = short.solve("compiled")
    np.testing.assert_allclose(remote.u, local.u, atol=1e-5)


def test_the_test_programme_detects_an_error(tmp_path):
    simulation = EXAMPLES["linear/oscillatory-siso"]()
    result = simulation.solve()
    result.u[20] += 0.1
    code = generate_code(simulation.controller, "double", result, simulation)
    with pytest.raises(CodeGenerationError, match="failed"):
        verify_code(code, tmp_path)


def test_no_code_for_other_solvers():
    simulation = EXAMPLES["linear/oscillatory-siso"]("hildreth")
    with pytest.raises(CodeGenerationError, match="hildreth"):
        generate_code(simulation.controller)


@pytest.mark.parametrize("seed", [0, 1, 2, 38])
def test_single_precision_is_robust_to_rounding(seed, tmp_path):
    # A change in the last digit, as between two computers, once gave a difference of 0.5
    simulation = EXAMPLES["linear/helicopter"]()
    result = simulation.solve()
    threshold = 3e-2 * np.abs(result.u).max()
    code = generate_code(simulation.controller, "single", result, simulation, threshold)
    generator = np.random.default_rng(seed)

    def change_last_digit(match):
        value = np.float32(match[1])
        neighbour = np.nextafter(value, np.float32(generator.choice([-np.inf, np.inf])))
        return f"{float(neighbour)!r}F" if value else match[0]

    number = r"(-?\d+\.\d*(?:e[-+]?\d+)?)F"
    code.files["mpc_data.c"] = re.sub(number, change_last_digit, code.files["mpc_data.c"])
    assert "0 failures" in verify_code(code, tmp_path)
