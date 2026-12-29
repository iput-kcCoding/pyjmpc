"""Chapter 10: code generation for the laboratory helicopter."""

from __future__ import annotations

import tempfile

import numpy as np
from bookutils import record

folder = tempfile.mkdtemp()
# snippet: embed
from pyjmpc.codegen import CompiledController, generate_code, verify_code
from pyjmpc.examples import EXAMPLES

simulation = EXAMPLES["embedded/laboratory-helicopter"]()
controller = simulation.controller
result = simulation.solve()
code = generate_code(controller, "single", result, simulation)
print(code.memory)                 # constants and static variables in bytes
print(verify_code(code, folder))   # compiles the code and runs its self-test
in_loop = simulation.solve(controller=CompiledController(controller, "single"))
print(np.abs(in_loop.plant_output - result.plant_output).max())
# snippet: end
record("ch10_embed", memory=code.memory,
       difference_in_the_loop=np.abs(in_loop.plant_output - result.plant_output).max())
