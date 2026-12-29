from pyjmpc.codegen import CompiledController, generate_code, verify_code
from pyjmpc.examples import EXAMPLES

simulation = EXAMPLES["embedded/laboratory-helicopter"]()
controller = simulation.controller
result = simulation.solve()

# With a result, the code contains a test that replays the simulation
code = generate_code(controller, "single", result, simulation)
print(code.memory)
print(verify_code(code, "helicopter_code"))

# The same code as a shared library, in the loop with the simulated plant
compiled = simulation.solve(controller=CompiledController(controller, "single"))
difference = abs(compiled.plant_output - result.plant_output).max()
print(f"Largest difference of the outputs: {difference:.1e} rad")
