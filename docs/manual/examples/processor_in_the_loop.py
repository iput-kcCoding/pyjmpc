from pyjmpc.codegen import ProcessorInTheLoop, generate_code
from pyjmpc.examples import EXAMPLES

simulation = EXAMPLES["embedded/laboratory-helicopter"]()
controller = simulation.controller
code = generate_code(controller, "single", simulation.solve(), simulation)

# Rehearsal: main_pil.c runs in a process of this computer
device = ProcessorInTheLoop.on_this_computer(controller, code, "helicopter_pil")
# With a board, use its serial port instead:
#   import serial
#   port = serial.Serial("/dev/ttyACM0", 921600, timeout=2)
#   device = ProcessorInTheLoop(controller, port, port, "single")
result = simulation.solve(controller=device)
device.close()
print(f"Longest step: {1e6 * result.solve_time.max():.0f} us")
