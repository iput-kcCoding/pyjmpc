"""Chapter 14: a block diagram with a valve that moves in steps."""

from __future__ import annotations

from bookutils import record

# snippet: blocks
import numpy as np
from pyjmpc.blocks import BlockDiagram, ControllerBlock, Function, PlantBlock, Source
from pyjmpc.examples import EXAMPLES

simulation = EXAMPLES["linear/oscillatory-siso"]()


def run(step, setpoint=simulation.setpoint, n=200):
    diagram = BlockDiagram(sample_time=0.1)
    diagram.add(
        Source("setpoint", setpoint),
        ControllerBlock("mpc", simulation.controller),
        Function("valve", lambda u: step * np.round(u / step), ["u"]),
        PlantBlock("plant", simulation.plant),
    )
    diagram.connect("setpoint", "mpc.setpoint")
    diagram.connect("plant.y", "mpc.yp")
    diagram.connect("mpc.u", "valve.u")
    diagram.connect("valve", "plant.u")
    return diagram.run(n)["plant.y"][:, 0]
# snippet: end


values = {}
for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
    y = run(step, np.full(1500, 0.66), 1500)
    values[step] = [float(np.ptp(y[a:a + 200])) for a in (800, 1300)]
record("ch14_blocks", peak_to_peak_at_80_and_130_s=values)
