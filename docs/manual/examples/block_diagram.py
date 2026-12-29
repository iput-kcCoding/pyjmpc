import numpy as np

import pyjmpc as jmpc
from pyjmpc.blocks import BlockDiagram, ControllerBlock, Function, PlantBlock, Source

model = jmpc.TransferFunction([2], [0.7, 0.2, 1]).to_discrete(0.1)
controller = jmpc.ModelPredictiveController(
    model, 20, 5, [0.5], [1.0], estimator_gain=model.kalman_gain()
)

diagram = BlockDiagram(sample_time=0.1)
diagram.add(
    Source("setpoint", np.ones(1)),
    ControllerBlock("mpc", controller),
    # A valve that sticks is easy to add as a static function
    Function("valve", lambda u: np.round(u, 1), ["u"]),
    PlantBlock("plant", model),
)
diagram.connect("setpoint", "mpc.setpoint")
diagram.connect("plant.y", "mpc.yp")
diagram.connect("mpc.u", "valve.u")
diagram.connect("valve", "plant.u")
signals = diagram.run(100)
print(sorted(signals))
print(f"Last output: {signals['plant.y'][-1, 0]:.3f}")
