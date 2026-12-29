"""Chapter 1: the first controller."""

from __future__ import annotations

from bookutils import overview, record, save

# snippet: first
import numpy as np
from pyjmpc import Constraints, ModelPredictiveController, Simulation, TransferFunction

model = TransferFunction([2], [0.7, 0.2, 1]).to_discrete(sample_time=0.1)
limits = Constraints(inputs=[[-np.inf, np.inf, 0.2]], outputs=[[-np.inf, 2]])
controller = ModelPredictiveController(
    model, prediction_horizon=8, control_horizon=[4, 2, 2],
    input_weights=[0.5], output_weights=[0.5],
    constraints=limits, estimator_gain=model.kalman_gain(),
)
setpoint = np.ones(200)
setpoint[74:150] = 0.5
result = Simulation(controller, model, n_samples=200, setpoint=setpoint).solve()
print(result.summary())
# snippet: end

save(overview(controller, result, 2, 1.9), "first")
record("ch01_first", H=controller.H, scale=controller.scale_H, A_rows=controller.n_constraints,
       largest_move=np.abs(result.du).max(), **result.summary())
