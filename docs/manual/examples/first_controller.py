import numpy as np

import pyjmpc as jmpc
from pyjmpc.plotting import plot_result

# 1. Model: 2 / (0.7 s^2 + 0.2 s + 1), sampled every 0.1 s
model = jmpc.TransferFunction([2], [0.7, 0.2, 1]).to_discrete(sample_time=0.1)

# 2. Controller: one input and one output, each with its limits
limits = jmpc.Constraints(
    inputs=[[-np.inf, np.inf, 0.2]],  # minimum, maximum, largest change per sample
    outputs=[[-np.inf, 2]],  # minimum, maximum
)
controller = jmpc.ModelPredictiveController(
    model,
    prediction_horizon=8,
    control_horizon=[4, 2, 2],
    input_weights=[0.5],
    output_weights=[0.5],
    constraints=limits,
    estimator_gain=model.kalman_gain(),
)
print(controller)

# 3. Simulation: the setpoint steps down to 0.5 and up again
setpoint = np.ones(200)
setpoint[74:150] = 0.5
result = jmpc.Simulation(controller, model, 200, setpoint).solve()

# 4. Results
for name, value in result.summary().items():
    print(f"{name}: {value:.4g}")
result.to_csv("first_controller.csv")
plot_result(controller, result, detail=True).savefig("first_controller.pdf")
