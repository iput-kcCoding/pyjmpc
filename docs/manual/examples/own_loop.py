import numpy as np

import pyjmpc as jmpc

model = jmpc.TransferFunction([2], [0.7, 0.2, 1]).to_discrete(0.1)
controller = jmpc.ModelPredictiveController(model, 20, 5, [0.5], [1.0])


def read_sensor(state):
    """Stand in for the driver of the real sensor."""
    return model.C @ state


state = np.zeros(model.n_states)
controller.reset()
for k in range(50):
    y = read_sensor(state)
    action = controller.step(y, setpoint=[1.0])
    if not action.success:
        print(f"Sample {k}: {action.status.name}")
    state = model.A @ state + model.B @ action.u  # replace by writing the actuator
print(f"Output after 5 s: {read_sensor(state)[0]:.4f}")
