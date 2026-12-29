import numpy as np

import pyjmpc as jmpc


def rhs(t, x, u, p):
    """Level of a tank with a valve at the outlet [cm]."""
    outflow = p["Outlet area [cm2]"] * np.sqrt(2 * 981 * max(x[0], 0))
    return [(u[0] - outflow) / p["Tank area [cm2]"]]


parameters = {"Tank area [cm2]": 50.0, "Outlet area [cm2]": 0.2}
plant = jmpc.NonlinearModel(rhs, output=[[1.0]], parameters=parameters, x0=[5.0])

# Linearise at the level that a flow of 40 cm3/s maintains
model = plant.linearise(u_op=[40.0]).to_discrete(sample_time=5.0)
print("Operating point:", model.x_op, "cm")
controller = jmpc.ModelPredictiveController(
    model.with_initial_state([5.0]),
    prediction_horizon=20,
    control_horizon=4,
    input_weights=[0.1],
    output_weights=[1.0],
    constraints=jmpc.Constraints(inputs=[[0, 60, 20]], outputs=[[0, 25]]),
    estimator_gain=model.kalman_gain(),
)
result = jmpc.Simulation(controller, plant, 120, setpoint=[18.0]).solve()
print(f"Level after 10 min: {result.plant_output[-1, 0]:.3f} cm")
