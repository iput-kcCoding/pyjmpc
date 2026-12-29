"""Counterparts of the Simulink models of jMPC."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pyjmpc.blocks import BlockDiagram, ControllerBlock, Function, PlantBlock, Source
from pyjmpc.controller import Constraints
from pyjmpc.examples import nonlinear
from pyjmpc.models import StateSpace
from pyjmpc.simulation import Simulation


def closed_loop_diagram(simulation: Simulation) -> BlockDiagram:
    """
    Draw a simulation as a block diagram.

    This is ``jMPC_simulink.mdl`` for a linear plant and ``jMPC_simulinkNL.mdl`` for a
    nonlinear plant.

    Parameters
    ----------
    simulation : :class:`pyjmpc.Simulation`
        Supplies the controller, the plant and all signals.
    """
    controller, plant = simulation.controller, simulation.plant
    model, Ts = controller.model, controller.sample_time
    manipulated, measured = model.manipulated_inputs, model.measured_disturbances

    def plant_input(u, d):
        value = np.empty(model.n_inputs)
        value[manipulated], value[measured] = u, d
        return value

    look_ahead = controller.options.look_ahead
    preview = controller.prediction_horizon if look_ahead else 1
    diagram = BlockDiagram(Ts)
    # A disturbance of sample k acts on the output that is measured at sample k + 1
    noise = np.vstack(
        [np.zeros((1, model.measured_outputs.size)), simulation.output_disturbance]
    )
    diagram.add(
        Source("setpoint", simulation.setpoint, preview),
        Source("disturbance", simulation.measured_disturbance),
        Source("load", simulation.input_disturbance),
        Source("noise", noise),
        ControllerBlock("controller", controller),
        Function("inputs", plant_input, ["u", "d"]),
        Function("actuator", np.add, ["u", "load"]),
        PlantBlock("plant", plant, None if isinstance(plant, StateSpace) else Ts),
        Function("sensor", np.add, ["y", "noise"]),
    )
    diagram.connect("plant.y", "sensor.y")
    diagram.connect("noise", "sensor.noise")
    diagram.connect("sensor", "controller.yp")
    diagram.connect("setpoint", "controller.setpoint")
    if measured.size:
        diagram.connect("disturbance", "controller.disturbance")
    diagram.connect("controller.u", "inputs.u")
    diagram.connect("disturbance", "inputs.d")
    diagram.connect("inputs", "actuator.u")
    diagram.connect("load", "actuator.load")
    diagram.connect("actuator", "plant.u")
    return diagram


def pendulum_demo() -> Simulation:
    """Pendulum with the settings of ``InvPend.mdl``."""
    simulation = nonlinear.inverted_pendulum()
    controller = simulation.controller.with_changes(
        constraints=Constraints(
            inputs=[[-10, 10, 3]],
            outputs=[[-5, 5], [-np.pi / 4, np.pi / 4]],
            soft_weights=[np.inf, 5e3],
        )
    )
    return Simulation(controller, simulation.plant, 400, simulation.setpoint)


def helicopter_demo() -> Simulation:
    """Helicopter with the settings of ``ThreeDOFHeli.mdl``."""
    simulation = nonlinear.helicopter()
    controller = simulation.controller.with_changes(
        constraints=Constraints(
            outputs=[[-0.48, 0.48], [-np.pi, np.pi], [-0.8, 0.8]],
            soft_weights=[np.inf, np.inf, 5e3],
        )
    )
    return Simulation(controller, simulation.plant, 250, simulation.setpoint)


def reactor_demo() -> Simulation:
    """Reactor with the settings of ``CSTR_Model.mdl``."""
    simulation = nonlinear.stirred_tank_reactor(20)
    controller = simulation.controller.with_changes(
        constraints=Constraints(inputs=[[150, 450, 20]], outputs=[[0, 3], [250, 450]])
    )
    return Simulation(
        controller,
        simulation.plant,
        350,
        simulation.setpoint,
        measured_disturbance=simulation.measured_disturbance,
    )


def animate(name: str, path: str, stride: int = 2, fps: int = 20) -> None:
    """
    Write an animation of one of the three demonstrations.

    Parameters
    ----------
    name : str
        ``"pendulum"``, ``"helicopter"`` or ``"reactor"``.
    path : str
        Name of the GIF file.
    stride : int, optional
        Show every ``stride``-th sample.
    fps : int, optional
        Frames per second.
    """
    from pyjmpc.plotting import (
        HelicopterAnimation,
        PendulumAnimation,
        ReactorAnimation,
        save_animation,
    )

    draw: Callable[[int], None]
    if name == "pendulum":
        result, view = pendulum_demo().solve(), PendulumAnimation()

        def draw(k):
            y = result.plant_output[k]
            view.draw(result.time[k], y[0], y[1], result.setpoint[k, 0])

    elif name == "helicopter":
        result, view = helicopter_demo().solve(), HelicopterAnimation()

        def draw(k):
            view.draw(result.time[k], *result.plant_output[k])

    elif name == "reactor":
        result, view = reactor_demo().solve(), ReactorAnimation()

        def draw(k):
            view.draw(result.time[k], *result.plant_output[k], result.u[k, 2])

    else:
        raise ValueError(f"Unknown animation {name!r}")
    n_frames = len(result.time) // stride
    save_animation(view.figure, lambda i: draw(i * stride), n_frames, path, fps)
