from __future__ import annotations

import numpy as np

from pyjmpc.plotting.style import COLOURS, INK, LIMIT, STYLE


class PendulumAnimation:
    """
    Side view of a pendulum on a cart.

    Parameters
    ----------
    length : float
        Length of the rod [m].
    track : tuple of float
        Visible part of the track [m].
    """

    def __init__(self, length: float = 0.61, track: tuple[float, float] = (-2.0, 2.0)):
        import matplotlib.pyplot as plt

        self.length = length
        with plt.rc_context(STYLE):
            self.figure, axes = plt.subplots(figsize=(6.4, 2.6))
            axes.set_aspect("equal")
            axes.set(xlim=track, ylim=(-0.2, 1.05 * length + 0.15))
            axes.set_yticks([])
            axes.set_xlabel("Cart position [m]")
            axes.grid(False)
            axes.axhline(-0.08, color=LIMIT, lw=1)
            (self._cart,) = axes.plot([], [], "s", ms=17, color=COLOURS[0])
            (self._rod,) = axes.plot([], [], "-", lw=3, color=INK)
            (self._bob,) = axes.plot([], [], "o", ms=9, color=COLOURS[1])
            (self._goal,) = axes.plot([], [], "^", ms=8, color=INK)
            self._text = axes.set_title("")

    def draw(self, time: float, position: float, angle: float, setpoint: float) -> None:
        """Show one instant. The angle [rad] is measured from the vertical."""
        tip = position + self.length * np.sin(angle), self.length * np.cos(angle)
        self._cart.set_data([position], [0])
        self._rod.set_data([position, tip[0]], [0, tip[1]])
        self._bob.set_data([tip[0]], [tip[1]])
        self._goal.set_data([setpoint], [-0.15])
        self._text.set_text(f"t = {time:5.2f} s, angle {np.degrees(angle):6.1f} deg")


class HelicopterAnimation:
    """
    Three dimensional view of the 3-DOF helicopter.

    Parameters
    ----------
    arm : float
        Length of the arm [m].
    half_width : float
        Distance from the pitch axis to a rotor [m].
    """

    def __init__(self, arm: float = 0.66, half_width: float = 0.177):
        import matplotlib.pyplot as plt

        self.arm, self.half_width = arm, half_width
        with plt.rc_context(STYLE | {"figure.constrained_layout.use": False}):
            self.figure = plt.figure(figsize=(5, 4.4))
            axes = self.figure.add_subplot(projection="3d")
            axes.set(xlim=(-0.8, 0.8), ylim=(-0.8, 0.8), zlim=(0, 1.0))
            axes.set_box_aspect((1.6, 1.6, 1.0))
            axes.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
            axes.plot([0, 0], [0, 0], [0, 0.5], color=LIMIT, lw=4)
            self._arm = axes.plot([], [], [], color=INK, lw=3)[0]
            self._body = axes.plot([], [], [], color=COLOURS[0], lw=4)[0]
            self._rotors = axes.plot([], [], [], "o", ms=11, color=COLOURS[1])[0]
            self._text = axes.set_title("")

    def draw(self, time: float, elevation: float, rotation: float, pitch: float) -> None:
        """Show one instant. All angles are in rad."""
        ce, se = np.cos(elevation), np.sin(elevation)
        cr, sr = np.cos(rotation), np.sin(rotation)
        pivot = np.array([0, 0, 0.5])
        along = np.array([ce * cr, ce * sr, se])
        side = np.array([-sr, cr, 0.0])
        up = np.cross(along, side)
        head = pivot + self.arm * along
        tail = pivot - 0.6 * self.arm * along
        beam = self.half_width * (np.cos(pitch) * side + np.sin(pitch) * up)
        rotors = np.array([head + beam, head - beam]).T
        self._arm.set_data_3d(*np.array([tail, head]).T)
        self._body.set_data_3d(*rotors)
        self._rotors.set_data_3d(*rotors)
        self._text.set_text(f"t = {time:5.1f} s")


class ReactorAnimation:
    """
    Stirred tank whose colour shows the temperature.

    Parameters
    ----------
    temperature_range : tuple of float
        Temperatures [K] at the ends of the colour scale.
    """

    def __init__(self, temperature_range: tuple[float, float] = (300.0, 400.0)):
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        with plt.rc_context(STYLE):
            self.figure, axes = plt.subplots(figsize=(4.8, 4))
            axes.set(xlim=(0, 1), ylim=(0, 1))
            axes.axis("off")
            scale = ScalarMappable(Normalize(*temperature_range), "Oranges")
            self._colour = scale.to_rgba
            self._jacket = plt.Rectangle((0.2, 0.1), 0.6, 0.62, ec=INK, lw=1.5)
            self._tank = plt.Rectangle((0.27, 0.16), 0.46, 0.56, ec=INK, lw=1.5)
            axes.add_patch(self._jacket)
            axes.add_patch(self._tank)
            axes.plot([0.5, 0.5], [0.25, 0.9], color=INK, lw=2.5)
            (self._blade,) = axes.plot([], [], color=INK, lw=4)
            self._label = axes.text(0.31, 0.52, "", ha="left", va="center")
            self._text = axes.set_title("")
            bar = self.figure.colorbar(scale, ax=axes, shrink=0.7)
            bar.set_label("Temperature [K]")

    def draw(
        self, time: float, concentration: float, temperature: float, jacket: float
    ) -> None:
        """Show one instant, with the concentration in mol.m-3 and temperatures in K."""
        self._tank.set_facecolor(self._colour(temperature))
        self._jacket.set_facecolor(self._colour(jacket))
        width = 0.13 * np.cos(4 * time)
        self._blade.set_data([0.5 - width, 0.5 + width], [0.25, 0.25])
        self._label.set_text(
            f"$C_A$ [mol/m³]\n{concentration:.3f}\n\n$T$ [K]\n{temperature:.1f}"
        )
        self._text.set_text(f"t = {time:5.2f} min, jacket {jacket:.1f} K")
