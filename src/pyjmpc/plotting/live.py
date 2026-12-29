from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from pyjmpc.plotting.style import COLOURS, INK, LIMIT, STYLE


class ScrollPlot:
    """
    Strip chart that also shows the prediction (``ScrollPlot`` in jMPC).

    The past is drawn as a solid line, the plan of the controller as a dashed line to
    the right of the present time.

    Parameters
    ----------
    titles : sequence of str
        One panel for each title.
    window : float
        Visible time before the present [s].
    horizon : float
        Visible time after the present [s].
    limits : sequence, optional
        Pairs ``(low, high)`` of the vertical axes. Default is automatic.
    """

    def __init__(
        self,
        titles: Sequence[str],
        window: float,
        horizon: float = 0.0,
        limits: Sequence | None = None,
    ):
        import matplotlib.pyplot as plt

        self.window, self.horizon = window, horizon
        self.limits = limits or [None] * len(titles)
        self._time: list[float] = []
        self._values: list[np.ndarray] = []
        with plt.rc_context(STYLE):
            self.figure, grid = plt.subplots(
                len(titles),
                1,
                figsize=(6.4, 1 + 1.5 * len(titles)),
                sharex=True,
                squeeze=False,
            )
            self.axes = list(grid[:, 0])
            self._past, self._future, self._now = [], [], []
            for i, (axes, title) in enumerate(zip(self.axes, titles, strict=True)):
                colour = COLOURS[i % len(COLOURS)]
                axes.set_title(title)
                self._past += axes.step([], [], where="post", color=colour)
                self._future += axes.step(
                    [], [], where="post", color=INK, ls="--", lw=1.2
                )
                self._now.append(axes.axvline(0, color=LIMIT, lw=0.8))
            self.axes[-1].set_xlabel("Time [s]")

    def update(
        self,
        time: float,
        values: Sequence[float],
        predictions: Sequence[tuple[np.ndarray, np.ndarray] | None] | None = None,
    ) -> None:
        """
        Append one sample and redraw the lines.

        Parameters
        ----------
        time : float
            Present time [s].
        values : sequence of float
            One value for each panel.
        predictions : sequence, optional
            For each panel a pair of arrays (time, value), or None.
        """
        self._time.append(time)
        self._values.append(np.asarray(values, dtype=float))
        times, table = np.array(self._time), np.array(self._values)
        shown = times >= time - self.window
        predictions = predictions or [None] * len(self.axes)
        for i, axes in enumerate(self.axes):
            self._past[i].set_data(times[shown], table[shown, i])
            future = predictions[i]
            self._future[i].set_data(*(future if future is not None else ([], [])))
            self._now[i].set_xdata([time, time])
            axes.set_xlim(time - self.window, time + max(self.horizon, 1e-9))
            if self.limits[i] is not None:
                axes.set_ylim(*self.limits[i])
                continue
            visible = table[shown, i]
            if future is not None:
                visible = np.append(visible, future[1])
            low, high = float(np.min(visible)), float(np.max(visible))
            margin = 0.1 * (high - low) or 0.5
            axes.set_ylim(low - margin, high + margin)


def save_animation(
    figure, draw: Callable[[int], None], n_frames: int, path: str, fps: int = 20
) -> None:
    """
    Write a figure that changes with the frame number to a GIF file.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        The figure to record.
    draw : callable
        Function that updates the figure for a frame number.
    n_frames : int
        Number of frames.
    path : str
        Name of the GIF file.
    fps : int, optional
        Frames per second.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    animation = FuncAnimation(figure, lambda k: draw(k) or [], frames=n_frames)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=80)
