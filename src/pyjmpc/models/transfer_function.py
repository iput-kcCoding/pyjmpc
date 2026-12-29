from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import tf2ss

from pyjmpc.exceptions import ModelError
from pyjmpc.models.state_space import StateSpace, zero_order_hold


class TransferFunction:
    """
    Continuous transfer function matrix with dead time.

    Parameters
    ----------
    numerator, denominator : sequence
        Polynomial coefficients, highest power first. For a multivariable system pass
        a nested list ``[output][input]`` of polynomials.
    delay : array_like, optional
        Dead time [s] from each input to each output.

    Examples
    --------
    >>> import pyjmpc
    >>> model = pyjmpc.TransferFunction([2], [0.7, 0.2, 1]).to_discrete(0.1)
    >>> model.n_states
    2
    """

    def __init__(
        self,
        numerator: Sequence,
        denominator: Sequence,
        delay: ArrayLike | None = None,
    ):
        if np.ndim(numerator[0]) == 0:
            numerator, denominator = [[numerator]], [[denominator]]
        self.numerator = [[np.atleast_1d(p) for p in row] for row in numerator]
        self.denominator = [[np.atleast_1d(p) for p in row] for row in denominator]
        self.n_outputs, self.n_inputs = len(self.numerator), len(self.numerator[0])
        shape = (self.n_outputs, self.n_inputs)
        for rows in (self.numerator, self.denominator):
            if len(rows) != shape[0] or any(len(row) != shape[1] for row in rows):
                raise ModelError("Numerator and denominator sizes do not match")
        delay = np.zeros(shape) if delay is None else np.asarray(delay, dtype=float)
        self.delay = np.broadcast_to(delay, shape).copy()
        if np.any(self.delay < 0):
            raise ModelError("A dead time cannot be negative")

    def _channel(self, i: int, j: int) -> tuple[np.ndarray, ...]:
        numerator, denominator = self.numerator[i][j], self.denominator[i][j]
        if len(np.trim_zeros(numerator, "f")) > len(np.trim_zeros(denominator, "f")):
            raise ModelError(f"Channel ({i}, {j}) is improper")
        A, B, C, D = tf2ss(numerator, denominator)
        if A.shape == (1, 1) and not B.any():
            # SciPy returns one idle state for a pure gain
            A, B, C = np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0))
        return A, B, C, float(np.ravel(D)[0])

    def to_state_space(self) -> StateSpace:
        """Realise the system without dead time as a continuous state space model."""
        if np.any(self.delay > 0):
            raise ModelError("A continuous model cannot hold dead time, use to_discrete")
        return self._assemble(None)

    def to_discrete(self, sample_time: float) -> StateSpace:
        """
        Discretise with a zero order hold and absorb the dead time into states.

        Dead time that is not a multiple of the sample time is exact, because the
        input that acts within a step is split at the switching instant. Direct
        feedthrough is allowed: the output is sampled just before the input changes, so
        it depends on the previous input, which becomes a state.

        Parameters
        ----------
        sample_time : float
            Sample time [s].

        Returns
        -------
        :class:`StateSpace`
            Discrete model. The first states belong to the channels, the last ones are
            past inputs.
        """
        if sample_time <= 0:
            raise ModelError("The sample time must be positive")
        return self._assemble(sample_time)

    def _assemble(self, sample_time: float | None) -> StateSpace:
        channels, feedthrough = [], []
        for j in range(self.n_inputs):
            for i in range(self.n_outputs):
                A, B, C, D = self._channel(i, j)
                if sample_time is None:
                    if D != 0:
                        raise ModelError("Direct feedthrough needs a discrete model")
                    channels.append((i, j, A, [(0, B)], C))
                    continue
                # Rounding guards against 0.3 / 0.1 = 2.9999999999999996
                ratio = round(self.delay[i, j] / sample_time, 9)
                whole = int(np.floor(ratio))
                rest = (ratio - whole) * sample_time
                Ad, Bd = zero_order_hold(A, B, sample_time)
                if rest == 0:
                    taps = [(whole, Bd)]
                else:
                    A_new, B_new = zero_order_hold(A, B, sample_time - rest)
                    _, B_old = zero_order_hold(A, B, rest)
                    taps = [(whole, B_new), (whole + 1, A_new @ B_old)]
                channels.append((i, j, Ad, taps, C))
                if D != 0:
                    feedthrough.append((i, j, whole, D))
        order = sum(channel[2].shape[0] for channel in channels)
        length = np.zeros(self.n_inputs, dtype=int)
        for _, j, _, taps, _ in channels:
            length[j] = max(length[j], *(tap for tap, _ in taps))
        for _, j, whole, _ in feedthrough:
            length[j] = max(length[j], whole + 1)
        start = order + np.concatenate([[0], np.cumsum(length)[:-1]])
        n = order + int(length.sum())
        A = np.zeros((n, n))
        B = np.zeros((n, self.n_inputs))
        C = np.zeros((self.n_outputs, n))
        row = 0
        for i, j, Ad, taps, Cd in channels:
            rows = slice(row, row + Ad.shape[0])
            A[rows, rows] = Ad
            C[i, rows] = Cd[0]
            for tap, Bd in taps:
                if tap == 0:
                    B[rows, j] += Bd[:, 0]
                else:
                    A[rows, start[j] + tap - 1] += Bd[:, 0]
            row = rows.stop
        for i, j, whole, D in feedthrough:
            C[i, start[j] + whole] += D
        for j in range(self.n_inputs):
            if length[j]:
                B[start[j], j] = 1
            for tap in range(1, length[j]):
                A[start[j] + tap, start[j] + tap - 1] = 1
        return StateSpace(A, B, C, sample_time=sample_time or 0.0)
