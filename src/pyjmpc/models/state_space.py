from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm, solve_discrete_are

from pyjmpc.exceptions import ModelError


def _matrix(value: ArrayLike, name: str) -> np.ndarray:
    matrix = np.atleast_2d(np.asarray(value, dtype=float))
    if matrix.ndim != 2:
        raise ModelError(f"{name} must be a matrix")
    return matrix


def _vector(value: ArrayLike | None, size: int, name: str) -> np.ndarray:
    if value is None:
        return np.zeros(size)
    vector = np.asarray(value, dtype=float).ravel()
    if vector.size != size:
        raise ModelError(f"{name} has {vector.size} elements, expected {size}")
    return vector.copy()


class StateSpace:
    """
    Linear time invariant state space model (``jSS`` in jMPC).

    A continuous model is ``dx/dt = A x + B u``, a discrete model is
    ``x[k+1] = A x[k] + B u[k]``. The output is ``y = C x``. A direct feedthrough
    from input to output is not supported, as in jMPC.

    Parameters
    ----------
    A, B, C : array_like
        System matrices.
    D : array_like, optional
        Accepted for convenience. Every element must be zero.
    sample_time : float, optional
        Sample time [s]. Zero (default) means a continuous model.
    x0 : array_like, optional
        Initial state. Default is zero.
    u_op, x_op : array_like, optional
        Operating point of a linearised model.
    """

    def __init__(
        self,
        A: ArrayLike,
        B: ArrayLike,
        C: ArrayLike,
        D: ArrayLike | None = None,
        sample_time: float = 0.0,
        x0: ArrayLike | None = None,
        u_op: ArrayLike | None = None,
        x_op: ArrayLike | None = None,
    ):
        self.A, self.B, self.C = _matrix(A, "A"), _matrix(B, "B"), _matrix(C, "C")
        n = self.A.shape[0]
        if self.A.shape != (n, n) or self.B.shape[0] != n or self.C.shape[1] != n:
            raise ModelError(
                "State space sizes do not match: "
                f"A {self.A.shape}, B {self.B.shape}, C {self.C.shape}"
            )
        if D is not None and np.any(np.asarray(D) != 0):
            raise ModelError("Direct feedthrough (a nonzero D matrix) is not supported")
        if sample_time < 0:
            raise ModelError("The sample time cannot be negative")
        self.sample_time = float(sample_time)
        self.x0 = _vector(x0, n, "x0")
        if (u_op is None) != (x_op is None):
            raise ModelError("Supply both u_op and x_op, or neither")
        self.is_linearised = u_op is not None
        self.u_op = _vector(u_op, self.n_inputs, "u_op")
        self.x_op = _vector(x_op, n, "x_op")
        self.measured_outputs = np.arange(self.n_outputs)
        self.measured_disturbances = np.arange(0)

    @property
    def n_states(self) -> int:
        return self.A.shape[0]

    @property
    def n_inputs(self) -> int:
        """Number of inputs, measured disturbances included."""
        return self.B.shape[1]

    @property
    def n_outputs(self) -> int:
        return self.C.shape[0]

    @property
    def y_op(self) -> np.ndarray:
        """Output at the operating point."""
        return self.C @ self.x_op

    @property
    def manipulated_inputs(self) -> np.ndarray:
        """Indices of the inputs that the controller may change."""
        return np.setdiff1d(np.arange(self.n_inputs), self.measured_disturbances)

    @property
    def unmeasured_outputs(self) -> np.ndarray:
        """Indices of the outputs that are predicted but not measured."""
        return np.setdiff1d(np.arange(self.n_outputs), self.measured_outputs)

    @property
    def is_discrete(self) -> bool:
        return self.sample_time > 0

    def __repr__(self) -> str:
        time = f"Ts = {self.sample_time:g} s" if self.is_discrete else "continuous"
        return (
            f"StateSpace({self.n_states} states, {self.n_inputs} inputs, "
            f"{self.n_outputs} outputs, {time})"
        )

    def copy(self) -> StateSpace:
        """Return an independent copy of the model."""
        return deepcopy(self)

    def _replace(self, **changes) -> StateSpace:
        new = self.copy()
        for name, value in changes.items():
            setattr(new, name, value)
        return new

    def with_initial_state(self, x0: ArrayLike) -> StateSpace:
        """Return a copy with another initial state."""
        return self._replace(x0=_vector(x0, self.n_states, "x0"))

    def with_operating_point(self, u_op: ArrayLike, x_op: ArrayLike) -> StateSpace:
        """
        Return a copy whose variables are deviations from an operating point.

        Parameters
        ----------
        u_op, x_op : array_like
            Input and state at which the model was linearised.
        """
        return self._replace(
            u_op=_vector(u_op, self.n_inputs, "u_op"),
            x_op=_vector(x_op, self.n_states, "x_op"),
            is_linearised=True,
        )

    @staticmethod
    def _indices(indices: Sequence[int] | int, size: int, name: str) -> np.ndarray:
        index = np.unique(np.atleast_1d(np.asarray(indices, dtype=int)))
        if index.size and (index[0] < 0 or index[-1] >= size):
            raise ModelError(f"{name} indices must lie between 0 and {size - 1}")
        return index

    def with_measured_disturbances(self, inputs: Sequence[int] | int) -> StateSpace:
        """
        Return a copy in which some inputs are measured disturbances.

        Parameters
        ----------
        inputs : sequence of int
            Zero based indices of the inputs that are measured, not manipulated.
        """
        index = self._indices(inputs, self.n_inputs, "Input")
        if index.size == self.n_inputs:
            raise ModelError("At least one input must stay under control")
        return self._replace(measured_disturbances=index)

    def with_unmeasured_outputs(self, outputs: Sequence[int] | int) -> StateSpace:
        """
        Return a copy in which some outputs have no sensor.

        Parameters
        ----------
        outputs : sequence of int
            Zero based indices of the outputs that only the model predicts.
        """
        index = self._indices(outputs, self.n_outputs, "Output")
        if index.size == self.n_outputs:
            raise ModelError("At least one output must be measured")
        measured = np.setdiff1d(np.arange(self.n_outputs), index)
        return self._replace(measured_outputs=measured)

    def to_discrete(
        self, sample_time: float, computational_delay: float = 0.0
    ) -> StateSpace:
        """
        Discretise with a zero order hold (``c2d`` and ``c2dd`` in jMPC).

        Parameters
        ----------
        sample_time : float
            Sample time [s].
        computational_delay : float, optional
            Time [s] between sampling the output and applying the input. If it is
            positive, the previous input becomes an extra state for each input.

        Returns
        -------
        :class:`StateSpace`
            The discrete model.
        """
        if self.is_discrete:
            raise ModelError("The model is already discrete, use resample instead")
        if sample_time <= 0:
            raise ModelError("The sample time must be positive")
        if not 0 <= computational_delay <= sample_time:
            raise ModelError("The delay must lie between zero and the sample time")
        n, m = self.B.shape
        x0, x_op = self.x0, self.x_op
        if computational_delay == 0:
            A, B = zero_order_hold(self.A, self.B, sample_time)
            C = self.C
        else:
            A1, B2 = zero_order_hold(self.A, self.B, sample_time - computational_delay)
            _, B1 = zero_order_hold(self.A, self.B, computational_delay)
            Ad, _ = zero_order_hold(self.A, self.B, sample_time)
            A = np.block([[Ad, A1 @ B1], [np.zeros((m, n + m))]])
            B = np.vstack([B2, np.eye(m)])
            C = np.hstack([self.C, np.zeros((self.n_outputs, m))])
            x0, x_op = np.append(x0, self.u_op), np.append(x_op, self.u_op)
        return self._replace(
            A=A, B=B, C=C, sample_time=float(sample_time), x0=x0, x_op=x_op
        )

    def to_continuous(self) -> StateSpace:
        """Invert the zero order hold (``d2c`` in jMPC)."""
        from scipy.linalg import logm

        if not self.is_discrete:
            raise ModelError("The model is already continuous")
        n, m = self.B.shape
        block = np.block([[self.A, self.B], [np.zeros((m, n)), np.eye(m)]])
        generator = logm(block)
        if np.max(np.abs(np.imag(generator))) > 1e-9:
            raise ModelError("The model has no real continuous counterpart")
        generator = np.real(generator) / self.sample_time
        return self._replace(A=generator[:n, :n], B=generator[:n, n:], sample_time=0.0)

    def resample(self, sample_time: float) -> StateSpace:
        """Change the sample time of a discrete model (``d2d`` in jMPC)."""
        return self.to_continuous().to_discrete(sample_time)

    def step(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Advance a discrete model by one sample (``jSS.sim`` in jMPC).

        Returns
        -------
        tuple of numpy.ndarray
            The next state and the output at the next sample.
        """
        x_next = self.A @ x + self.B @ u
        return x_next, self.C @ x_next

    def simulate(self, inputs: ArrayLike, x0: ArrayLike | None = None) -> np.ndarray:
        """
        Simulate the open loop.

        Parameters
        ----------
        inputs : array_like
            One row per sample, one column per input.
        x0 : array_like, optional
            Initial state, by default the one of the model.

        Returns
        -------
        numpy.ndarray
            Outputs, one row more than ``inputs``. The first row is the initial value.
        """
        if not self.is_discrete:
            raise ModelError("Discretise the model first")
        x = self.x0 if x0 is None else _vector(x0, self.n_states, "x0")
        outputs = [self.C @ x]
        for u in np.asarray(inputs, dtype=float).reshape(-1, self.n_inputs):
            x, y = self.step(x, u)
            outputs.append(y)
        return np.array(outputs)

    def step_response(self, n_samples: int) -> np.ndarray:
        """
        Response of each output to a unit step in each input.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_samples + 1, n_outputs, n_inputs)``.
        """
        response = np.empty((n_samples + 1, self.n_outputs, self.n_inputs))
        for j in range(self.n_inputs):
            u = np.zeros((n_samples, self.n_inputs))
            u[:, j] = 1
            response[:, :, j] = self.simulate(u, np.zeros(self.n_states))
        return response

    def frequency_response(self, frequency: ArrayLike) -> np.ndarray:
        """
        Complex gain at angular frequencies.

        Parameters
        ----------
        frequency : array_like
            Angular frequency [rad.s-1].

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_frequencies, n_outputs, n_inputs)``.
        """
        omega = np.atleast_1d(np.asarray(frequency, dtype=float))
        s = 1j * omega
        if self.is_discrete:
            s = np.exp(s * self.sample_time)
        identity = np.eye(self.n_states)
        return np.array(
            [self.C @ np.linalg.solve(si * identity - self.A, self.B) for si in s]
        )

    def kalman_gain(
        self, Q: ArrayLike | None = None, R: ArrayLike | None = None
    ) -> np.ndarray:
        """
        Steady state Kalman filter gain (``dlqe`` in jMPC).

        The gain ``L`` belongs to the measurement update
        ``x[k|k] = x[k|k-1] + L (y[k] - C x[k|k-1])``.

        Parameters
        ----------
        Q, R : array_like, optional
            Covariance of the process and of the measurement noise. Default is the
            identity matrix.

        Returns
        -------
        numpy.ndarray
            Gain with one column per measured output.
        """
        if not self.is_discrete:
            raise ModelError("The Kalman gain needs a discrete model")
        C = self.C[self.measured_outputs]
        n, p = self.n_states, C.shape[0]
        Q = np.eye(n) if Q is None else _matrix(Q, "Q")
        R = np.eye(p) if R is None else _matrix(R, "R")
        if Q.shape != (n, n) or R.shape != (p, p):
            raise ModelError(f"Q must be {n} x {n} and R must be {p} x {p}")
        P = solve_discrete_are(self.A.T, C.T, Q, R)
        return np.linalg.solve(C @ P @ C.T + R, C @ P).T

    def augment(self) -> StateSpace:
        """
        Build the incremental model with the outputs appended to the state.

        The state becomes ``[dx, y]`` and the input ``du``, which gives the controller
        integral action.
        """
        A, B, C = self.A, self.B, self.C
        n, p = self.n_states, self.n_outputs
        Ae = np.block([[A, np.zeros((n, p))], [C @ A, np.eye(p)]])
        Be = np.vstack([B, C @ B])
        Ce = np.hstack([np.zeros((p, n)), np.eye(p)])
        # jMPC starts from the increment that led to x0, if A can be inverted
        if np.linalg.matrix_rank(A) == n:
            dx0 = np.linalg.solve(A, A @ self.x0 - self.x0)
        else:
            dx0 = np.zeros(n)
        return StateSpace(
            Ae, Be, Ce, sample_time=self.sample_time, x0=np.append(dx0, C @ self.x0)
        )


def zero_order_hold(
    A: np.ndarray, B: np.ndarray, time: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transition matrices for a constant input over a time step.

    Parameters
    ----------
    A, B : numpy.ndarray
        Continuous system matrices.
    time : float
        Length of the step [s].

    Returns
    -------
    tuple of numpy.ndarray
        ``exp(A t)`` and the integral of ``exp(A s) B`` from 0 to ``t``.
    """
    n, m = B.shape
    block = np.zeros((n + m, n + m))
    block[:n, :n], block[:n, n:] = A * time, B * time
    transition = expm(block)
    return transition[:n, :n], transition[:n, n:]
