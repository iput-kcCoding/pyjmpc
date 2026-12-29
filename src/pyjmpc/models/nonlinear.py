from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp
from scipy.optimize import root

from pyjmpc.exceptions import ModelError, SolverError
from pyjmpc.logger import logger
from pyjmpc.models.state_space import StateSpace

# Names of the MATLAB integrators that jMPC offers, with the nearest SciPy method
_MATLAB_METHODS = {"ode45": "RK45", "ode23s": "Radau", "ode15s": "BDF"}


class NonlinearModel:
    """
    Plant given by ordinary differential equations (``jNL`` in jMPC).

    Parameters
    ----------
    rhs : callable
        Function ``rhs(t, x, u, parameters)`` that returns the state derivative.
    output : array_like or callable
        Output matrix ``C``, or a function ``output(t, x, u, parameters)``.
    parameters : mapping, optional
        Model parameters, passed on to ``rhs`` and ``output``.
    x0 : array_like, optional
        Initial state. Required if ``output`` is a function.
    method : str, optional
        Integration method of :func:`scipy.integrate.solve_ivp`. The MATLAB names
        ``"ode45"``, ``"ode23s"`` and ``"ode15s"`` are accepted too.
    rtol, atol : float, optional
        Integration tolerances.
    """

    def __init__(
        self,
        rhs: Callable[..., ArrayLike],
        output: ArrayLike | Callable[..., ArrayLike],
        parameters: Mapping[str, Any] | None = None,
        x0: ArrayLike | None = None,
        method: str = "RK45",
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ):
        self.rhs = rhs
        self.parameters = dict(parameters or {})
        self.method = _MATLAB_METHODS.get(method, method)
        self.rtol, self.atol = rtol, atol
        self._output_function = output if callable(output) else None
        self.C = None if callable(output) else np.atleast_2d(np.asarray(output, float))
        if x0 is None:
            if self.C is None:
                raise ModelError("Supply x0 when the output is a function")
            x0 = np.zeros(self.C.shape[1])
        self.x0 = np.asarray(x0, dtype=float).ravel()

    @property
    def n_states(self) -> int:
        return self.x0.size

    def with_initial_state(self, x0: ArrayLike) -> NonlinearModel:
        """Return a copy with another initial state."""
        output = self._output_function if self.C is None else self.C
        return NonlinearModel(
            self.rhs, output, self.parameters, x0, self.method, self.rtol, self.atol
        )

    def derivative(self, x: ArrayLike, u: ArrayLike, t: float = 0.0) -> np.ndarray:
        """Evaluate the state derivative."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        return np.asarray(self.rhs(t, x, u, self.parameters), dtype=float).ravel()

    def output(self, x: ArrayLike, u: ArrayLike, t: float = 0.0) -> np.ndarray:
        """Evaluate the output."""
        x = np.asarray(x, dtype=float)
        if self.C is not None:
            return self.C @ x
        u = np.atleast_1d(np.asarray(u, dtype=float))
        value = self._output_function(t, x, u, self.parameters)
        return np.atleast_1d(np.asarray(value, dtype=float)).ravel()

    def simulate(
        self, u: ArrayLike, duration: float, x0: ArrayLike | None = None, **kwargs
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Integrate with a constant input (``odesim`` in jMPC).

        Parameters
        ----------
        u : array_like
            Input, held constant.
        duration : float
            Length of the simulation [s].
        x0 : array_like, optional
            Initial state, by default the one of the model.
        **kwargs
            Passed on to :func:`scipy.integrate.solve_ivp`, for example ``t_eval``.

        Returns
        -------
        tuple of numpy.ndarray
            Time, states and outputs, with one row per time.
        """
        x0 = self.x0 if x0 is None else np.asarray(x0, dtype=float)
        options = {"method": self.method, "rtol": self.rtol, "atol": self.atol}
        solution = solve_ivp(
            lambda t, x: self.derivative(x, u, t), (0, duration), x0, **options | kwargs
        )
        if not solution.success:
            raise SolverError(f"Integration failed: {solution.message}")
        states = solution.y.T
        outputs = np.array([self.output(x, u) for x in states])
        return solution.t, states, outputs

    def step(
        self, x: np.ndarray, u: np.ndarray, sample_time: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate over one sample and return the next state and output."""
        _, states, outputs = self.simulate(u, sample_time, x, t_eval=[sample_time])
        return states[-1], outputs[-1]

    def steady_state(
        self,
        u: ArrayLike,
        x_guess: ArrayLike | None = None,
        duration: float = 5000.0,
        tolerance: float = 1e-8,
    ) -> np.ndarray:
        """
        Find a state at which the derivative vanishes.

        The model is first integrated from the guess, which selects the stable
        equilibrium that the plant would reach. A Newton type method then refines it.
        If the integration fails, only the Newton type method is used.

        Parameters
        ----------
        u : array_like
            Constant input.
        x_guess : array_like, optional
            Start of the search, by default the initial state of the model.
        duration : float, optional
            Time to integrate [s].
        tolerance : float, optional
            Largest accepted element of the derivative.

        Returns
        -------
        numpy.ndarray
            The steady state.
        """
        guess = self.x0 if x_guess is None else np.asarray(x_guess, dtype=float)
        starts = [guess]
        try:
            _, states, _ = self.simulate(u, duration, guess, t_eval=[duration])
            if np.all(np.isfinite(states[-1])):
                starts.insert(0, states[-1])
        except (SolverError, ValueError, FloatingPointError) as error:
            logger.info("Steady state: integration failed (%s)", error)
        for start in starts:
            solution = root(lambda x: self.derivative(x, u), start, tol=1e-12)
            residual = np.max(np.abs(self.derivative(solution.x, u)))
            if np.isfinite(residual) and residual < tolerance:
                return solution.x
        raise SolverError(
            "No steady state found. The model may be unstable at this input; "
            "supply x_op to linearise() instead"
        )

    def linearise(
        self, u_op: ArrayLike, x_op: ArrayLike | None = None, **kwargs
    ) -> StateSpace:
        """
        Linearise about an operating point (``linearize`` in jMPC).

        Parameters
        ----------
        u_op : array_like
            Input at the operating point.
        x_op : array_like, optional
            State at the operating point. If omitted, :meth:`steady_state` finds it.
        **kwargs
            Passed on to :meth:`steady_state`.

        Returns
        -------
        :class:`StateSpace`
            Continuous model that carries the operating point.
        """
        u_op = np.atleast_1d(np.asarray(u_op, dtype=float)).ravel()
        if x_op is None:
            x_op = self.steady_state(u_op, **kwargs)
        x_op = np.asarray(x_op, dtype=float).ravel()
        A = jacobian(lambda x: self.derivative(x, u_op), x_op)
        B = jacobian(lambda u: self.derivative(x_op, u), u_op)
        if self.C is not None:
            C = self.C
        else:
            C = jacobian(lambda x: self.output(x, u_op), x_op)
            D = jacobian(lambda u: self.output(x_op, u), u_op)
            if np.max(np.abs(D)) > 1e-9:
                raise ModelError(
                    "The output depends on the input. Add an actuator state, or "
                    "remove the input from the output function"
                )
        return StateSpace(A, B, C, u_op=u_op, x_op=x_op)


def jacobian(
    function: Callable[[np.ndarray], np.ndarray], point: np.ndarray
) -> np.ndarray:
    """
    Central difference Jacobian.

    Parameters
    ----------
    function : callable
        Function of one vector.
    point : numpy.ndarray
        Where to differentiate.

    Returns
    -------
    numpy.ndarray
        One row per function element and one column per variable.
    """
    columns = []
    for i, value in enumerate(point):
        step = np.cbrt(np.finfo(float).eps) * max(1.0, abs(value))
        forward, backward = point.copy(), point.copy()
        forward[i] += step
        backward[i] -= step
        difference = np.atleast_1d(function(forward)) - np.atleast_1d(function(backward))
        columns.append(difference / (forward[i] - backward[i]))
    return np.array(columns).T
