from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from pyjmpc.controller.constraints import Constraints
from pyjmpc.controller.options import ControllerOptions
from pyjmpc.controller.prediction import build_prediction, move_blocks
from pyjmpc.exceptions import ModelError, OptionError
from pyjmpc.logger import logger
from pyjmpc.models.state_space import StateSpace
from pyjmpc.solvers import ExitFlag, create_solver


@dataclass
class ControlAction:
    """
    Result of one controller update.

    Attributes
    ----------
    u : numpy.ndarray
        Manipulated inputs to apply now, in plant units.
    du : numpy.ndarray
        Change since the previous sample.
    status : ExitFlag
        ``UNCONSTRAINED`` if no constraint was active, else the solver status.
    iterations : int
        Iterations of the quadratic programming solver.
    solve_time : float
        Time of the update [s].
    """

    u: np.ndarray
    du: np.ndarray
    status: ExitFlag
    iterations: int
    solve_time: float

    @property
    def success(self) -> bool:
        """Whether the input is optimal. It respects the input limits in any case."""
        return self.status in (ExitFlag.SOLVED, ExitFlag.UNCONSTRAINED)


class ModelPredictiveController:
    """
    Linear model predictive controller with constraints (``jMPC`` in jMPC).

    At each sample the controller corrects its state estimate with the measurement and
    minimises, over the input moves ``dU`` and the slack variables ``e``,

    ``sum |ywt (r - y)|^2 + sum |uwt du|^2 + sum soft_weight e^2``

    subject to limits on inputs, input changes and outputs.

    Parameters
    ----------
    model : :class:`StateSpace`
        Discrete model. It may carry an operating point, measured disturbances and
        unmeasured outputs.
    prediction_horizon : int
        Number of predicted samples ``Np``.
    control_horizon : int or sequence of int
        Number of input moves ``Nc``, or a move blocking vector.
    input_weights : array_like
        Weight on the change of each manipulated input.
    output_weights : array_like
        Weight on the error of each output. Zero leaves the output uncontrolled; its
        constraints still hold.
    constraints : :class:`Constraints`, optional
        Limits on inputs and outputs.
    estimator_gain : array_like, optional
        Gain from :meth:`StateSpace.kalman_gain`. If omitted, only the outputs are
        corrected and the states are predicted in open loop.
    options : :class:`ControllerOptions`, optional
        Further options.
    """

    def __init__(
        self,
        model: StateSpace,
        prediction_horizon: int,
        control_horizon: int | Sequence[int],
        input_weights: ArrayLike,
        output_weights: ArrayLike,
        constraints: Constraints | None = None,
        estimator_gain: ArrayLike | None = None,
        options: ControllerOptions | None = None,
    ):
        if not isinstance(model, StateSpace) or not model.is_discrete:
            raise ModelError("The controller needs a discrete StateSpace model")
        self.model = model
        self.options = options or ControllerOptions()
        self.constraints = constraints or Constraints()
        self.prediction_horizon = int(prediction_horizon)
        self.moves = move_blocks(self.prediction_horizon, control_horizon)
        self.input_weights = self._weights(
            input_weights, model.manipulated_inputs.size, "input"
        )
        self.output_weights = self._weights(output_weights, model.n_outputs, "output")
        self.controlled_outputs = np.flatnonzero(self.output_weights)
        if self.controlled_outputs.size == 0:
            raise OptionError("At least one output weight must be positive")
        self.input_labels, self.output_labels = self.options.labels(
            model.n_inputs, model.n_outputs
        )
        self._build_estimator(estimator_gain)
        self._build_problem()
        self._solver = create_solver(
            self.options.solver,
            tolerance=self.options.tolerance,
            max_iterations=self.options.max_iterations,
            dtype=self.options.dtype,
        )
        self.reset()

    @staticmethod
    def _weights(value: ArrayLike, size: int, name: str) -> np.ndarray:
        weights = np.asarray(value, dtype=float).ravel()
        if weights.size != size:
            raise OptionError(f"Expected {size} {name} weights, got {weights.size}")
        if np.any(weights < 0):
            raise OptionError(f"The {name} weights cannot be negative")
        return weights

    @property
    def sample_time(self) -> float:
        """Sample time [s]."""
        return self.model.sample_time

    @property
    def n_variables(self) -> int:
        """Number of decision variables, slack variables included."""
        return self.H.shape[0]

    @property
    def n_constraints(self) -> int:
        """Number of scalar inequality constraints."""
        return self.A.shape[0]

    def __repr__(self) -> str:
        return (
            f"ModelPredictiveController(Np = {self.prediction_horizon}, "
            f"{len(self.moves)} moves, {self.n_variables} variables, "
            f"{self.n_constraints} constraints, Ts = {self.sample_time:g} s, "
            f"solver = {self.options.solver!r})"
        )

    def _build_estimator(self, gain: ArrayLike | None) -> None:
        shape = (self.model.n_states, self.model.measured_outputs.size)
        gain = np.zeros(shape) if gain is None else np.atleast_2d(np.asarray(gain, float))
        if gain.shape != shape:
            raise OptionError(f"The estimator gain must be {shape}, got {gain.shape}")
        self.estimator_gain = gain

    def _build_problem(self) -> None:
        """Compute everything that does not change between the samples."""
        model, options, dtype = self.model, self.options, self.options.dtype
        m = model.manipulated_inputs.size
        Np, Nb, p = self.prediction_horizon, len(self.moves), model.n_outputs
        manipulated, measured_d = model.manipulated_inputs, model.measured_disturbances
        augmented = model.with_initial_state(model.x0 - model.x_op).augment()
        self.prediction = build_prediction(
            augmented, Np, self.moves, manipulated, measured_d
        )
        F, Phi, Phi_d = self.prediction.F, self.prediction.Phi, self.prediction.Phi_d

        # Rows of the controlled outputs in the stacked prediction
        controlled = (np.arange(Np)[:, None] * p + self.controlled_outputs).ravel()
        Q = np.tile(self.output_weights[self.controlled_outputs] ** 2, Np)
        PhiTQ = Phi[controlled].T * Q
        hessian = PhiTQ @ Phi[controlled] + np.diag(np.tile(self.input_weights**2, Nb))
        hessian = (hessian + hessian.T) / 2

        u_limits, y_limits, weights = self.constraints.validated(m, p)
        u_limits[:, :2] -= model.u_op[manipulated][:, None]
        y_limits = y_limits - model.y_op[:, None]
        self.soft_outputs = np.flatnonzero(np.isfinite(weights))
        A, b0, Bx, Bu, Bd = self._build_constraints(u_limits, y_limits)
        n_soft = self.soft_outputs.size if len(b0) else 0

        scale_H = options.scale_factor / np.max(np.abs(hessian)) if options.scale else 1.0
        scale_A = (
            options.scale_factor / np.max(np.abs(A)) if options.scale and len(b0) else 1
        )
        H = np.zeros((Nb * m + n_soft,) * 2)
        H[: Nb * m, : Nb * m] = scale_H * hessian
        if n_soft:
            slack = np.arange(Nb * m, Nb * m + n_soft)
            soft_weights = weights[self.soft_outputs]
            if options.normalise_slacks:
                # The variable e sqrt(w) has weight 1, which keeps H well conditioned
                A[:, slack] /= np.sqrt(soft_weights)
                soft_weights = np.ones(n_soft)
            H[slack, slack] = soft_weights
        try:
            np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            raise OptionError(
                "The Hessian is not positive definite. Increase the input weights"
            ) from None

        def gradient(matrix):
            return np.vstack(
                [-scale_H * PhiTQ @ matrix, np.zeros((n_soft, matrix.shape[1]))]
            )

        identity = np.eye(self.controlled_outputs.size)
        reference = np.eye(Q.size) if options.look_ahead else np.tile(identity, (Np, 1))
        r_op = model.y_op[self.controlled_outputs]
        if options.look_ahead:
            r_op = np.tile(r_op, Np)
        Fr = -gradient(reference)
        self.scale_H, self.scale_A = float(scale_H), float(scale_A)
        # f = f0 + Fx dx + Fd dd - Fr r and b = b0 + Bx dx + Bu u + Bd dd
        matrices = {
            "H": H,
            "H_inv": np.linalg.inv(H),
            "A": scale_A * A,
            "f0": Fr @ r_op,
            "Fr": Fr,
            "Fx": -gradient(F[controlled]),
            "Fd": -gradient(Phi_d[controlled]),
            "b0": scale_A * b0,
            "Bx": scale_A * Bx,
            "Bu": scale_A * Bu,
            "Bd": scale_A * Bd,
            "A_model": augmented.A,
            "Bu_model": augmented.B[:, manipulated],
            "Bd_model": augmented.B[:, measured_d],
            "L": self.estimator_gain,
            "dx0": augmented.x0,
        }
        for name, value in matrices.items():
            setattr(self, name, np.ascontiguousarray(value, dtype=dtype))
        self.u_limits = u_limits.astype(dtype)
        self.y_limits = y_limits
        initial = np.zeros(model.n_inputs)
        if options.initial_input is not None:
            initial = np.asarray(options.initial_input, dtype=float).ravel()
            if initial.size != model.n_inputs:
                raise OptionError(f"initial_input needs {model.n_inputs} elements")
        self.u0 = (initial - model.u_op)[manipulated].astype(dtype)
        self.has_input_limits = bool(np.any(np.isfinite(u_limits)))
        if len(self.b0) and np.max(np.abs(b0)) > 1e3 * max(1, np.max(np.abs(A))):
            logger.info("Some limits are large. Scale the model if the solver struggles")

    def _build_constraints(self, u_limits: np.ndarray, y_limits: np.ndarray):
        """Stack the limits as ``A z <= b0 + Bx dx + Bu u + Bd dd``."""
        n_aug = self.model.n_states + self.model.n_outputs
        m, Nb, Np = u_limits.shape[0], len(self.moves), self.prediction_horizon
        n_d, soft = self.model.measured_disturbances.size, self.soft_outputs
        n_du, n_soft = Nb * m, soft.size
        rows: list[tuple[np.ndarray, ...]] = []

        def add(A, b, Bx=None, Bu=None, Bd=None, E=None):
            k = len(b)
            rows.append(
                (
                    np.hstack([A, np.zeros((k, n_soft)) if E is None else -E]),
                    b,
                    np.zeros((k, n_aug)) if Bx is None else Bx,
                    np.zeros((k, m)) if Bu is None else Bu,
                    np.zeros((k, n_d)) if Bd is None else Bd,
                )
            )

        du_max = np.tile(u_limits[:, 2], Nb)
        finite = np.isfinite(du_max)
        if finite.any():
            identity = np.eye(n_du)[finite]
            add(np.vstack([identity, -identity]), np.tile(du_max[finite], 2))
        T = np.kron(np.tril(np.ones((Nb, Nb))), np.eye(m))
        F, Phi, Phi_d = self.prediction.F, self.prediction.Phi, self.prediction.Phi_d
        E = np.tile(np.eye(self.model.n_outputs)[:, soft], (Np, 1))
        for column, sign in ((0, -1), (1, 1)):
            limit = np.tile(u_limits[:, column], Nb)
            finite = np.isfinite(limit)
            if finite.any():
                past = -sign * T[finite][:, :m]
                add(sign * T[finite], sign * limit[finite], Bu=past)
        for column, sign in ((0, -1), (1, 1)):
            limit = np.tile(y_limits[:, column], Np)
            finite = np.isfinite(limit)
            if finite.any():
                add(
                    sign * Phi[finite],
                    sign * limit[finite],
                    Bx=-sign * F[finite],
                    Bd=-sign * Phi_d[finite],
                    E=E[finite],
                )
        if not rows:
            add(np.zeros((0, n_du)), np.zeros(0))
        return tuple(np.concatenate(parts) for parts in zip(*rows, strict=True))

    def reset(self) -> None:
        """Return to the initial state of the model and forget the warm start."""
        dtype, model = self.options.dtype, self.model
        self._dx = self.dx0.copy()
        self._x = (model.x0 - model.x_op).astype(dtype)
        self._u = self.u0.copy()
        self._d = model.u_op[model.measured_disturbances].astype(dtype)
        self._warm: tuple[np.ndarray | None, ...] = (None, None, None)
        #: Data and solution of the last problem, for inspection and tests
        self.last_problem: dict[str, np.ndarray] = {}

    def take_over(self, other: ModelPredictiveController) -> None:
        """
        Continue where another controller stopped, for bumpless gain scheduling.

        Both controllers must use the same signals and the same state coordinates. Only
        the model, the weights and the limits may differ.
        """
        if other._dx.shape != self._dx.shape or other._u.shape != self._u.shape:
            raise OptionError("The two controllers have different signals")
        n, model, old = self.model.n_states, self.model, other.model
        manipulated = model.manipulated_inputs
        self._dx = other._dx.copy()
        # Outputs and inputs are stored relative to the operating point of each model
        self._dx[n:] += (old.y_op - model.y_op).astype(self._dx.dtype)
        self._x = other._x + (old.x_op - model.x_op).astype(self._x.dtype)
        self._u = other._u + (old.u_op - model.u_op)[manipulated].astype(self._u.dtype)
        self._d = other._d.copy()
        # Another model changes the problem, so its old multipliers are no good start
        self._warm = (None, None, None)

    @property
    def model_output(self) -> np.ndarray:
        """Predicted output at the next sample, in plant units."""
        return self._dx[self.model.n_states :] + self.model.y_op

    @property
    def model_state(self) -> np.ndarray:
        """Predicted state at the next sample, in plant units."""
        return self._x + self.model.x_op

    def controller_poles(self) -> np.ndarray:
        """
        Poles of the controller on its own, while no constraint is active.

        The measurements are its inputs. If a pole lies outside the unit circle, the
        controller is unstable without the plant, and rounding errors grow when recorded
        measurements are replayed. The closed loop can still be stable.
        """
        Aa, Ba, correct, K = self._linear_controller()
        return np.linalg.eigvals((Aa - Ba @ K) @ correct)

    def closed_loop_poles(self, plant: StateSpace | None = None) -> np.ndarray:
        """
        Poles of plant and controller together, while no constraint is active.

        Parameters
        ----------
        plant : :class:`StateSpace`, optional
            Discrete plant. Default is the model of the controller.
        """
        plant = plant or self.model
        model = self.model
        Aa, Ba, correct, K = self._linear_controller()
        n, m, nx = Aa.shape[0], Ba.shape[1], plant.n_states
        gain = np.zeros((n, model.measured_outputs.size))
        gain[: model.n_states] = self.L
        gain[model.n_states + model.measured_outputs, range(gain.shape[1])] = 1
        C = (
            plant.C[: gain.shape[1]]
            if plant is not model
            else (plant.C[model.measured_outputs])
        )
        B = plant.B[:, model.manipulated_inputs]
        # States: plant, controller memory and the input that is held
        move = np.hstack([-K @ gain @ C, -K @ correct, np.zeros((m, m))])
        matrix = np.vstack(
            [
                np.hstack([plant.A, np.zeros((nx, n)), B]) + B @ move,
                np.hstack([Aa @ gain @ C, Aa @ correct, np.zeros((n, m))]) + Ba @ move,
                np.hstack([np.zeros((m, nx + n)), np.eye(m)]) + move,
            ]
        )
        return np.linalg.eigvals(matrix)

    def _linear_controller(self):
        """Matrices of the unconstrained law ``du = -K dx`` and of the correction."""
        model, n = self.model, self.model.n_states
        Aa, Ba = np.asarray(self.A_model, float), np.asarray(self.Bu_model, float)
        correct = np.eye(Aa.shape[0])
        rows = n + model.measured_outputs
        correct[:n, rows] -= self.L
        correct[rows, rows] = 0
        K = (self.H_inv @ self.Fx)[: Ba.shape[1]].astype(float)
        return Aa, Ba, correct, K

    def step(
        self,
        y: ArrayLike,
        setpoint: ArrayLike,
        disturbance: ArrayLike | None = None,
    ) -> ControlAction:
        """
        Compute the input for the present sample.

        Parameters
        ----------
        y : array_like
            Measured outputs.
        setpoint : array_like
            Setpoints of the controlled outputs. With ``look_ahead`` one row for each
            sample of the prediction horizon.
        disturbance : array_like, optional
            Measured disturbances. Default is the operating point.

        Returns
        -------
        :class:`ControlAction`
            The input and the solver statistics.
        """
        start = perf_counter()
        model, dtype = self.model, self.options.dtype
        n = model.n_states
        y = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
        r = np.asarray(setpoint, dtype=dtype).ravel()
        if y.size != model.measured_outputs.size or r.size != self.Fr.shape[1]:
            raise OptionError(
                f"Expected {model.measured_outputs.size} measurements and "
                f"{self.Fr.shape[1]} setpoints, got {y.size} and {r.size}"
            )

        # Measured outputs replace their prediction, the gain corrects the state
        measured = n + model.measured_outputs
        deviation = (y - model.y_op[model.measured_outputs]).astype(dtype)
        innovation = deviation - self._dx[measured]
        self._dx[:n] += self.L @ innovation
        self._dx[measured] = deviation

        dd = np.zeros(self._d.size, dtype=dtype)
        if dd.size and disturbance is not None:
            d = np.asarray(disturbance, dtype=dtype).ravel()
            dd, self._d = d - self._d, d.copy()

        f = self.f0 + self.Fx @ self._dx + self.Fd @ dd - self.Fr @ r
        z, status, iterations = self._optimise(f, dd)

        u_min, u_max, du_max = self.u_limits.T
        # The solver may have stopped early, but the actuator limits always hold
        du = np.clip(np.nan_to_num(z[: self._u.size]), -du_max, du_max)
        u_new = np.clip(self._u + du, u_min, u_max)
        if np.any(u_new != self._u + du):
            du = u_new - self._u
        self._u = u_new
        self._dx = self.A_model @ self._dx + self.Bu_model @ du + self.Bd_model @ dd
        self._x = self._x + self._dx[:n]
        u = self._u + model.u_op[model.manipulated_inputs]
        return ControlAction(u, du, status, iterations, perf_counter() - start)

    def _optimise(self, f: np.ndarray, dd: np.ndarray):
        z = -self.H_inv @ f
        self.last_problem = {"H": self.H, "f": f, "A": self.A}
        if not self.n_constraints:
            self.last_problem["z"] = z
            return z, ExitFlag.UNCONSTRAINED, 0
        b = self.b0 + self.Bx @ self._dx + self.Bu @ self._u + self.Bd @ dd
        self.last_problem["b"] = b
        if not np.any(self.A @ z > b):
            self._warm = (z, None, None) if self.options.warm_start else (None,) * 3
            self.last_problem["z"] = z
            return z, ExitFlag.UNCONSTRAINED, 0
        solution = self._solver.solve(self.H, f, self.A, b, *self._warm)
        self.last_problem |= {"z": solution.x, "dual": solution.dual}
        if not self.options.warm_start or not solution.success:
            # Diverged multipliers would make the next problems fail as well
            self._warm = (None, None, None)
        elif self._solver.supports_warm_start:
            # Small values would keep constraints from becoming active or inactive
            shifted = [
                np.where(v < 0.1, v + v.dtype.type(0.15), v)
                for v in (solution.dual, solution.slack)
            ]
            self._warm = (solution.x, *shifted)
        else:
            self._warm = (solution.x, None, None)
        if not solution.success:
            logger.info("Quadratic programme: %s", solution.status.name)
        return solution.x, solution.status, solution.iterations

    def predict(self, moves: ArrayLike | None = None) -> np.ndarray:
        """
        Predicted outputs from the present estimate, for plots.

        Parameters
        ----------
        moves : array_like, optional
            Input moves. Default is no further move.

        Returns
        -------
        numpy.ndarray
            One row per predicted sample, in plant units.
        """
        prediction = self.prediction.F @ self._dx
        if moves is not None:
            moves = np.asarray(moves, dtype=float).ravel()[: self.prediction.Phi.shape[1]]
            prediction = prediction + self.prediction.Phi @ moves
        return prediction.reshape(-1, self.model.n_outputs) + self.model.y_op

    def with_changes(self, **changes) -> ModelPredictiveController:
        """
        Return a new controller with some constructor arguments replaced.

        Parameters
        ----------
        **changes
            Any argument of the constructor.
        """
        control_horizon = changes.pop("control_horizon", None)
        arguments = {
            "model": self.model,
            "prediction_horizon": self.prediction_horizon,
            "input_weights": self.input_weights,
            "output_weights": self.output_weights,
            "constraints": self.constraints,
            "estimator_gain": self.estimator_gain,
            "options": self.options,
        } | changes
        if control_horizon is None:
            Np = arguments["prediction_horizon"]
            if self.moves == list(range(len(self.moves))):
                control_horizon = min(len(self.moves), Np)
            else:
                control_horizon = [int(k) for k in np.diff([*self.moves, Np])]
        return ModelPredictiveController(control_horizon=control_horizon, **arguments)
