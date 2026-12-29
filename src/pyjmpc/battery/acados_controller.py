"""Reference controllers built with acados, which must be installed separately."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pyjmpc.battery.charging import ChargingSetup
from pyjmpc.battery.model import ChargingModel
from pyjmpc.controller import ControlAction, ModelPredictiveController
from pyjmpc.solvers import ExitFlag

LARGE = 1e6


def _solver(ocp, name: str, directory: str | Path):
    from acados_template import AcadosOcpSolver

    directory = Path(directory).resolve() / name
    directory.mkdir(parents=True, exist_ok=True)
    ocp.model.name = name
    ocp.code_export_directory = str(directory / "c_generated_code")
    return AcadosOcpSolver(ocp, json_file=str(directory / "ocp.json"), verbose=False)


class NonlinearChargingController:
    """
    Nonlinear counterpart of the linear charging controller, solved with SQP-RTI.

    The cost, the limits and the horizon are those of :class:`ChargingSetup`. Every
    sample of the horizon may have its own move and its own slack variables. The
    discrete dynamics are four Runge-Kutta steps of order four per sample.

    The state estimate counts the measured charge, simulates the RC voltages and takes
    current and temperature from the sensors. The difference between the measured and the
    modelled voltage is kept constant over the horizon.

    Parameters
    ----------
    model : :class:`ChargingModel`
        The cell as known to the controller.
    initial_soc : float
        State of charge at the start.
    setup : :class:`ChargingSetup`, optional
        Limits and tuning.
    qp_solver : str, optional
        Name of an acados solver for the quadratic programmes.
    directory : str or Path, optional
        Where to generate and build the C code.
    """

    def __init__(
        self,
        model: ChargingModel,
        initial_soc: float,
        setup: ChargingSetup | None = None,
        qp_solver: str = "PARTIAL_CONDENSING_HPIPM",
        directory: str | Path = "acados_build",
    ):
        import casadi as ca
        from acados_template import AcadosOcp

        self.setup = setup = setup or ChargingSetup()
        self.initial_state = model.initial_state(initial_soc)
        Ts, N = setup.sample_time, setup.prediction_horizon
        # The last command is a state, so that its change is the control
        x, held = ca.MX.sym("x", 5), ca.MX.sym("held")
        du, offset = ca.MX.sym("du"), ca.MX.sym("offset")
        lookup = model.lookup_casadi()

        def rhs(state, u):
            return ca.vertcat(*model.equations(ca.vertsplit(state), u, lookup, ca.exp)[0])

        state, h = x, Ts / 4
        for _ in range(4):
            k_1 = rhs(state, held + du)
            k_2 = rhs(state + h / 2 * k_1, held + du)
            k_3 = rhs(state + h / 2 * k_2, held + du)
            k_4 = rhs(state + h * k_3, held + du)
            state = state + h / 6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)
        outputs = ca.vertcat(*model.equations(ca.vertsplit(x), 0, lookup, ca.exp)[1])
        self._predict = ca.Function("predict", [x, held], [ca.substitute(state, du, 0)])
        self._output = ca.Function("output", [x], [outputs])

        ocp = AcadosOcp()
        ocp.model.x = ca.vertcat(x, held)
        ocp.model.u = du
        ocp.model.p = offset
        ocp.model.disc_dyn_expr = ca.vertcat(state, held + du)
        ocp.model.con_h_expr = ca.vertcat(outputs[1] + offset, outputs[2])
        ocp.model.con_h_expr_e = ocp.model.con_h_expr
        ocp.parameter_values = np.zeros(1)
        ocp.solver_options.N_horizon = N
        ocp.solver_options.tf = N * Ts
        # Without this, acados multiplies each stage but the last by the sample time
        ocp.solver_options.cost_scaling = np.ones(N + 1)

        # Same sum of squares as in jMPC, whose weights are squared in the cost
        q, r = setup.current_weight**2, setup.step_weight**2
        current = np.eye(6)[4:5]
        ocp.cost.cost_type = ocp.cost.cost_type_e = "LINEAR_LS"
        ocp.cost.cost_type_0 = "LINEAR_LS"
        ocp.cost.Vx, ocp.cost.Vu = (
            np.vstack([current, np.zeros((1, 6))]),
            np.eye(2, 1, -1),
        )
        ocp.cost.W, ocp.cost.yref = np.diag([q, r]), np.zeros(2)
        ocp.cost.Vx_0, ocp.cost.Vu_0 = np.zeros((1, 6)), np.eye(1)
        ocp.cost.W_0, ocp.cost.yref_0 = np.array([[r]]), np.zeros(1)
        ocp.cost.Vx_e, ocp.cost.W_e = current, np.array([[q]])
        ocp.cost.yref_e = np.zeros(1)
        # jMPC divides the cost by the largest element of the Hessian, which is about
        # the horizon, before it adds the slack weights
        slack = N * np.array([setup.voltage_slack_weight, setup.temperature_slack_weight])
        for suffix in ("", "_e"):
            for side in ("l", "u"):
                setattr(ocp.cost, f"Z{side}{suffix}", slack)
                setattr(ocp.cost, f"z{side}{suffix}", np.zeros(2))
            setattr(ocp.constraints, f"lh{suffix}", np.full(2, -LARGE))
            limits = np.array([setup.voltage_limit, setup.temperature_limit])
            setattr(ocp.constraints, f"uh{suffix}", limits)
            setattr(ocp.constraints, f"idxsh{suffix}", np.arange(2))
            setattr(ocp.constraints, f"lbx{suffix}", np.zeros(1))
            setattr(ocp.constraints, f"ubx{suffix}", np.array([setup.current_limit]))
            setattr(ocp.constraints, f"idxbx{suffix}", np.array([5]))
        ocp.constraints.lbu = np.array([-setup.current_step])
        ocp.constraints.ubu = np.array([setup.current_step])
        ocp.constraints.idxbu = np.array([0])
        ocp.constraints.x0 = np.append(self.initial_state, 0.0)

        ocp.solver_options.integrator_type = "DISCRETE"
        ocp.solver_options.nlp_solver_type = "SQP_RTI"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.qp_solver = qp_solver
        ocp.solver_options.qp_solver_cond_N = 5
        ocp.solver_options.qp_solver_warm_start = 1
        ocp.solver_options.qp_solver_iter_max = 100
        ocp.solver_options.hpipm_mode = "BALANCE"
        name = f"charging_{qp_solver.lower()}_{N}"
        self.solver = _solver(ocp, name, directory)
        self.reset()

    def reset(self) -> None:
        """Return to the start of the charge."""
        self.x_hat = self.initial_state.copy()
        self._u = 0.0
        self.solver.reset()
        for k in range(self.setup.prediction_horizon + 1):
            self.solver.set(k, "x", np.append(self.x_hat, 0.0))
        self.model_output = np.array(self._output(self.x_hat)).ravel()
        self.model_state = self.x_hat.copy()

    def step(self, y, setpoint, disturbance=None) -> ControlAction:
        """Compute the current for the measurements ``y``."""
        N, solver = self.setup.prediction_horizon, self.solver
        self.x_hat[4], self.x_hat[3] = y[0], y[2]
        offset = y[1] - float(self._output(self.x_hat)[1])
        x0 = np.append(self.x_hat, self._u)
        solver.set(0, "lbx", x0)
        solver.set(0, "ubx", x0)
        target = float(np.ravel(setpoint)[0])
        for k in range(N + 1):
            solver.set(k, "p", np.array([offset]))
            if k:
                solver.set(k, "yref", np.array([target, 0.0] if k < N else [target]))
        status = solver.solve()
        du = np.clip(
            solver.get(0, "u"), -self.setup.current_step, self.setup.current_step
        )
        old = self._u
        self._u = float(np.clip(old + du[0], 0.0, self.setup.current_limit))
        self.x_hat = np.array(self._predict(self.x_hat, self._u)).ravel()
        self.model_output = np.array(self._output(self.x_hat)).ravel()
        self.model_output[1] += offset
        self.model_state = self.x_hat.copy()
        u = np.array([self._u])
        flag = ExitFlag.SOLVED if status in (0, 2, 5) else ExitFlag.UNKNOWN
        iterations = int(np.sum(solver.get_stats("qp_iter")))
        return ControlAction(
            u, u - old, flag, iterations, float(solver.get_stats("time_tot"))
        )


def linear_reference_solver(
    controller: ModelPredictiveController,
    qp_solver: str = "PARTIAL_CONDENSING_HPIPM",
    directory: str | Path = "acados_build",
):
    """
    Pose the quadratic programme of a linear controller in acados.

    Only hard limits, one move per sample and no measured disturbance are supported. The
    states are those of the incremental model, followed by the last input.

    Parameters
    ----------
    controller : :class:`ModelPredictiveController`
        The controller to check.
    qp_solver : str, optional
        Name of an acados solver.
    directory : str or Path, optional
        Where to generate and build the C code.

    Returns
    -------
    callable
        ``solve(dx, u_last, setpoint)`` returns the input changes and the solver object.
        ``dx`` is the incremental state after the correction with the measurement.
    """
    import casadi as ca
    from acados_template import AcadosOcp

    A, B = np.asarray(controller.A_model, float), np.asarray(controller.Bu_model, float)
    n, m, Np = A.shape[0], B.shape[1], controller.prediction_horizon
    n_x, p = controller.model.n_states, controller.model.n_outputs
    x, u = ca.SX.sym("x", n + m), ca.SX.sym("u", m)
    ocp = AcadosOcp()
    ocp.model.x, ocp.model.u = x, u
    ocp.model.disc_dyn_expr = ca.vertcat(A @ x[:n] + B @ u, x[n:] + u)
    ocp.solver_options.N_horizon = Np
    ocp.solver_options.tf = Np * controller.sample_time
    ocp.solver_options.cost_scaling = np.ones(Np + 1)
    C = np.eye(n + m)[n_x : n_x + p]
    Q, R = np.diag(controller.output_weights**2), np.diag(controller.input_weights**2)
    ocp.cost.cost_type = ocp.cost.cost_type_0 = ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.Vx = np.vstack([C, np.zeros((m, n + m))])
    ocp.cost.Vu = np.vstack([np.zeros((p, m)), np.eye(m)])
    ocp.cost.W = np.block([[Q, np.zeros((p, m))], [np.zeros((m, p)), R]])
    ocp.cost.yref = np.zeros(p + m)
    ocp.cost.Vx_0, ocp.cost.Vu_0 = np.zeros((m, n + m)), np.eye(m)
    ocp.cost.W_0, ocp.cost.yref_0 = R, np.zeros(m)
    ocp.cost.Vx_e, ocp.cost.W_e, ocp.cost.yref_e = C, Q, np.zeros(p)
    low, high, change = controller.u_limits.T
    lower = np.concatenate([controller.y_limits[:, 0], low])
    upper = np.concatenate([controller.y_limits[:, 1], high])
    bounded = np.flatnonzero(np.isfinite(lower) | np.isfinite(upper))
    for suffix in ("", "_e"):
        setattr(ocp.constraints, f"idxbx{suffix}", n_x + bounded)
        setattr(ocp.constraints, f"lbx{suffix}", np.maximum(lower, -LARGE)[bounded])
        setattr(ocp.constraints, f"ubx{suffix}", np.minimum(upper, LARGE)[bounded])
    ocp.constraints.idxbu = np.arange(m)
    ocp.constraints.lbu = -np.minimum(change, LARGE).astype(float)
    ocp.constraints.ubu = np.minimum(change, LARGE).astype(float)
    ocp.constraints.x0 = np.zeros(n + m)
    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = "SQP"
    ocp.solver_options.nlp_solver_max_iter = 5
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.qp_solver = qp_solver
    ocp.solver_options.qp_solver_iter_max = 200
    ocp.solver_options.tol = 1e-9
    solver = _solver(ocp, f"linear_{qp_solver.lower()}_{Np}", directory)
    y_op = controller.model.y_op[controller.controlled_outputs]

    def solve(dx, u_last, setpoint):
        x0 = np.concatenate([dx, u_last])
        reference = np.zeros(p + m)
        reference[controller.controlled_outputs] = np.ravel(setpoint) - y_op
        solver.set(0, "lbx", x0)
        solver.set(0, "ubx", x0)
        for k in range(1, Np + 1):
            solver.set(k, "yref", reference if k < Np else reference[:p])
        solver.solve()
        return np.array([solver.get(k, "u") for k in range(Np)]), solver

    return solve
