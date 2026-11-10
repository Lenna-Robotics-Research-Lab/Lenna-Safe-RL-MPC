"""Unified real-time-iteration MPC-HOCBF quadratic program.

The controller performs one sequential-quadratic-programming (SQP) real-time
iteration per control sample.  Nonlinear RK4 dynamics and the moving-obstacle
HOCBFs are linearized about the shifted previous solution.  State deviations
are condensed out, leaving one QP whose variables are the complete horizon of
control increments and (safe modes only) explicit HOCBF relaxation variables.

This is deliberately different from an MPC followed by a CBF projection: the
tracking objective, dynamics, actuator/state limits, and safety inequalities
are optimized together, and the first control returned by that one QP is sent
to the plant.  Non-zero safety slack is exposed in ``MPCResult`` and must not be
reported as a formal safety guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import List, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import LinearConstraint, minimize

from ..config import CBFConfig, MPCConfig, RobotConfig
from ..dynamics import rk4_step, wrap_angle
from ..envs.dynamic_navigation import MotionObstacle

import os
import warnings
from pathlib import Path


@dataclass
class MPCResult:
    control: np.ndarray
    predicted_states: np.ndarray
    objective: float
    success: bool
    backend: str
    solve_time: float
    message: str
    safety_feasible: bool
    max_hocbf_slack: float
    min_hocbf_residual: float
    min_predicted_hocbf_residual: float


def hocbf_terms(
    state: np.ndarray,
    control: np.ndarray,
    obstacle: MotionObstacle,
    center: np.ndarray,
    safe_radius: float,
    gamma1: float,
    gamma2: float,
    obstacle_acceleration_bound: float,
) -> np.ndarray:
    """Return ``[h, psi1, psi2]`` for a squared-distance HOCBF.

    ``psi2`` contains a worst-case line-of-sight obstacle acceleration term.
    The obstacle is otherwise predicted with constant velocity over the MPC
    horizon.  All three nested-set values are constrained by the unified QP.
    """

    x = np.asarray(state, dtype=np.float64)
    u = np.asarray(control, dtype=np.float64)
    relative_position = x[:2] - np.asarray(center, dtype=np.float64)
    heading = np.array([np.cos(x[2]), np.sin(x[2])])
    normal = np.array([-np.sin(x[2]), np.cos(x[2])])
    robot_velocity = x[3] * heading
    relative_velocity = robot_velocity - obstacle.velocity
    robot_acceleration = u[0] * heading + x[3] * x[4] * normal

    h = float(relative_position @ relative_position - safe_radius**2)
    h_dot = float(2.0 * relative_position @ relative_velocity)
    h_ddot = float(
        2.0 * relative_velocity @ relative_velocity
        + 2.0 * relative_position @ robot_acceleration
    )
    if obstacle.dynamic:
        h_ddot -= 2.0 * float(np.linalg.norm(relative_position)) * float(
            obstacle_acceleration_bound
        )
    psi1 = h_dot + gamma1 * h
    psi2 = h_ddot + (gamma1 + gamma2) * h_dot + gamma1 * gamma2 * h
    return np.array([h, psi1, psi2], dtype=np.float64)


class UnifiedMPCQP:
    """Horizon-wide MPC QP, optionally including embedded robust HOCBF rows."""

    def __init__(
        self,
        robot: RobotConfig,
        mpc: MPCConfig,
        cbf: CBFConfig,
        obstacle_count: int,
        use_hocbf: bool,
    ) -> None:
        if mpc.horizon < 10:
            raise ValueError("MPC horizon must be at least 10")
        if obstacle_count < 0:
            raise ValueError("obstacle_count must be non-negative")
        self.robot = robot
        self.config = mpc
        self.cbf = cbf
        self.obstacle_count = int(obstacle_count)
        self.use_hocbf = bool(use_hocbf)
        self.previous_controls = np.zeros((mpc.horizon, 2), dtype=np.float64)
        self.previous_applied = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.previous_controls.fill(0.0)
        self.previous_applied.fill(0.0)

    def notify_applied_control(self, control) -> None:
        self.previous_applied = np.asarray(control, dtype=np.float64).copy()

    def tracking_control(self, state, subgoal) -> np.ndarray:
        state = np.asarray(state, dtype=np.float64)
        delta = np.asarray(subgoal, dtype=np.float64) - state[:2]
        distance = float(np.linalg.norm(delta))
        desired_heading = np.arctan2(delta[1], delta[0]) if distance > 1.0e-8 else state[2]
        heading_error = float(wrap_angle(desired_heading - state[2]))
        desired_speed = min(self.robot.v_max, distance) * max(0.0, np.cos(heading_error))
        desired_yaw = np.clip(2.2 * heading_error, self.robot.omega_min, self.robot.omega_max)
        return np.clip(
            [2.0 * (desired_speed - state[3]), 3.0 * (desired_yaw - state[4])],
            [self.robot.acceleration_min, self.robot.angular_acceleration_min],
            [self.robot.acceleration_max, self.robot.angular_acceleration_max],
        )

    def solve(self, state, subgoal, obstacles: Sequence[MotionObstacle]) -> MPCResult:
        started = perf_counter()
        x0 = np.asarray(state, dtype=np.float64)
        goal = np.asarray(subgoal, dtype=np.float64)
        if len(obstacles) != self.obstacle_count:
            raise ValueError("MPC obstacle count changed after construction")
        try:
            reference_controls = self._reference_controls(x0, goal)
            reference_states = self._rollout(x0, reference_controls)
            sensitivities = self._condensed_sensitivities(reference_states, reference_controls)
            problem = self._build_qp(
                reference_states, reference_controls, sensitivities, goal, obstacles
            )
            solution, backend, message = self._solve_qp(*problem[:5])
            delta_controls = solution[: 2 * self.config.horizon].reshape(-1, 2)
            controls = reference_controls + delta_controls
            states = self._rollout(x0, controls)
            max_slack = (
                float(np.max(np.maximum(solution[2 * self.config.horizon :], 0.0)))
                if len(solution) > 2 * self.config.horizon
                else 0.0
            )
            current_residual = self._current_hocbf_residual(
                states[0], controls[0], obstacles
            )
            predicted_residual = self._minimum_actual_hocbf(
                states, controls, obstacles
            )
            safety_feasible = bool(
                not self.use_hocbf
                or current_residual >= -5.0 * self.config.solver_tolerance
            )
            self._accept(controls)
            return MPCResult(
                control=controls[0].copy(),
                predicted_states=states,
                objective=float(0.5 * solution @ problem[0] @ solution + problem[1] @ solution),
                success=True,
                backend=backend,
                solve_time=perf_counter() - started,
                message=message,
                safety_feasible=safety_feasible,
                max_hocbf_slack=max_slack,
                min_hocbf_residual=current_residual,
                min_predicted_hocbf_residual=predicted_residual,
            )
        except Exception as error:
            if self.use_hocbf and self.config.cbf_failure_mpc_recovery:
                try:
                    return self._recover_without_cbf(x0, goal, obstacles, started, error)
                except Exception as recovery_error:
                    error = RuntimeError(f"{error}; MPC recovery rejected: {recovery_error}")
            control = self._emergency_stop(x0)
            controls = np.tile(control, (self.config.horizon, 1))
            states = self._rollout(x0, controls)
            return MPCResult(
                control=control,
                predicted_states=states,
                objective=float("inf"),
                success=False,
                backend="emergency_stop",
                solve_time=perf_counter() - started,
                message=str(error),
                safety_feasible=False if self.use_hocbf else True,
                max_hocbf_slack=float("inf") if self.use_hocbf else 0.0,
                min_hocbf_residual=self._current_hocbf_residual(
                    states[0], controls[0], obstacles
                ),
                min_predicted_hocbf_residual=self._minimum_actual_hocbf(
                    states, controls, obstacles
                ),
            )

    def _recover_without_cbf(self, state, goal, obstacles, started, original_error):
        # A separate builder preserves normal CBF mode for the next sample.
        builder = UnifiedMPCQP(self.robot, self.config, self.cbf,
                               self.obstacle_count, use_hocbf=False)
        builder.previous_controls = self.previous_controls.copy()
        builder.previous_applied = self.previous_applied.copy()
        reference = builder._reference_controls(state, goal)
        states = builder._rollout(state, reference)
        sensitivities = builder._condensed_sensitivities(states, reference)
        problem = builder._build_qp(states, reference, sensitivities, goal, obstacles)
        solution, backend, message = builder._solve_qp(*problem[:5])
        controls = reference + solution[:2 * self.config.horizon].reshape(-1, 2)
        self._validate_recovery(state, controls, obstacles)
        states = self._rollout(state, controls)
        self._accept(controls)
        return MPCResult(
            control=controls[0].copy(), predicted_states=states,
            objective=float(.5 * solution @ problem[0] @ solution + problem[1] @ solution),
            # Preserve original QP failure for counters and RL feedback.
            success=False, backend="mpc_recovery_" + backend,
            solve_time=perf_counter() - started,
            message=f"CBF QP failed: {original_error}; validated MPC recovery: {message}",
            safety_feasible=False, max_hocbf_slack=float("inf"),
            min_hocbf_residual=self._current_hocbf_residual(state, controls[0], obstacles),
            min_predicted_hocbf_residual=self._minimum_actual_hocbf(states, controls, obstacles),
        )

    def _validate_recovery(self, state, controls, obstacles):
        robot = self.robot
        if not np.all(np.isfinite(controls)):
            raise ValueError("nonfinite control")
        lower = np.array([robot.acceleration_min, robot.angular_acceleration_min])
        upper = np.array([robot.acceleration_max, robot.angular_acceleration_max])
        tolerance = 10 * self.config.solver_tolerance
        if np.any(controls < lower - tolerance) or np.any(controls > upper + tolerance):
            raise ValueError("actuator limits")
        x = np.asarray(state).copy()
        # Screen intermediate samples too; this is not a robust safety proof.
        for k, u in enumerate(controls):
            for j in range(5):
                x = rk4_step(x, u, robot.dt / 5, None)
                if (not np.all(np.isfinite(x)) or
                    x[3] < robot.v_min - tolerance or x[3] > robot.v_max + tolerance or
                    x[4] < robot.omega_min - tolerance or x[4] > robot.omega_max + tolerance):
                    raise ValueError("nonlinear state limits")
                t = (k + (j + 1) / 5) * robot.dt
                for obstacle in obstacles:
                    clearance = np.linalg.norm(x[:2] - obstacle.predicted_position(t))
                    if clearance < robot.radius + obstacle.radius + .001:
                        raise ValueError("nonlinear obstacle clearance")

    def _reference_controls(self, state: np.ndarray, subgoal: np.ndarray) -> np.ndarray:
        controls = self.previous_controls.copy()
        if np.linalg.norm(controls) < 1.0e-8:
            predicted = state.copy()
            for k in range(self.config.horizon):
                controls[k] = self.tracking_control(predicted, subgoal)
                predicted = rk4_step(predicted, controls[k], self.robot.dt, None)
        return controls

    def _rollout(self, state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        states = np.empty((self.config.horizon + 1, 5), dtype=np.float64)
        states[0] = state
        for k, control in enumerate(controls):
            states[k + 1] = rk4_step(states[k], control, self.robot.dt, None)
        return states

    def _linearize_dynamics(self, state: np.ndarray, control: np.ndarray):
        state_epsilon = 1.0e-5
        control_epsilon = 1.0e-5
        a_matrix = np.empty((5, 5), dtype=np.float64)
        b_matrix = np.empty((5, 2), dtype=np.float64)
        for index in range(5):
            perturbation = np.zeros(5)
            perturbation[index] = state_epsilon
            plus = rk4_step(state + perturbation, control, self.robot.dt, None)
            minus = rk4_step(state - perturbation, control, self.robot.dt, None)
            a_matrix[:, index] = (plus - minus) / (2.0 * state_epsilon)
        for index in range(2):
            perturbation = np.zeros(2)
            perturbation[index] = control_epsilon
            plus = rk4_step(state, control + perturbation, self.robot.dt, None)
            minus = rk4_step(state, control - perturbation, self.robot.dt, None)
            b_matrix[:, index] = (plus - minus) / (2.0 * control_epsilon)
        return a_matrix, b_matrix

    def _condensed_sensitivities(self, states, controls) -> List[np.ndarray]:
        control_dimension = 2 * self.config.horizon
        sensitivities = [np.zeros((5, control_dimension), dtype=np.float64)]
        for k in range(self.config.horizon):
            a_matrix, b_matrix = self._linearize_dynamics(states[k], controls[k])
            next_sensitivity = a_matrix @ sensitivities[-1]
            next_sensitivity[:, 2 * k : 2 * k + 2] += b_matrix
            sensitivities.append(next_sensitivity)
        return sensitivities

    @staticmethod
    def _add_quadratic(p_matrix, q_vector, mapping, offset, weight):
        p_matrix[: mapping.shape[1], : mapping.shape[1]] += 2.0 * mapping.T @ weight @ mapping
        q_vector[: mapping.shape[1]] += 2.0 * mapping.T @ weight @ offset

    def _build_qp(self, states, controls, sensitivities, subgoal, obstacles):
        horizon = self.config.horizon
        control_dimension = 2 * horizon
        slack_dimension = 3 * horizon * self.obstacle_count if self.use_hocbf else 0
        dimension = control_dimension + slack_dimension
        p_matrix = np.eye(dimension, dtype=np.float64) * self.config.qp_regularization
        q_vector = np.zeros(dimension, dtype=np.float64)

        # With position_weight=0, position tracking enters only through the
        # terminal cost below. Intermediate heading/speed costs are retained.
        q_state = np.diag(
            [
                self.config.position_weight,
                self.config.position_weight,
                self.config.heading_weight,
                self.config.speed_weight,
                0.05,
            ]
        )
        r_control = np.diag(
            [self.config.acceleration_weight, self.config.angular_acceleration_weight]
        )
        for k in range(horizon):
            delta = subgoal - states[k, :2]
            distance = float(np.linalg.norm(delta))
            raw_heading = np.arctan2(delta[1], delta[0]) if distance > 1.0e-8 else states[k, 2]
            target_heading = states[k, 2] + float(wrap_angle(raw_heading - states[k, 2]))
            desired_speed = min(self.robot.v_max, distance)
            target = np.array([*subgoal, target_heading, desired_speed, 0.0])
            self._add_quadratic(
                p_matrix,
                q_vector,
                sensitivities[k],
                states[k] - target,
                q_state,
            )
            selector = np.zeros((2, control_dimension), dtype=np.float64)
            selector[:, 2 * k : 2 * k + 2] = np.eye(2)
            self._add_quadratic(
                p_matrix, q_vector, selector, controls[k], r_control
            )
            rate_mapping = selector.copy()
            rate_offset = controls[k].copy()
            if k == 0:
                rate_offset -= self.previous_applied
            else:
                rate_mapping[:, 2 * (k - 1) : 2 * k] -= np.eye(2)
                rate_offset -= controls[k - 1]
            self._add_quadratic(
                p_matrix,
                q_vector,
                rate_mapping,
                rate_offset,
                self.config.control_rate_weight * np.eye(2),
            )

        terminal_weight = self.config.terminal_weight * np.diag([1.0, 1.0, 0.0, 0.0, 0.0])
        terminal_target = np.array([*subgoal, states[-1, 2], states[-1, 3], states[-1, 4]])
        self._add_quadratic(
            p_matrix,
            q_vector,
            sensitivities[-1],
            states[-1] - terminal_target,
            terminal_weight,
        )
        if slack_dimension:
            start = control_dimension
            p_matrix[start:, start:] += 2.0 * self.config.obstacle_slack_weight * np.eye(
                slack_dimension
            )

        rows: List[np.ndarray] = []
        lower_bounds: List[float] = []
        upper_bounds: List[float] = []

        def add_row(coefficients, lower=-np.inf, upper=np.inf):
            row = np.zeros(dimension, dtype=np.float64)
            row[:control_dimension] = coefficients
            rows.append(row)
            lower_bounds.append(float(lower))
            upper_bounds.append(float(upper))
            return row

        for k in range(horizon):
            for index, (physical_lower, physical_upper, trust) in enumerate(
                [
                    (
                        self.robot.acceleration_min,
                        self.robot.acceleration_max,
                        self.config.trust_region_acceleration,
                    ),
                    (
                        self.robot.angular_acceleration_min,
                        self.robot.angular_acceleration_max,
                        self.config.trust_region_angular_acceleration,
                    ),
                ]
            ):
                coefficient = np.zeros(control_dimension)
                coefficient[2 * k + index] = 1.0
                add_row(
                    coefficient,
                    max(-trust, physical_lower - controls[k, index]),
                    min(trust, physical_upper - controls[k, index]),
                )
            for state_index, state_lower, state_upper in [
                (3, self.robot.v_min, self.robot.v_max),
                (4, self.robot.omega_min, self.robot.omega_max),
            ]:
                add_row(
                    sensitivities[k + 1][state_index],
                    state_lower - states[k + 1, state_index],
                    state_upper - states[k + 1, state_index],
                )
        collision_buffer = 1.0e-3  # 1 mm beyond physical radii

        for k in range(1, horizon + 1):
            position_sensitivity = sensitivities[k][:2, :]

            for obstacle in obstacles:
                center = obstacle.predicted_position(k * self.robot.dt)
                relative = states[k, :2] - center
                radius = (
                    self.robot.radius
                    + obstacle.radius
                    + collision_buffer
                )

                coefficient = 2.0 * relative @ position_sensitivity
                lower = radius**2 - float(relative @ relative)

                add_row(coefficient, lower=lower, upper=np.inf)
        if self.use_hocbf:
            for k in range(horizon):
                selector = np.zeros((2, control_dimension), dtype=np.float64)
                selector[:, 2 * k : 2 * k + 2] = np.eye(2)
                for obstacle_index, obstacle in enumerate(obstacles):
                    center = obstacle.predicted_position(k * self.robot.dt)
                    radius = self.robot.radius + obstacle.radius + self.cbf.safety_margin
                    values, state_gradient, control_gradient = self._linearize_hocbf(
                        states[k], controls[k], obstacle, center, radius
                    )
                    for term_index in range(3):
                        coefficient = (
                            state_gradient[term_index] @ sensitivities[k]
                            + control_gradient[term_index] @ selector
                        )
                        row = add_row(coefficient, -values[term_index], np.inf)
                        slack_index = (
                            control_dimension
                            + 3 * (k * self.obstacle_count + obstacle_index)
                            + term_index
                        )
                        # psi2 at k=0 directly constrains the control that will
                        # be applied now, so keep it hard. Future predictions
                        # and the uncontrollable initial h/psi1 checks retain
                        # explicit slack to avoid hiding infeasibility.
                        if not (k == 0 and term_index == 2):
                            row[slack_index] = 1.0
            for slack_index in range(control_dimension, dimension):
                row = np.zeros(dimension, dtype=np.float64)
                row[slack_index] = 1.0
                rows.append(row)
                lower_bounds.append(0.0)
                upper_bounds.append(np.inf)

        p_matrix = 0.5 * (p_matrix + p_matrix.T)
        constraint_matrix = np.vstack(rows) if rows else np.empty((0, dimension))
        return (
            p_matrix,
            q_vector,
            constraint_matrix,
            np.asarray(lower_bounds),
            np.asarray(upper_bounds),
            states,
        )

    def _linearize_hocbf(self, state, control, obstacle, center, radius):
        values = hocbf_terms(
            state,
            control,
            obstacle,
            center,
            radius,
            self.config.cbf_gamma1,
            self.config.cbf_gamma2,
            self.cbf.obstacle_acceleration_bound,
        )
        state_gradient = np.empty((3, 5), dtype=np.float64)
        control_gradient = np.empty((3, 2), dtype=np.float64)
        epsilon = 1.0e-5
        for index in range(5):
            perturbation = np.zeros(5)
            perturbation[index] = epsilon
            plus = hocbf_terms(
                state + perturbation,
                control,
                obstacle,
                center,
                radius,
                self.config.cbf_gamma1,
                self.config.cbf_gamma2,
                self.cbf.obstacle_acceleration_bound,
            )
            minus = hocbf_terms(
                state - perturbation,
                control,
                obstacle,
                center,
                radius,
                self.config.cbf_gamma1,
                self.config.cbf_gamma2,
                self.cbf.obstacle_acceleration_bound,
            )
            state_gradient[:, index] = (plus - minus) / (2.0 * epsilon)
        for index in range(2):
            perturbation = np.zeros(2)
            perturbation[index] = epsilon
            plus = hocbf_terms(
                state,
                control + perturbation,
                obstacle,
                center,
                radius,
                self.config.cbf_gamma1,
                self.config.cbf_gamma2,
                self.cbf.obstacle_acceleration_bound,
            )
            minus = hocbf_terms(
                state,
                control - perturbation,
                obstacle,
                center,
                radius,
                self.config.cbf_gamma1,
                self.config.cbf_gamma2,
                self.cbf.obstacle_acceleration_bound,
            )
            control_gradient[:, index] = (plus - minus) / (2.0 * epsilon)
        return values, state_gradient, control_gradient

    def _solve_qp(self, p_matrix, q_vector, matrix, lower, upper):
        requested = self.config.backend.lower()
        if requested not in {"auto", "osqp", "scipy"}:
            raise ValueError("unified QP backend must be auto, osqp, or scipy")
        if requested == "auto":
            # SciPy is the dependency fallback when OSQP is unavailable. Do
            # not launch a second, potentially long nonlinear optimizer after
            # OSQP has already diagnosed this particular QP as infeasible.
            try:
                import osqp  # noqa: F401

                backends = ["osqp"]
            except ImportError:
                backends = ["scipy"]
        else:
            backends = [requested]
        messages = []
        for backend in backends:
            try:
                if backend == "osqp":
                    import osqp

                    solver = osqp.OSQP()
                    solver.setup(
                        P=sparse.csc_matrix(p_matrix),
                        q=q_vector,
                        A=sparse.csc_matrix(matrix),
                        l=lower,
                        u=upper,
                        verbose=False,
                        polishing=True,
                        eps_abs=self.config.solver_tolerance,
                        eps_rel=self.config.solver_tolerance,
                        max_iter=self.config.max_iterations,
                    )
                    # result = solver.solve()
                    # if result.x is None or result.info.status_val not in (1, 2):
                    #     raise RuntimeError(result.info.status)
                    result = solver.solve()

                    failed = (
                        result.x is None
                        or result.info.status_val not in (1, 2)
                    )

                    # Diagnostic only: enabled through an environment variable.
                    dump_name = os.environ.get("MPC_QP_DUMP")

                    if failed and dump_name:
                        dump_path = Path(dump_name)

                        # Preserve the first failure, not the later deadlock.
                        if not dump_path.exists():
                            try:
                                dump_path.parent.mkdir(
                                    parents=True, exist_ok=True
                                )

                                def dense(value):
                                    if sparse.issparse(value):
                                        return value.toarray()
                                    return np.asarray(value)

                                np.savez_compressed(
                                    dump_path,
                                    P=dense(p_matrix),
                                    q=np.asarray(q_vector),
                                    A=dense(matrix),
                                    lower=np.asarray(lower),
                                    upper=np.asarray(upper),
                                    eps_abs=self.config.solver_tolerance,
                                    eps_rel=self.config.solver_tolerance,
                                    max_iter=self.config.max_iterations,
                                    status=str(result.info.status),
                                    status_val=int(result.info.status_val),
                                    iterations=int(result.info.iter),
                                    primal_residual=float(
                                        result.info.prim_res
                                    ),
                                    dual_residual=float(
                                        result.info.dual_res
                                    ),
                                    run_time_s=float(result.info.run_time),
                                    x=(
                                        np.asarray(result.x)
                                        if result.x is not None
                                        else np.empty(0)
                                    ),
                                    osqp_version=str(osqp.__version__),
                                    numpy_version=str(np.__version__),
                                )
                                print(
                                    f"Saved first failed QP: {dump_path}",
                                    flush=True,
                                )
                            except Exception as dump_error:
                                warnings.warn(
                                    f"Could not save QP diagnostic: "
                                    f"{dump_error}"
                                )

                    if failed:
                        raise RuntimeError(result.info.status)
                    candidate = np.asarray(result.x, dtype=np.float64)
                    message = str(result.info.status)
                else:
                    objective = lambda value: 0.5 * value @ p_matrix @ value + q_vector @ value
                    gradient = lambda value: p_matrix @ value + q_vector
                    result = minimize(
                        objective,
                        np.zeros(len(q_vector)),
                        jac=gradient,
                        method="SLSQP",
                        constraints=[LinearConstraint(matrix, lower, upper)],
                        options={
                            "ftol": self.config.solver_tolerance,
                            "maxiter": min(self.config.max_iterations, 500),
                            "disp": False,
                        },
                    )
                    if not result.success:
                        raise RuntimeError(result.message)
                    candidate = np.asarray(result.x, dtype=np.float64)
                    message = str(result.message)
                value = matrix @ candidate
                violation = max(
                    float(np.max(np.maximum(lower - value, 0.0))),
                    float(np.max(np.maximum(value - upper, 0.0))),
                )
                if violation > 10.0 * self.config.solver_tolerance:
                    raise RuntimeError("maximum QP violation {:.3e}".format(violation))
                return candidate, backend, message
            except Exception as error:
                messages.append("{}: {}".format(backend, error))
        raise RuntimeError("; ".join(messages))

    def _minimum_actual_hocbf(self, states, controls, obstacles) -> float:
        if not self.use_hocbf or not obstacles:
            return float("inf")
        values = []
        for k in range(self.config.horizon):
            for obstacle in obstacles:
                center = obstacle.predicted_position(k * self.robot.dt)
                radius = self.robot.radius + obstacle.radius + self.cbf.safety_margin
                values.extend(
                    hocbf_terms(
                        states[k],
                        controls[k],
                        obstacle,
                        center,
                        radius,
                        self.config.cbf_gamma1,
                        self.config.cbf_gamma2,
                        self.cbf.obstacle_acceleration_bound,
                    )
                )
        return float(np.min(values))

    def _current_hocbf_residual(self, state, control, obstacles) -> float:
        if not self.use_hocbf or not obstacles:
            return float("inf")
        values = []
        for obstacle in obstacles:
            radius = self.robot.radius + obstacle.radius + self.cbf.safety_margin
            values.extend(
                hocbf_terms(
                    state,
                    control,
                    obstacle,
                    obstacle.position,
                    radius,
                    self.config.cbf_gamma1,
                    self.config.cbf_gamma2,
                    self.cbf.obstacle_acceleration_bound,
                )
            )
        return float(np.min(values))

    def _emergency_stop(self, state) -> np.ndarray:
        return np.array(
            [
                np.clip(
                    -state[3] / self.robot.dt,
                    self.robot.acceleration_min,
                    self.robot.acceleration_max,
                ),
                np.clip(
                    -state[4] / self.robot.dt,
                    self.robot.angular_acceleration_min,
                    self.robot.angular_acceleration_max,
                ),
            ]
        )

    def _accept(self, controls) -> None:
        self.previous_controls = np.vstack([controls[1:], controls[-1:]])
