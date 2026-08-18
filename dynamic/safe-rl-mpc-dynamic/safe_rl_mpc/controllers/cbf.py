"""Relative-motion HOCBF-QP safety filter for static and moving obstacles."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..config import CBFConfig, RobotConfig
from ..dynamics import rk4_step
from ..envs.dynamic_navigation import MotionObstacle


@dataclass
class SafetyFilterResult:
    control: np.ndarray
    nominal_control: np.ndarray
    barrier_values: np.ndarray
    constraint_residuals: np.ndarray
    success: bool
    intervened: bool
    used_fallback: bool
    backend: str
    solve_time: float
    message: str


class CBFSafetyFilter:
    r"""Minimally modify acceleration to enforce moving-obstacle HOCBFs.

    For ``h = ||p-p_o|| - R``, position has relative degree two with
    respect to robot input ``[a, alpha]``. The affine constraint is
    ``h_ddot + (g1+g2) h_dot + g1*g2*h >= 0``. Obstacle velocity is
    included in ``h_dot`` and constant obstacle velocity is assumed over
    the instantaneous derivative. Unknown pedestrian acceleration is a
    documented robustness limitation, partially covered by the margin.
    """

    def __init__(self, robot: RobotConfig, config: CBFConfig) -> None:
        self.robot = robot
        self.config = config
        self.weight = np.diag([config.acceleration_weight, config.angular_acceleration_weight])

    def barrier_values(self, state, obstacles: Sequence[MotionObstacle]) -> np.ndarray:
        position = np.asarray(state, dtype=np.float64)[:2]
        return np.asarray(
            [
                np.linalg.norm(position - obstacle.position)
                - self.robot.radius
                - obstacle.radius
                - self.config.safety_margin
                for obstacle in obstacles
            ]
        )

    def constraint_matrices(
        self, state: Iterable[float], obstacles: Sequence[MotionObstacle]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(state, dtype=np.float64)
        theta, speed, yaw_rate = x[2], x[3], x[4]
        heading = np.array([np.cos(theta), np.sin(theta)])
        normal = np.array([-np.sin(theta), np.cos(theta)])
        robot_velocity = speed * heading
        robot_drift_acceleration = speed * yaw_rate * normal
        rows, rhs_values, h_values = [], [], []
        for obstacle in obstacles:
            relative_position = x[:2] - obstacle.position
            distance = max(float(np.linalg.norm(relative_position)), 1.0e-8)
            safe_radius = self.robot.radius + obstacle.radius + self.config.safety_margin
            h = distance - safe_radius
            h_values.append(h)
            if h > self.config.active_distance:
                continue
            relative_velocity = robot_velocity - obstacle.velocity
            radial_speed = float(relative_position @ relative_velocity)
            h_dot = radial_speed / distance
            # Constant obstacle velocity is the local CBF model. The moving
            # agents deliberately accelerate slightly in the simulator, which
            # tests feedback robustness rather than assuming perfect prediction.
            drift_h_ddot = (
                (
                    float(relative_velocity @ relative_velocity)
                    + float(relative_position @ robot_drift_acceleration)
                )
                / distance
                - radial_speed**2 / distance**3
            )
            coefficient = float(relative_position @ heading) / distance
            bound = -(
                drift_h_ddot
                + (self.config.gamma1 + self.config.gamma2) * h_dot
                + self.config.gamma1 * self.config.gamma2 * h
            )
            if obstacle.dynamic:
                # Worst-case line-of-sight pedestrian acceleration.  If the
                # true acceleration is within this bound and perception is
                # exact, satisfying this row implies the continuous-time
                # exponential HOCBF inequality for the local model.
                bound += self.config.obstacle_acceleration_bound
            rows.append([coefficient, 0.0])
            rhs_values.append(bound)
        matrix = np.asarray(rows, dtype=np.float64).reshape(-1, 2)
        return matrix, np.asarray(rhs_values), np.asarray(h_values)

    def filter(self, state, nominal_control, obstacles: Sequence[MotionObstacle]) -> SafetyFilterResult:
        start = perf_counter()
        x = np.asarray(state, dtype=np.float64)
        lower, upper = self._bounds(x)
        nominal = np.clip(np.asarray(nominal_control, dtype=np.float64), lower, upper)
        matrix, rhs, barrier_values = self.constraint_matrices(x, obstacles)
        guard_matrix, guard_rhs = self._predictive_guard(x, nominal, obstacles)
        if len(guard_rhs):
            matrix = np.vstack([matrix, guard_matrix])
            rhs = np.concatenate([rhs, guard_rhs])
        candidate = None
        message = ""
        backend_used = "none"
        requested = self.config.backend.lower()
        backends = ["osqp", "scipy"] if requested == "auto" else [requested]
        if requested not in {"auto", "osqp", "scipy"}:
            raise ValueError("CBF backend must be auto, osqp, or scipy")
        for backend in backends:
            try:
                if backend == "osqp":
                    value, message = self._solve_osqp(nominal, matrix, rhs, lower, upper)
                else:
                    value, message = self._solve_scipy(nominal, matrix, rhs, lower, upper)
                if self._feasible(value, matrix, rhs, lower, upper):
                    candidate = value
                    backend_used = backend
                    break
            except Exception as error:
                message = "{} failed: {}".format(backend, error)
        used_fallback = candidate is None
        if used_fallback:
            candidate = self.emergency_stop(x)
            backend_used = "emergency_stop"
        residuals = matrix @ candidate - rhs if len(rhs) else np.empty(0)
        return SafetyFilterResult(
            control=candidate,
            nominal_control=nominal,
            barrier_values=barrier_values,
            constraint_residuals=residuals,
            success=self._feasible(candidate, matrix, rhs, lower, upper),
            intervened=bool(np.linalg.norm(candidate - nominal) > 1.0e-5),
            used_fallback=used_fallback,
            backend=backend_used,
            solve_time=perf_counter() - start,
            message=message,
        )

    def emergency_stop(self, state) -> np.ndarray:
        x = np.asarray(state, dtype=np.float64)
        return np.array(
            [
                np.clip(-x[3] / self.robot.dt, self.robot.acceleration_min, 0.0),
                np.clip(
                    -x[4] / self.robot.dt,
                    self.robot.angular_acceleration_min,
                    self.robot.angular_acceleration_max,
                ),
            ]
        )

    def _predictive_guard(self, state, nominal, obstacles):
        """Return sampled-data backup-set constraints for imminent collisions.

        The continuous HOCBF has direct authority through longitudinal
        acceleration but cannot instantly redirect a second-order unicycle.
        This guard checks the constant-control nominal rollout against the
        same constant-velocity crowd model.  When that rollout enters the
        protected set, the QP receives an additional linear braking row.  It
        is a conservative sampled-data companion to the analytic HOCBF and
        prevents the filter from waiting until a lateral crossing is
        longitudinally uncontrollable.
        """

        horizon = self.config.predictive_guard_horizon
        if horizon <= 0.0:
            return np.empty((0, 2)), np.empty(0)
        steps = max(1, int(np.ceil(horizon / self.robot.dt)))

        def rollout_positions(control):
            predicted_state = np.asarray(state, dtype=np.float64).copy()
            positions = []
            for _ in range(steps):
                predicted_state = rk4_step(
                    predicted_state, control, self.robot.dt, self.robot
                )
                positions.append(predicted_state[:2].copy())
            return np.asarray(positions)

        robot_positions = rollout_positions(nominal)
        epsilon = np.array([0.025, 0.025])
        sensitivities = []
        for control_index in range(2):
            perturbed = nominal.copy()
            perturbed[control_index] += epsilon[control_index]
            sensitivities.append(
                (rollout_positions(perturbed) - robot_positions)
                / epsilon[control_index]
            )
        # Shape: [time, xy, input].
        position_jacobian = np.stack(sensitivities, axis=-1)
        rows, bounds = [], []
        for obstacle in obstacles:
            times = self.robot.dt * (np.arange(steps) + 1)
            obstacle_positions = obstacle.position[None, :] + times[:, None] * obstacle.velocity
            distances = np.linalg.norm(robot_positions - obstacle_positions, axis=1)
            protected = (
                self.robot.radius
                + obstacle.radius
                + self.config.safety_margin
                + self.config.predictive_guard_margin
            )
            index = int(np.argmin(distances))
            clearance = distances[index] - protected
            if clearance >= 0.0:
                continue
            relative = robot_positions[index] - obstacle_positions[index]
            normal = relative / max(float(np.linalg.norm(relative)), 1.0e-8)
            gradient = normal @ position_jacobian[index]
            if np.linalg.norm(gradient) > 1.0e-7:
                # First-order sampled-data barrier at the predicted closest
                # approach: clearance(u) ~= clearance(u0)+J(u-u0) >= 0.
                rows.append(gradient)
                bounds.append(-clearance + float(gradient @ nominal))
            else:
                # Degenerate head-on geometry: steering has zero first-order
                # distance sensitivity, so enforce early braking.
                time_to_hazard = times[index]
                acceleration_upper = min(
                    0.0,
                    -self.config.predictive_braking_gain
                    * max(float(state[3]), 0.0)
                    / max(time_to_hazard, self.robot.dt),
                )
                rows.append([-1.0, 0.0])
                bounds.append(-acceleration_upper)
        return np.asarray(rows, dtype=np.float64).reshape(-1, 2), np.asarray(bounds)

    def _bounds(self, state: np.ndarray):
        dt = self.robot.dt
        lower = np.array([self.robot.acceleration_min, self.robot.angular_acceleration_min])
        upper = np.array([self.robot.acceleration_max, self.robot.angular_acceleration_max])
        lower[0] = max(lower[0], (self.robot.v_min - state[3]) / dt)
        upper[0] = min(upper[0], (self.robot.v_max - state[3]) / dt)
        lower[1] = max(lower[1], (self.robot.omega_min - state[4]) / dt)
        upper[1] = min(upper[1], (self.robot.omega_max - state[4]) / dt)
        return lower, upper

    def _solve_osqp(self, nominal, matrix, rhs, lower, upper):
        import osqp
        from scipy import sparse

        constraints = np.vstack([matrix, np.eye(2)])
        l = np.concatenate([rhs, lower])
        u = np.concatenate([np.full(len(rhs), np.inf), upper])
        solver = osqp.OSQP()
        solver.setup(
            P=sparse.csc_matrix(self.weight),
            q=-self.weight @ nominal,
            A=sparse.csc_matrix(constraints),
            l=l,
            u=u,
            verbose=False,
            polishing=False,
            eps_abs=1.0e-6,
            eps_rel=1.0e-6,
            max_iter=3000,
        )
        result = solver.solve()
        if result.x is None or result.info.status_val not in (1, 2):
            raise RuntimeError(result.info.status)
        return np.asarray(result.x), str(result.info.status)

    def _solve_scipy(self, nominal, matrix, rhs, lower, upper):
        def objective(control):
            error = control - nominal
            return 0.5 * float(error @ self.weight @ error)

        constraints = []
        if len(rhs):
            constraints = [{"type": "ineq", "fun": lambda value: matrix @ value - rhs}]
        result = minimize(
            objective,
            nominal,
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints=constraints,
            options={"ftol": 1.0e-10, "maxiter": 60, "disp": False},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return np.asarray(result.x), str(result.message)

    def _feasible(self, value, matrix, rhs, lower, upper) -> bool:
        if value is None or not np.all(np.isfinite(value)):
            return False
        tolerance = self.config.tolerance
        return bool(
            np.all(value >= lower - tolerance)
            and np.all(value <= upper + tolerance)
            and (not len(rhs) or np.all(matrix @ value >= rhs - tolerance))
        )
