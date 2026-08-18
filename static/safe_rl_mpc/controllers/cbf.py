"""QP-based high-order control-barrier safety filter."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..config import CBFConfig, RobotConfig
from ..envs.navigation import Obstacle


@dataclass
class SafetyFilterResult:
    control: np.ndarray
    nominal_control: np.ndarray
    barrier_values: np.ndarray
    constraint_residuals: np.ndarray
    intervened: bool
    success: bool
    used_fallback: bool
    backend: str
    solve_time: float
    message: str


class CBFSafetyFilter:
    r"""Project a nominal acceleration onto the CBF-admissible control set.

    For each circular obstacle, the zeroing barrier is

    ``h = ||p - p_o|| - (r_robot + r_obstacle + margin)``.

    Position has relative degree two for input ``[a, angular_acceleration]``.
    The filter therefore enforces the exponential/HOCBF condition

    ``h_ddot + (gamma1 + gamma2) h_dot + gamma1*gamma2*h >= 0``.

    This condition is affine in linear acceleration and is solved as a small
    convex QP. Angular acceleration affects position only at a higher order;
    steering around obstacles is handled predictively by the NMPC.
    """

    def __init__(self, robot: RobotConfig, config: CBFConfig) -> None:
        self.robot = robot
        self.config = config
        if config.gamma1 <= 0.0 or config.gamma2 <= 0.0:
            raise ValueError("CBF gamma values must be positive.")
        self.weights = np.diag(
            [config.control_weight_acceleration, config.control_weight_angular]
        ).astype(np.float64)

    def barrier_values(
        self, state: Iterable[float], obstacles: Sequence[Obstacle]
    ) -> np.ndarray:
        x = np.asarray(state, dtype=np.float64)
        return np.asarray(
            [
                np.linalg.norm(x[:2] - obstacle.center)
                - self.robot.radius
                - obstacle.radius
                - self.config.safety_margin
                for obstacle in obstacles
            ],
            dtype=np.float64,
        )

    def constraint_matrices(
        self, state: Iterable[float], obstacles: Sequence[Obstacle]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``A, b, h`` for affine HOCBF constraints ``A u >= b``."""

        x = np.asarray(state, dtype=np.float64)
        position = x[:2]
        theta, speed, yaw_rate = x[2], x[3], x[4]
        heading = np.array([np.cos(theta), np.sin(theta)])
        heading_normal = np.array([-np.sin(theta), np.cos(theta)])
        velocity = speed * heading
        rows: List[np.ndarray] = []
        bounds: List[float] = []
        values: List[float] = []

        for obstacle in obstacles:
            relative = position - obstacle.center
            distance = max(float(np.linalg.norm(relative)), 1.0e-9)
            radius = self.robot.radius + obstacle.radius + self.config.safety_margin
            h = distance - radius
            values.append(h)
            if h > self.config.active_distance:
                continue

            radial_velocity = float(relative @ velocity)
            h_dot = radial_velocity / distance
            # p_ddot = a*heading + v*omega*heading_normal.  Split the
            # acceleration-dependent term from the known drift.
            drift_acceleration = speed * yaw_rate * heading_normal
            drift_h_ddot = (
                (float(velocity @ velocity) + float(relative @ drift_acceleration))
                / distance
                - (radial_velocity * radial_velocity) / (distance**3)
            )
            control_coefficient = float(relative @ heading) / distance
            gain_hdot = self.config.gamma1 + self.config.gamma2
            gain_h = self.config.gamma1 * self.config.gamma2
            rhs = -(drift_h_ddot + gain_hdot * h_dot + gain_h * h)
            rows.append(np.array([control_coefficient, 0.0], dtype=np.float64))
            bounds.append(rhs)

        matrix = np.vstack(rows) if rows else np.empty((0, 2), dtype=np.float64)
        return matrix, np.asarray(bounds), np.asarray(values)

    def filter(
        self,
        state: Iterable[float],
        nominal_control: Iterable[float],
        obstacles: Sequence[Obstacle],
    ) -> SafetyFilterResult:
        start = perf_counter()
        x = np.asarray(state, dtype=np.float64)
        nominal = np.asarray(nominal_control, dtype=np.float64)
        lower, upper = self._state_dependent_control_bounds(x)
        nominal = np.clip(nominal, lower, upper)
        matrix, rhs, barrier_values = self.constraint_matrices(x, obstacles)

        backend_order = self._backend_order()
        safe_control = None
        message = ""
        used_backend = "none"
        for backend in backend_order:
            try:
                if backend == "osqp":
                    candidate, message = self._solve_osqp(nominal, matrix, rhs, lower, upper)
                else:
                    candidate, message = self._solve_scipy(nominal, matrix, rhs, lower, upper)
                if self._is_feasible(candidate, matrix, rhs, lower, upper):
                    safe_control = candidate
                    used_backend = backend
                    break
            except Exception as error:  # Solver failures must reach the safe fallback.
                message = "{} failed: {}".format(backend, error)

        used_fallback = safe_control is None
        if used_fallback:
            safe_control = self.emergency_stop(x)
            used_backend = "emergency_stop"
            message = message or "No QP backend returned a feasible point."

        residuals = matrix @ safe_control - rhs if len(rhs) else np.empty(0)
        success = self._is_feasible(safe_control, matrix, rhs, lower, upper)
        return SafetyFilterResult(
            control=safe_control,
            nominal_control=nominal,
            barrier_values=barrier_values,
            constraint_residuals=residuals,
            intervened=bool(np.linalg.norm(safe_control - nominal) > 1.0e-5),
            success=success,
            used_fallback=used_fallback,
            backend=used_backend,
            solve_time=perf_counter() - start,
            message=message,
        )

    def emergency_stop(self, state: Iterable[float]) -> np.ndarray:
        """Return maximum feasible braking and yaw-rate damping."""

        x = np.asarray(state, dtype=np.float64)
        a = np.clip(-x[3] / self.robot.dt, self.robot.acceleration_min, 0.0)
        alpha = np.clip(
            -x[4] / self.robot.dt,
            self.robot.angular_acceleration_min,
            self.robot.angular_acceleration_max,
        )
        return np.array([a, alpha], dtype=np.float64)

    def _state_dependent_control_bounds(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dt = self.robot.dt
        lower = np.array(
            [self.robot.acceleration_min, self.robot.angular_acceleration_min],
            dtype=np.float64,
        )
        upper = np.array(
            [self.robot.acceleration_max, self.robot.angular_acceleration_max],
            dtype=np.float64,
        )
        lower[0] = max(lower[0], (self.robot.v_min - state[3]) / dt)
        upper[0] = min(upper[0], (self.robot.v_max - state[3]) / dt)
        lower[1] = max(lower[1], (self.robot.omega_min - state[4]) / dt)
        upper[1] = min(upper[1], (self.robot.omega_max - state[4]) / dt)
        return lower, upper

    def _backend_order(self) -> List[str]:
        backend = self.config.backend.lower()
        if backend == "auto":
            return ["osqp", "scipy"]
        if backend not in {"osqp", "scipy"}:
            raise ValueError("CBF backend must be auto, osqp, or scipy.")
        return [backend, "scipy"] if backend == "osqp" else [backend]

    def _solve_osqp(
        self,
        nominal: np.ndarray,
        matrix: np.ndarray,
        rhs: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> Tuple[np.ndarray, str]:
        import osqp
        from scipy import sparse

        constraint_matrix = np.vstack([matrix, np.eye(2)])
        constraint_lower = np.concatenate([rhs, lower])
        constraint_upper = np.concatenate([np.full(len(rhs), np.inf), upper])
        solver = osqp.OSQP()
        solver.setup(
            P=sparse.csc_matrix(self.weights),
            q=-self.weights @ nominal,
            A=sparse.csc_matrix(constraint_matrix),
            l=constraint_lower,
            u=constraint_upper,
            verbose=False,
            polishing=False,
            eps_abs=1.0e-7,
            eps_rel=1.0e-7,
            max_iter=4000,
        )
        result = solver.solve()
        if result.x is None or result.info.status_val not in (1, 2):
            raise RuntimeError(result.info.status)
        return np.asarray(result.x, dtype=np.float64), str(result.info.status)

    def _solve_scipy(
        self,
        nominal: np.ndarray,
        matrix: np.ndarray,
        rhs: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> Tuple[np.ndarray, str]:
        def objective(control: np.ndarray) -> float:
            error = control - nominal
            return 0.5 * float(error @ self.weights @ error)

        constraints = []
        if len(rhs):
            constraints.append(
                {"type": "ineq", "fun": lambda control: matrix @ control - rhs}
            )
        result = minimize(
            objective,
            x0=np.clip(nominal, lower, upper),
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints=constraints,
            options={"ftol": 1.0e-10, "maxiter": 80, "disp": False},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return np.asarray(result.x, dtype=np.float64), str(result.message)

    def _is_feasible(
        self,
        control: np.ndarray,
        matrix: np.ndarray,
        rhs: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> bool:
        if control is None or not np.all(np.isfinite(control)):
            return False
        tol = self.config.tolerance
        return bool(
            np.all(control >= lower - tol)
            and np.all(control <= upper + tol)
            and (not len(rhs) or np.all(matrix @ control >= rhs - tol))
        )
