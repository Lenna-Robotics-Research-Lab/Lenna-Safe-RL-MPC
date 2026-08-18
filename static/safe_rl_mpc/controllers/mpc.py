"""Nonlinear MPC with CasADi/IPOPT and SciPy/SLSQP backends."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..config import MPCConfig, RobotConfig
from ..dynamics import rk4_step, wrap_angle
from ..envs.navigation import Obstacle


@dataclass
class MPCResult:
    control: np.ndarray
    predicted_states: np.ndarray
    objective: float
    success: bool
    backend: str
    solve_time: float
    message: str


class NonlinearMPC:
    """Track a 2-D subgoal subject to dynamics, actuator, and obstacle constraints."""

    def __init__(
        self,
        robot: RobotConfig,
        config: MPCConfig,
        obstacles: Sequence[Obstacle],
    ) -> None:
        if config.horizon < 10:
            raise ValueError("The MPC horizon must be at least 10 steps.")
        self.robot = robot
        self.config = config
        self.obstacles = list(obstacles)
        self.previous_controls = np.zeros((config.horizon, 2), dtype=np.float64)
        self.previous_applied_control = np.zeros(2, dtype=np.float64)
        self._casadi_problem = None
        self._casadi_error = ""
        if config.backend.lower() in {"auto", "casadi"}:
            try:
                self._casadi_problem = _CasadiProblem(robot, config, self.obstacles)
            except Exception as error:
                self._casadi_error = str(error)
                if config.backend.lower() == "casadi":
                    raise RuntimeError(
                        "CasADi/IPOPT backend initialization failed: {}".format(error)
                    ) from error

    def reset(self) -> None:
        self.previous_controls.fill(0.0)
        self.previous_applied_control.fill(0.0)

    def notify_applied_control(self, control: np.ndarray) -> None:
        """Tell the rate-penalty model which (filtered) command reached the plant."""

        self.previous_applied_control = np.asarray(control, dtype=np.float64).copy()

    def solve(self, state: np.ndarray, subgoal: np.ndarray) -> MPCResult:
        state = np.asarray(state, dtype=np.float64)
        subgoal = np.asarray(subgoal, dtype=np.float64)
        start = perf_counter()

        if self._casadi_problem is not None:
            try:
                result = self._casadi_problem.solve(
                    state,
                    subgoal,
                    self.previous_controls,
                    self.previous_applied_control,
                )
                result.solve_time = perf_counter() - start
                if result.success:
                    self._accept_solution(result.control, self._casadi_problem.last_controls)
                    return result
            except Exception as error:
                self._casadi_error = str(error)

        try:
            result, controls = self._solve_scipy(state, subgoal)
            result.solve_time = perf_counter() - start
            if result.success:
                self._accept_solution(result.control, controls)
            return result
        except Exception as error:
            control = self._tracking_fallback(state, subgoal)
            prediction = self._rollout(state, np.tile(control, (self.config.horizon, 1)))
            return MPCResult(
                control=control,
                predicted_states=prediction,
                objective=float("inf"),
                success=False,
                backend="tracking_fallback",
                solve_time=perf_counter() - start,
                message="MPC solvers failed. CasADi: {}; SciPy: {}".format(
                    self._casadi_error or "not available", error
                ),
            )

    def _accept_solution(self, first_control: np.ndarray, controls: np.ndarray) -> None:
        shifted = np.vstack([controls[1:], controls[-1:]])
        self.previous_controls = shifted
        # This is replaced by the filtered action through notify_applied_control.
        self.previous_applied_control = np.asarray(first_control).copy()

    def _solve_scipy(self, state: np.ndarray, subgoal: np.ndarray) -> Tuple[MPCResult, np.ndarray]:
        horizon = self.config.horizon
        lower = np.tile(
            [self.robot.acceleration_min, self.robot.angular_acceleration_min], horizon
        )
        upper = np.tile(
            [self.robot.acceleration_max, self.robot.angular_acceleration_max], horizon
        )
        guess = self.previous_controls.copy()
        if np.linalg.norm(guess) < 1.0e-9:
            guess[:] = self._tracking_fallback(state, subgoal)

        def unpack(flat: np.ndarray) -> np.ndarray:
            return flat.reshape(horizon, 2)

        def objective(flat: np.ndarray) -> float:
            controls = unpack(flat)
            states = self._rollout(state, controls)
            return self._objective(states, controls, subgoal)

        def constraints(flat: np.ndarray) -> np.ndarray:
            states = self._rollout(state, unpack(flat))[1:]
            values: List[float] = []
            values.extend(states[:, 3] - self.robot.v_min)
            values.extend(self.robot.v_max - states[:, 3])
            values.extend(states[:, 4] - self.robot.omega_min)
            values.extend(self.robot.omega_max - states[:, 4])
            for obstacle in self.obstacles:
                radius = self.robot.radius + obstacle.radius + self.config.planning_margin
                squared_distance = np.sum((states[:, :2] - obstacle.center) ** 2, axis=1)
                values.extend(squared_distance - radius**2)
            return np.asarray(values, dtype=np.float64)

        result = minimize(
            objective,
            x0=guess.reshape(-1),
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints=[{"type": "ineq", "fun": constraints}],
            options={
                "ftol": self.config.solver_tolerance,
                "maxiter": self.config.max_iterations,
                "disp": False,
            },
        )
        controls = unpack(np.asarray(result.x, dtype=np.float64))
        prediction = self._rollout(state, controls)
        feasible = bool(np.min(constraints(result.x)) >= -2.0e-3)
        success = bool(result.success and feasible and np.all(np.isfinite(controls)))
        if not success:
            raise RuntimeError("{} (minimum constraint {:.3g})".format(result.message, np.min(constraints(result.x))))
        return (
            MPCResult(
                control=controls[0].copy(),
                predicted_states=prediction,
                objective=float(result.fun),
                success=True,
                backend="scipy-slsqp",
                solve_time=0.0,
                message=str(result.message),
            ),
            controls,
        )

    def _rollout(self, initial_state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        states = np.empty((len(controls) + 1, 5), dtype=np.float64)
        states[0] = initial_state
        for index, control in enumerate(controls):
            states[index + 1] = rk4_step(states[index], control, self.robot.dt, robot=None)
        return states

    def _objective(
        self, states: np.ndarray, controls: np.ndarray, subgoal: np.ndarray
    ) -> float:
        config = self.config
        total = 0.0
        previous = self.previous_applied_control
        for index, control in enumerate(controls):
            position_error = states[index, :2] - subgoal
            target_heading = np.arctan2(-position_error[1], -position_error[0])
            heading_error = float(wrap_angle(states[index, 2] - target_heading))
            distance = float(np.linalg.norm(position_error))
            desired_speed = min(self.robot.v_max, distance)
            total += config.position_weight * float(position_error @ position_error)
            total += config.heading_weight * heading_error**2
            total += config.speed_weight * (states[index, 3] - desired_speed) ** 2
            total += config.acceleration_weight * control[0] ** 2
            total += config.angular_acceleration_weight * control[1] ** 2
            delta = control - previous
            total += config.control_rate_weight * float(delta @ delta)
            previous = control

            for obstacle in self.obstacles:
                radius = self.robot.radius + obstacle.radius + config.planning_margin
                clearance_sq = float(np.sum((states[index + 1, :2] - obstacle.center) ** 2))
                violation = max(0.0, radius**2 - clearance_sq)
                total += config.obstacle_slack_weight * violation**2

        terminal_error = states[-1, :2] - subgoal
        total += config.terminal_weight * float(terminal_error @ terminal_error)
        return float(total)

    def _tracking_fallback(self, state: np.ndarray, subgoal: np.ndarray) -> np.ndarray:
        delta = subgoal - state[:2]
        distance = float(np.linalg.norm(delta))
        target_heading = np.arctan2(delta[1], delta[0]) if distance > 1.0e-8 else state[2]
        heading_error = float(wrap_angle(target_heading - state[2]))
        desired_speed = min(self.robot.v_max, 0.9 * distance) * max(0.0, np.cos(heading_error))
        acceleration = 2.0 * (desired_speed - state[3])
        desired_yaw_rate = np.clip(2.2 * heading_error, self.robot.omega_min, self.robot.omega_max)
        angular_acceleration = 3.0 * (desired_yaw_rate - state[4])
        return np.clip(
            [acceleration, angular_acceleration],
            [self.robot.acceleration_min, self.robot.angular_acceleration_min],
            [self.robot.acceleration_max, self.robot.angular_acceleration_max],
        ).astype(np.float64)


class _CasadiProblem:
    """Cached CasADi Opti graph. Imported lazily to keep SciPy a true fallback."""

    def __init__(
        self,
        robot: RobotConfig,
        config: MPCConfig,
        obstacles: Sequence[Obstacle],
    ) -> None:
        import casadi as ca

        self.ca = ca
        self.robot = robot
        self.config = config
        self.obstacles = list(obstacles)
        horizon = config.horizon
        count = len(obstacles)
        opti = ca.Opti()
        self.opti = opti
        self.states = opti.variable(5, horizon + 1)
        self.controls = opti.variable(2, horizon)
        self.slacks = opti.variable(count, horizon) if count else None
        self.initial_state = opti.parameter(5)
        self.subgoal = opti.parameter(2)
        self.previous_control = opti.parameter(2)

        opti.subject_to(self.states[:, 0] == self.initial_state)
        if self.slacks is not None:
            # CasADi interprets a rectangular matrix inequality as a
            # semidefinite constraint; vectorization requests element-wise
            # non-negativity.
            opti.subject_to(ca.vec(self.slacks) >= 0.0)

        objective = 0
        previous = self.previous_control
        for k in range(horizon):
            state_k = self.states[:, k]
            control_k = self.controls[:, k]
            next_state = self._rk4_symbolic(state_k, control_k)
            opti.subject_to(self.states[:, k + 1] == next_state)
            opti.subject_to(
                opti.bounded(robot.acceleration_min, control_k[0], robot.acceleration_max)
            )
            opti.subject_to(
                opti.bounded(
                    robot.angular_acceleration_min,
                    control_k[1],
                    robot.angular_acceleration_max,
                )
            )
            opti.subject_to(opti.bounded(robot.v_min, self.states[3, k + 1], robot.v_max))
            opti.subject_to(
                opti.bounded(robot.omega_min, self.states[4, k + 1], robot.omega_max)
            )

            delta = state_k[:2] - self.subgoal
            distance = ca.sqrt(ca.sumsqr(delta) + 1.0e-8)
            target_heading = ca.atan2(-delta[1], -delta[0])
            heading_error = ca.atan2(
                ca.sin(state_k[2] - target_heading),
                ca.cos(state_k[2] - target_heading),
            )
            desired_speed = ca.fmin(robot.v_max, distance)
            objective += config.position_weight * ca.sumsqr(delta)
            objective += config.heading_weight * heading_error**2
            objective += config.speed_weight * (state_k[3] - desired_speed) ** 2
            objective += config.acceleration_weight * control_k[0] ** 2
            objective += config.angular_acceleration_weight * control_k[1] ** 2
            objective += config.control_rate_weight * ca.sumsqr(control_k - previous)
            previous = control_k

            for obstacle_index, obstacle in enumerate(obstacles):
                radius = robot.radius + obstacle.radius + config.planning_margin
                obstacle_delta = self.states[:2, k + 1] - ca.DM(obstacle.center)
                opti.subject_to(
                    ca.sumsqr(obstacle_delta) + self.slacks[obstacle_index, k]
                    >= radius**2
                )
                objective += (
                    config.obstacle_slack_weight * self.slacks[obstacle_index, k] ** 2
                )

        objective += config.terminal_weight * ca.sumsqr(self.states[:2, -1] - self.subgoal)
        opti.minimize(objective)
        self.objective = objective
        opti.solver(
            "ipopt",
            {"expand": True, "print_time": False},
            {
                "print_level": 0,
                "sb": "yes",
                "max_iter": config.max_iterations,
                "tol": config.solver_tolerance,
                "acceptable_tol": 5.0 * config.solver_tolerance,
                "warm_start_init_point": "yes",
            },
        )
        self.last_controls = np.zeros((horizon, 2), dtype=np.float64)

    def _dynamics(self, state, control):
        ca = self.ca
        return ca.vertcat(
            state[3] * ca.cos(state[2]),
            state[3] * ca.sin(state[2]),
            state[4],
            control[0],
            control[1],
        )

    def _rk4_symbolic(self, state, control):
        dt = self.robot.dt
        k1 = self._dynamics(state, control)
        k2 = self._dynamics(state + 0.5 * dt * k1, control)
        k3 = self._dynamics(state + 0.5 * dt * k2, control)
        k4 = self._dynamics(state + dt * k3, control)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def solve(
        self,
        state: np.ndarray,
        subgoal: np.ndarray,
        control_guess: np.ndarray,
        previous_control: np.ndarray,
    ) -> MPCResult:
        opti = self.opti
        opti.set_value(self.initial_state, state)
        opti.set_value(self.subgoal, subgoal)
        opti.set_value(self.previous_control, previous_control)
        opti.set_initial(self.controls, control_guess.T)

        state_guess = np.empty((self.config.horizon + 1, 5), dtype=np.float64)
        state_guess[0] = state
        for k, control in enumerate(control_guess):
            state_guess[k + 1] = rk4_step(state_guess[k], control, self.robot.dt, None)
        opti.set_initial(self.states, state_guess.T)
        if self.slacks is not None:
            slack_guess = np.zeros((len(self.obstacles), self.config.horizon))
            for obstacle_index, obstacle in enumerate(self.obstacles):
                radius = self.robot.radius + obstacle.radius + self.config.planning_margin
                distances_sq = np.sum((state_guess[1:, :2] - obstacle.center) ** 2, axis=1)
                slack_guess[obstacle_index] = np.maximum(0.0, radius**2 - distances_sq) + 1.0e-5
            opti.set_initial(self.slacks, slack_guess)

        solution = opti.solve()
        controls = np.asarray(solution.value(self.controls), dtype=np.float64).T
        states = np.asarray(solution.value(self.states), dtype=np.float64).T
        self.last_controls = controls.copy()
        return MPCResult(
            control=controls[0].copy(),
            predicted_states=states,
            objective=float(solution.value(self.objective)),
            success=True,
            backend="casadi-ipopt",
            solve_time=0.0,
            message=str(opti.stats().get("return_status", "Solve_Succeeded")),
        )
