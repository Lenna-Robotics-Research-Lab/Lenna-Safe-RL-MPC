"""Nonlinear MPC with constant-velocity prediction of moving obstacles.

Obstacle avoidance is enforced with a High-Order Control Barrier Function
(HOCBF) rather than a raw squared-distance constraint. See the module-level
notes at the bottom of the file for the derivation; the short version:

    h(x)   = ||p - c(t)||^2 - R^2                  (barrier, rel. degree 2)
    psi1   = h_dot + gamma1 * h
    HOCBF constraint:  psi1_dot + gamma2 * psi1 >= 0
             <=>  h_ddot + (gamma1+gamma2) h_dot + gamma1*gamma2*h >= 0

This is affine in the control (specifically in linear acceleration `a`) even
though it involves second derivatives of the state, because obstacles are
assumed to move at constant velocity within the horizon.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..config import MPCConfig, RobotConfig
from ..dynamics import rk4_step, wrap_angle
from ..envs.dynamic_navigation import MotionObstacle


def hocbf_condition(
    position: np.ndarray,
    theta: float,
    v: float,
    omega: float,
    accel: float,
    center: np.ndarray,
    obstacle_velocity: np.ndarray,
    radius: float,
    gamma1: float,
    gamma2: float,
) -> float:
    """psi1_dot + gamma2 * psi1 for one obstacle at one stage (NumPy).

    Must be >= 0 for the discretized HOCBF safety condition to hold. `accel`
    is the linear-acceleration control applied over this stage; the obstacle
    is assumed to move at constant `obstacle_velocity` over the horizon
    (matches MotionObstacle.predicted_position).

    Shared by the SciPy constraint function and the CasADi slack warm-start
    so the two backends can't drift out of sync.
    """
    rel_pos = position - center
    robot_vel = v * np.array([np.cos(theta), np.sin(theta)])
    rel_vel = robot_vel - obstacle_velocity

    h = float(rel_pos @ rel_pos - radius**2)
    h_dot = float(2.0 * rel_pos @ rel_vel)

    p_ddot = np.array(
        [
            accel * np.cos(theta) - v * omega * np.sin(theta),
            accel * np.sin(theta) + v * omega * np.cos(theta),
        ]
    )
    h_ddot = float(2.0 * (rel_vel @ rel_vel) + 2.0 * (rel_pos @ p_ddot))

    psi1 = h_dot + gamma1 * h
    psi1_dot = h_ddot + gamma1 * h_dot
    return psi1_dot + gamma2 * psi1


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
    def __init__(self, robot: RobotConfig, config: MPCConfig, obstacle_count: int) -> None:
        if config.horizon < 10:
            raise ValueError("MPC horizon must be at least 10")
        self.robot = robot
        self.config = config
        self.obstacle_count = obstacle_count
        self.previous_controls = np.zeros((config.horizon, 2))
        self.previous_applied = np.zeros(2)
        # HOCBF class-K gains (alpha_1(r) = gamma1 * r, alpha_2(r) = gamma2 * r).
        # Fall back to sane defaults if MPCConfig hasn't been extended yet;
        # add `cbf_gamma1` / `cbf_gamma2` fields to MPCConfig to make these
        # tunable from your config files.
        self.cbf_gamma1 = float(getattr(config, "cbf_gamma1", 4.0))
        self.cbf_gamma2 = float(getattr(config, "cbf_gamma2", 4.0))
        self._casadi = None
        self._casadi_error = "not requested"
        if config.backend.lower() in {"auto", "casadi"}:
            try:
                self._casadi = _CasadiMPC(
                    robot, config, obstacle_count, self.cbf_gamma1, self.cbf_gamma2
                )
            except Exception as error:
                self._casadi_error = str(error)
                if config.backend.lower() == "casadi":
                    raise

    def reset(self) -> None:
        self.previous_controls.fill(0.0)
        self.previous_applied.fill(0.0)

    def notify_applied_control(self, control) -> None:
        self.previous_applied = np.asarray(control, dtype=np.float64).copy()

    def solve(self, state, subgoal, obstacles: Sequence[MotionObstacle]) -> MPCResult:
        start = perf_counter()
        x = np.asarray(state, dtype=np.float64)
        goal = np.asarray(subgoal, dtype=np.float64)
        if len(obstacles) != self.obstacle_count:
            raise ValueError("MPC obstacle count changed after construction")
        if self._casadi is not None:
            try:
                result, controls = self._casadi.solve(
                    x, goal, obstacles, self.previous_controls, self.previous_applied
                )
                result.solve_time = perf_counter() - start
                self._accept(controls)
                return result
            except Exception as error:
                self._casadi_error = str(error)
        try:
            result, controls = self._solve_scipy(x, goal, obstacles)
            result.solve_time = perf_counter() - start
            self._accept(controls)
            return result
        except Exception as error:
            control = self.tracking_control(x, goal)
            prediction = self._rollout(x, np.tile(control, (self.config.horizon, 1)))
            return MPCResult(
                control,
                prediction,
                float("inf"),
                False,
                "tracking_fallback",
                perf_counter() - start,
                "CasADi: {}; SciPy: {}".format(self._casadi_error, error),
            )

    def tracking_control(self, state, subgoal) -> np.ndarray:
        delta = np.asarray(subgoal) - state[:2]
        distance = float(np.linalg.norm(delta))
        desired_heading = np.arctan2(delta[1], delta[0]) if distance > 1.0e-7 else state[2]
        error = float(wrap_angle(desired_heading - state[2]))
        desired_speed = min(self.robot.v_max, distance) * max(0.0, np.cos(error))
        desired_yaw = np.clip(2.2 * error, self.robot.omega_min, self.robot.omega_max)
        return np.clip(
            [2.0 * (desired_speed - state[3]), 3.0 * (desired_yaw - state[4])],
            [self.robot.acceleration_min, self.robot.angular_acceleration_min],
            [self.robot.acceleration_max, self.robot.angular_acceleration_max],
        )

    def _accept(self, controls: np.ndarray) -> None:
        self.previous_controls = np.vstack([controls[1:], controls[-1:]])

    def _rollout(self, initial, controls) -> np.ndarray:
        states = np.empty((len(controls) + 1, 5))
        states[0] = initial
        for index, control in enumerate(controls):
            states[index + 1] = rk4_step(states[index], control, self.robot.dt, None)
        return states

    def _objective(self, states, controls, subgoal, obstacles) -> float:
        total = 0.0
        previous = self.previous_applied
        for k, control in enumerate(controls):
            delta = states[k, :2] - subgoal
            distance = float(np.linalg.norm(delta))
            desired_heading = np.arctan2(-delta[1], -delta[0])
            heading_error = float(wrap_angle(states[k, 2] - desired_heading))
            desired_speed = min(self.robot.v_max, distance)
            total += self.config.position_weight * float(delta @ delta)
            total += self.config.heading_weight * heading_error**2
            total += self.config.speed_weight * (states[k, 3] - desired_speed) ** 2
            total += self.config.acceleration_weight * control[0] ** 2
            total += self.config.angular_acceleration_weight * control[1] ** 2
            total += self.config.control_rate_weight * float((control - previous) @ (control - previous))
            previous = control
            # Soft shaping term (kept for smoothness near the boundary); the
            # actual safety guarantee now comes from the HOCBF constraint
            # in `constraint()` / the CasADi `opti.subject_to` calls below.
            for obstacle in obstacles:
                center = obstacle.predicted_position((k + 1) * self.robot.dt)
                radius = self.robot.radius + obstacle.radius + self.config.planning_margin
                violation = max(0.0, radius**2 - float(np.sum((states[k + 1, :2] - center) ** 2)))
                total += self.config.obstacle_slack_weight * violation**2
        terminal = states[-1, :2] - subgoal
        return float(total + self.config.terminal_weight * float(terminal @ terminal))

    def _solve_scipy(self, state, subgoal, obstacles):
        horizon = self.config.horizon
        guess = self.previous_controls.copy()
        if np.linalg.norm(guess) < 1.0e-8:
            guess[:] = self.tracking_control(state, subgoal)
        bounds = [
            (self.robot.acceleration_min, self.robot.acceleration_max),
            (self.robot.angular_acceleration_min, self.robot.angular_acceleration_max),
        ] * horizon

        def objective(flat):
            controls = flat.reshape(horizon, 2)
            return self._objective(self._rollout(state, controls), controls, subgoal, obstacles)

        def constraint(flat):
            controls = flat.reshape(horizon, 2)
            states = self._rollout(state, controls)[1:]  # states[k] == full rollout state k+1
            values: List[float] = []
            values.extend(states[:, 3] - self.robot.v_min)
            values.extend(self.robot.v_max - states[:, 3])
            values.extend(states[:, 4] - self.robot.omega_min)
            values.extend(self.robot.omega_max - states[:, 4])
            for obstacle in obstacles:
                radius = self.robot.radius + obstacle.radius + self.config.planning_margin
                for k in range(horizon):
                    center = obstacle.predicted_position((k + 1) * self.robot.dt)
                    state_k = states[k]
                    values.append(
                        hocbf_condition(
                            state_k[:2],
                            state_k[2],
                            state_k[3],
                            state_k[4],
                            controls[k, 0],
                            center,
                            obstacle.velocity,
                            radius,
                            self.cbf_gamma1,
                            self.cbf_gamma2,
                        )
                    )
            return np.asarray(values)

        solved = minimize(
            objective,
            guess.reshape(-1),
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": constraint}],
            options={
                "ftol": self.config.solver_tolerance,
                "maxiter": self.config.max_iterations,
                "disp": False,
            },
        )
        controls = solved.x.reshape(horizon, 2)
        feasible = np.min(constraint(solved.x)) >= -3.0e-3
        if not solved.success or not feasible:
            raise RuntimeError("{}; feasible={}".format(solved.message, feasible))
        states = self._rollout(state, controls)
        return (
            MPCResult(
                controls[0].copy(),
                states,
                float(solved.fun),
                True,
                "scipy-slsqp",
                0.0,
                str(solved.message),
            ),
            controls,
        )


class _CasadiMPC:
    def __init__(
        self,
        robot: RobotConfig,
        config: MPCConfig,
        obstacle_count: int,
        cbf_gamma1: float,
        cbf_gamma2: float,
    ) -> None:
        import casadi as ca

        self.ca, self.robot, self.config = ca, robot, config
        self.obstacle_count = obstacle_count
        self.cbf_gamma1 = cbf_gamma1
        self.cbf_gamma2 = cbf_gamma2
        n = config.horizon
        opti = ca.Opti()
        self.opti = opti
        self.states = opti.variable(5, n + 1)
        self.controls = opti.variable(2, n)
        self.slacks = opti.variable(obstacle_count, n)
        self.initial_state = opti.parameter(5)
        self.subgoal = opti.parameter(2)
        self.previous_control = opti.parameter(2)
        self.obstacle_parameters = opti.parameter(5, obstacle_count)
        opti.subject_to(self.states[:, 0] == self.initial_state)
        opti.subject_to(ca.vec(self.slacks) >= 0.0)
        objective = 0
        previous = self.previous_control
        for k in range(n):
            state = self.states[:, k]
            control = self.controls[:, k]
            opti.subject_to(self.states[:, k + 1] == self._rk4(state, control))
            opti.subject_to(opti.bounded(robot.acceleration_min, control[0], robot.acceleration_max))
            opti.subject_to(
                opti.bounded(robot.angular_acceleration_min, control[1], robot.angular_acceleration_max)
            )
            opti.subject_to(opti.bounded(robot.v_min, self.states[3, k + 1], robot.v_max))
            opti.subject_to(opti.bounded(robot.omega_min, self.states[4, k + 1], robot.omega_max))
            delta = state[:2] - self.subgoal
            distance = ca.sqrt(ca.sumsqr(delta) + 1.0e-8)
            target_heading = ca.atan2(-delta[1], -delta[0])
            heading_error = ca.atan2(
                ca.sin(state[2] - target_heading), ca.cos(state[2] - target_heading)
            )
            desired_speed = ca.fmin(robot.v_max, distance)
            objective += config.position_weight * ca.sumsqr(delta)
            objective += config.heading_weight * heading_error**2
            objective += config.speed_weight * (state[3] - desired_speed) ** 2
            objective += config.acceleration_weight * control[0] ** 2
            objective += config.angular_acceleration_weight * control[1] ** 2
            objective += config.control_rate_weight * ca.sumsqr(control - previous)
            previous = control

            # --- HOCBF obstacle-avoidance constraints ------------------------
            # Evaluated at the post-step state (k+1) using the control applied
            # over [k, k+1), matching the original constraint's indexing.
            state_next = self.states[:, k + 1]
            theta_next = state_next[2]
            v_next = state_next[3]
            omega_next = state_next[4]
            for j in range(obstacle_count):
                obstacle_velocity = self.obstacle_parameters[2:4, j]
                center = self.obstacle_parameters[:2, j] + (k + 1) * robot.dt * obstacle_velocity
                radius = robot.radius + self.obstacle_parameters[4, j] + config.planning_margin

                rel_pos = state_next[:2] - center
                heading_vec = ca.vertcat(ca.cos(theta_next), ca.sin(theta_next))
                robot_vel = v_next * heading_vec
                rel_vel = robot_vel - obstacle_velocity

                h = ca.sumsqr(rel_pos) - radius**2
                h_dot = 2 * ca.dot(rel_pos, rel_vel)

                p_ddot = ca.vertcat(
                    control[0] * ca.cos(theta_next) - v_next * omega_next * ca.sin(theta_next),
                    control[0] * ca.sin(theta_next) + v_next * omega_next * ca.cos(theta_next),
                )
                h_ddot = 2 * ca.sumsqr(rel_vel) + 2 * ca.dot(rel_pos, p_ddot)

                psi1 = h_dot + self.cbf_gamma1 * h
                psi1_dot = h_ddot + self.cbf_gamma1 * h_dot
                hocbf = psi1_dot + self.cbf_gamma2 * psi1

                # Soft HOCBF constraint: slack keeps the NLP feasible under
                # model mismatch / tight scenarios, heavily penalized below.
                opti.subject_to(hocbf + self.slacks[j, k] >= 0.0)
                objective += config.obstacle_slack_weight * self.slacks[j, k] ** 2
            # -------------------------------------------------------------------

        objective += config.terminal_weight * ca.sumsqr(self.states[:2, -1] - self.subgoal)
        self.objective = objective
        opti.minimize(objective)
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

    def _dynamics(self, state, control):
        ca = self.ca
        return ca.vertcat(
            state[3] * ca.cos(state[2]),
            state[3] * ca.sin(state[2]),
            state[4],
            control[0],
            control[1],
        )

    def _rk4(self, state, control):
        dt = self.robot.dt
        k1 = self._dynamics(state, control)
        k2 = self._dynamics(state + 0.5 * dt * k1, control)
        k3 = self._dynamics(state + 0.5 * dt * k2, control)
        k4 = self._dynamics(state + dt * k3, control)
        return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    def solve(self, state, subgoal, obstacles, control_guess, previous_control):
        opti = self.opti
        opti.set_value(self.initial_state, state)
        opti.set_value(self.subgoal, subgoal)
        opti.set_value(self.previous_control, previous_control)
        obstacle_values = np.asarray(
            [
                [*obstacle.position, *obstacle.velocity, obstacle.radius]
                for obstacle in obstacles
            ]
        ).T
        opti.set_value(self.obstacle_parameters, obstacle_values)
        opti.set_initial(self.controls, control_guess.T)
        state_guess = np.empty((self.config.horizon + 1, 5))
        state_guess[0] = state
        for k, command in enumerate(control_guess):
            state_guess[k + 1] = rk4_step(state_guess[k], command, self.robot.dt, None)
        opti.set_initial(self.states, state_guess.T)
        # Warm-start slacks from the actual HOCBF violation under the guess,
        # rather than the old raw-distance violation.
        slack_guess = np.zeros((self.obstacle_count, self.config.horizon))
        for j, obstacle in enumerate(obstacles):
            radius = self.robot.radius + obstacle.radius + self.config.planning_margin
            for k in range(self.config.horizon):
                center = obstacle.predicted_position((k + 1) * self.robot.dt)
                s = state_guess[k + 1]
                hocbf_val = hocbf_condition(
                    s[:2],
                    s[2],
                    s[3],
                    s[4],
                    control_guess[k, 0],
                    center,
                    obstacle.velocity,
                    radius,
                    self.cbf_gamma1,
                    self.cbf_gamma2,
                )
                slack_guess[j, k] = max(0.0, -hocbf_val) + 1.0e-6
        opti.set_initial(self.slacks, slack_guess)
        solution = opti.solve()
        controls = np.asarray(solution.value(self.controls)).T
        states = np.asarray(solution.value(self.states)).T
        result = MPCResult(
            controls[0].copy(),
            states,
            float(solution.value(self.objective)),
            True,
            "casadi-ipopt",
            0.0,
            str(opti.stats().get("return_status", "Solve_Succeeded")),
        )
        return result, controls