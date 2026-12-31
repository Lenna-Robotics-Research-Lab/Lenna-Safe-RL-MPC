"""RL subgoal -> one unified MPC/HOCBF QP -> dynamic robot environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

from .config import SystemConfig
from .controllers.unified_qp import UnifiedMPCQP
from .dynamics import body_to_world
from .envs.dynamic_navigation import DynamicNavigationEnv


@dataclass(frozen=True)
class HierarchyMode:
    name: str
    use_rl: bool
    use_cbf: bool


ABLATION_MODES = {
    "A": HierarchyMode("A_RL_MPC_CBF", True, True),
    "B": HierarchyMode("B_RL_MPC", True, False),
    "C": HierarchyMode("C_MPC_CBF", False, True),
    "D": HierarchyMode("D_MPC", False, False),
    "E": HierarchyMode("E_RL_MPC_CBF_filter_trained", True, True),
}


class HierarchicalNavigationEnv:
    action_size = 2

    def __init__(self, config: SystemConfig, mode: HierarchyMode) -> None:
        for name in ("qp_failure_penalty", "emergency_stop_penalty"):
            value = getattr(config.environment, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        self.config = config
        self.mode = mode
        self.optimization_status = -1.0
        self.action_outcome_history = np.zeros((5, 5), dtype=np.float32)
        self.plant = DynamicNavigationEnv(
            config.robot,
            config.environment,
            config.dynamic_obstacles,
            config.cbf.safety_margin,
            seed=config.seed,
        )
        self.mpc = UnifiedMPCQP(
            config.robot,
            config.mpc,
            config.cbf,
            self.plant.obstacle_count,
            use_hocbf=mode.use_cbf,
        )
        if config.mpc.controller_variant == "predictive":
            from .controllers.predictive_barrier import PredictiveBarrierMPC
            self.mpc = PredictiveBarrierMPC(
                config.robot, config.mpc, config.cbf,
                self.plant.obstacle_count, use_hocbf=mode.use_cbf,
            )
            self.mpc.configure(config.robot.dt)
            self.mpc.set_workspace_bounds(config.environment.world_bounds)
            self.mpc.refinement_iterations = 3
            self.mpc.hocbf_obstacle_limit = None
        elif config.mpc.controller_variant != "legacy":
            raise ValueError("Unknown controller_variant: " + config.mpc.controller_variant)
        self.subgoals: List[np.ndarray] = []
        self.nominal_controls: List[np.ndarray] = []
        self.applied_controls: List[np.ndarray] = []
        self.cbf_values: List[float] = []
        self.cbf_residuals: List[float] = []
        self.mpc_times: List[float] = []
        self.cbf_times: List[float] = []
        self.hocbf_slacks: List[float] = []
        self.predicted_hocbf_residuals: List[float] = []
        self.control_diagnostics = []       
        self.interventions = 0
        self.cbf_failures = 0
        self.mpc_failures = 0
        self.mpc_total_fails = 0
        

    # @property
    # def observation_size(self) -> int:
    #     return (
    #         self.plant.observation_size
    #         + 26 * int(self.config.environment.optimization_feedback)
    #     )

    @property
    def observation_size(self) -> int:
        return (
            self.plant.policy_observation_size
            + 26 * int(self.config.environment.optimization_feedback)
        )
        
    @property
    def state(self):
        return self.plant.state

    def _policy_observation(self, observation: np.ndarray) -> np.ndarray:
        observation = np.asarray(observation, dtype=np.float32)

        if not self.config.environment.optimization_feedback:
            return observation.copy()

        return np.concatenate(
            [
                observation,
                np.asarray([self.optimization_status], dtype=np.float32),
                self.action_outcome_history.reshape(-1).copy(),
            ]
        )

    def reset(self, seed: Optional[int] = None, randomize: bool = True):
        observation, info = self.plant.reset(seed, randomize)
        self.mpc.reset()
        self.subgoals, self.nominal_controls, self.applied_controls = [], [], []
        self.cbf_values, self.cbf_residuals = [], []
        self.mpc_times, self.cbf_times, self.hocbf_slacks = [], [], []
        self.predicted_hocbf_residuals = []
        self.control_diagnostics = []        
        self.interventions = self.cbf_failures = self.mpc_failures = 0
        self.optimization_status = -1.0
        self.action_outcome_history = np.zeros((5, 5), dtype=np.float32)
        return self._policy_observation(observation), info
    
    def action_to_subgoal(self, action: Iterable[float]) -> np.ndarray:
        if not self.mode.use_rl:
            return self.plant.goal.copy()

        cfg = self.config.environment
        position = self.state[:2].copy()
        goal = self.plant.goal.copy()

        # Preserve the original action mapping.
        displacement = np.clip(
            np.asarray(action, dtype=np.float64), -1.0, 1.0
        )
        norm = float(np.linalg.norm(displacement))
        if norm > 1.0:
            displacement /= norm

        displacement *= cfg.max_subgoal_distance
        requested = position + body_to_world(
            displacement, self.state[2]
        )

        xmin, xmax, ymin, ymax = cfg.world_bounds
        robot_radius = self.config.robot.radius
        lower = np.array([xmin, ymin]) + robot_radius
        upper = np.array([xmax, ymax]) - robot_radius
        requested = np.clip(requested, lower, upper)

        if (
            cfg.goal_capture_radius <= 0.0
            and not cfg.repair_static_subgoals
        ):
            return requested

        # This first diagnostic uses the known static map.
        obstacles = self.plant.static_obstacles
        centers = np.asarray(
            [obstacle.position for obstacle in obstacles],
            dtype=np.float64,
        ).reshape(-1, 2)
        radii = np.asarray(
            [obstacle.radius for obstacle in obstacles],
            dtype=np.float64,
        )
        radii += robot_radius + self.config.cbf.safety_margin + 0.01

        def endpoint_clear(point):
            if np.any(point < lower) or np.any(point > upper):
                return False
            distances = np.linalg.norm(centers - point, axis=1)
            return bool(np.all(distances >= radii))

        def segment_clear(start, end):
            direction = end - start
            length_squared = float(direction @ direction)
            if length_squared < 1.0e-12:
                return endpoint_clear(end)

            fractions = np.clip(
                ((centers - start) @ direction) / length_squared,
                0.0,
                1.0,
            )
            closest = start + fractions[:, None] * direction
            distances = np.linalg.norm(centers - closest, axis=1)
            return bool(np.all(distances >= radii))

        # Near a directly accessible goal, stop asking RL for new
        # waypoints and give MPC the actual destination.
        if (
            cfg.goal_capture_radius > 0.0
            and np.linalg.norm(goal - position)
            <= cfg.goal_capture_radius
            and endpoint_clear(goal)
            and segment_clear(position, goal)
        ):
            return goal

        if not cfg.repair_static_subgoals or endpoint_clear(requested):
            return requested

        # Search a small deterministic set of alternative endpoints.
        # This is geometric screening, not additional MPC solves.
        angles = np.linspace(-np.pi, np.pi, 72, endpoint=False)
        directions = np.column_stack(
            [np.cos(angles), np.sin(angles)]
        )
        distances = (
            cfg.max_subgoal_distance
            * np.array([0.25, 0.50, 0.75, 1.0])
        )

        candidates = (
            position[None, None, :]
            + distances[:, None, None] * directions[None, :, :]
        ).reshape(-1, 2)

        valid = np.asarray(
            [point for point in candidates if endpoint_clear(point)]
        )

        if valid.size == 0:
            # A stationary target is a fallback request, not a
            # guarantee that the moving robot can stop safely.
            return position

        # Change the actor's request as little as possible.
        best = np.argmin(
            np.sum((valid - requested) ** 2, axis=1)
        )
        return valid[best].copy()
    
    # def action_to_subgoal(self, action: Iterable[float]) -> np.ndarray:
    #     if not self.mode.use_rl:
    #         return self.plant.goal.copy()
    #     displacement = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    #     norm = float(np.linalg.norm(displacement))
    #     if norm > 1.0:
    #         displacement /= norm
    #     displacement *= self.config.environment.max_subgoal_distance
    #     subgoal = self.state[:2] + body_to_world(displacement, self.state[2])
    #     xmin, xmax, ymin, ymax = self.config.environment.world_bounds
    #     padding = self.config.robot.radius
    #     subgoal[0] = np.clip(subgoal[0], xmin + padding, xmax - padding)
    #     subgoal[1] = np.clip(subgoal[1], ymin + padding, ymax - padding)
    #     return subgoal

    def step(self, action=None, render: bool = False, render_axis=None):
        if self.mode.use_rl and action is None:
            raise ValueError("RL modes require a 2-D subgoal action")
        previous_goal_distance = self.plant.distance_to_goal()
        requested_action = np.clip(np.asarray([0., 0.] if action is None else action, dtype=np.float32), -1., 1.).copy()
        subgoal = self.action_to_subgoal([0.0, 0.0] if action is None else action)
        self.subgoals.append(subgoal.copy())
        total_reward = 0.0
        terminated = truncated = False
        info: Dict[str, float] = {}
        predicted = None
        interval_qp_failures = 0
        interval_qp_solves = 0
        interval_emergency_stops = 0
        for _ in range(self.config.environment.subgoal_hold_steps):
            # perceived = self.plant.perceived_obstacles()
            # mpc_result = self.mpc.solve(self.state, subgoal, perceived)
            perceived = self.plant.perceived_obstacles()
            state_before = self.state.copy()
            time_before = float(self.plant.simulation_time)

            mpc_result = self.mpc.solve(self.state, subgoal, perceived)

            diagnostic = {
                "control_step": len(self.applied_controls),
                "time_s": time_before,
                "subgoal_index": len(self.subgoals) - 1,
                "state_before": state_before.tolist(),
                "subgoal": np.asarray(subgoal).tolist(),
                "solver_success": bool(mpc_result.success),
                "backend": str(mpc_result.backend),
                "recovery_active": mpc_result.backend.startswith("mpc_recovery_"),
                "message": str(mpc_result.message),
                "fallback_active": (
                    mpc_result.backend == "emergency_stop"
                ),
                "safety_feasible": bool(mpc_result.safety_feasible),
                "solve_time_s": float(mpc_result.solve_time),
                "distance_to_goal_before": float(
                    np.linalg.norm(
                        self.plant.goal - state_before[:2]
                    )
                ),
                # Reuse exactly the measurements supplied to MPC.
                # Do not call perceived_obstacles() again here.
                "perceived_obstacles": [
                    {
                        "position": obstacle.position.tolist(),
                        "velocity": obstacle.velocity.tolist(),
                        "radius": float(obstacle.radius),
                        "dynamic": bool(obstacle.dynamic),
                    }
                    for obstacle in perceived
                ],
            }
            interval_emergency_stops += int(mpc_result.backend == "emergency_stop")
            interval_qp_solves += 1
            interval_qp_failures += int(not mpc_result.success)
            predicted = mpc_result.predicted_states
            self.mpc_times.append(mpc_result.solve_time)
            if not mpc_result.success:
                self.mpc_failures += 1
                self.mpc_total_fails += 1
                # print(f"MPC failure: {self.mpc_total_fails}", flush=True)

            # There is no downstream projection. The first input from the
            # horizon-wide QP is the input applied to the robot.
            nominal = mpc_result.control.copy()
            applied = nominal
            self.cbf_values.append(float(mpc_result.min_hocbf_residual))
            self.cbf_residuals.append(float(mpc_result.min_hocbf_residual))
            self.hocbf_slacks.append(float(mpc_result.max_hocbf_slack))
            self.predicted_hocbf_residuals.append(
                float(mpc_result.min_predicted_hocbf_residual)
            )
            if self.mode.use_cbf and not mpc_result.safety_feasible:
                self.cbf_failures += 1

            self.nominal_controls.append(nominal)
            self.applied_controls.append(np.asarray(applied).copy())
            observation, reward, terminated, truncated, info = self.plant.step(applied)
            diagnostic.update(
                {
                    "applied_control": np.asarray(applied).tolist(),
                    "state_after": self.state.copy().tolist(),
                    "distance_to_goal_after": float(
                        np.linalg.norm(
                            self.plant.goal - self.state[:2]
                        )
                    ),
                    "collision": bool(info.get("collision", False)),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
            self.control_diagnostics.append(diagnostic)
            self.mpc.notify_applied_control(applied)
            total_reward += reward
            if render:
                self.plant.render(render_axis, subgoal, predicted)
            if terminated or truncated:
                break
        if interval_qp_solves == 0:
            self.optimization_status = -1.0
        else:
            self.optimization_status = float(interval_qp_failures == 0)
        self.action_outcome_history[:-1] = self.action_outcome_history[1:].copy()
        progress = (previous_goal_distance - self.plant.distance_to_goal()) / max(self.config.environment.max_subgoal_distance, 1e-6)
        self.action_outcome_history[-1] = [requested_action[0], requested_action[1],
            interval_qp_failures / max(interval_qp_solves, 1), np.clip(progress, -1., 1.), 1.]
        navigation_reward = float(total_reward)
        denominator = max(interval_qp_solves, 1)
        qp_penalty = self.config.environment.qp_failure_penalty * interval_qp_failures / denominator
        stop_penalty = self.config.environment.emergency_stop_penalty * interval_emergency_stops / denominator
        total_reward -= qp_penalty + stop_penalty
        info = dict(info)
        info.update(
            {
                "mode": self.mode.name,
                "interventions": float(self.interventions),
                "cbf_failures": float(self.cbf_failures),
                "mpc_failures": float(self.mpc_failures),
                "path_length": self.plant.path_length(),
                "mean_mpc_ms": 1000.0 * float(np.mean(self.mpc_times)),
                "mean_cbf_ms": 1000.0 * float(np.mean(self.cbf_times))
                if self.cbf_times
                else 0.0,
                "max_hocbf_slack": float(np.max(self.hocbf_slacks))
                if self.hocbf_slacks
                else 0.0,
                "navigation_reward": navigation_reward,
                "qp_failure_penalty": float(qp_penalty),
                "emergency_stop_penalty": float(stop_penalty),
                "optimization_penalty": float(qp_penalty + stop_penalty),
                "interval_emergency_stops": float(interval_emergency_stops),
                "interval_emergency_stop_fraction": interval_emergency_stops / denominator,
                "optimization_status": self.optimization_status,
                "interval_qp_failures": float(interval_qp_failures),
                "interval_qp_solves": float(interval_qp_solves),
                "interval_qp_failure_fraction": (
                    interval_qp_failures / interval_qp_solves
                    if interval_qp_solves
                    else 0.0
                ),
            }
        )
        return (
            self._policy_observation(observation),
            float(total_reward),
            terminated,
            truncated,
            info,
        )
