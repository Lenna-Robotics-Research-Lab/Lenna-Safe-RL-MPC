"""Non-negotiable RL subgoal -> NMPC -> CBF -> robot hierarchy."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .config import SystemConfig
from .controllers.cbf import CBFSafetyFilter
from .controllers.mpc import NonlinearMPC
from .dynamics import body_to_world
from .envs.navigation import DifferentialDriveEnv


class HierarchicalNavigationEnv:
    """High-level environment whose action is a 2-D subgoal displacement.

    One high-level transition holds the selected subgoal for several low-level
    control cycles. Every low-level command follows the required order:
    nonlinear MPC nominal action, CBF-QP projection, and RK4 plant step.
    """

    action_size = 2

    def __init__(self, config: SystemConfig) -> None:
        self.config = config
        self.plant = DifferentialDriveEnv(
            config.robot,
            config.environment,
            safety_margin=config.cbf.safety_margin,
            seed=config.seed,
        )
        self.mpc = NonlinearMPC(config.robot, config.mpc, self.plant.obstacles)
        self.safety_filter = CBFSafetyFilter(config.robot, config.cbf)
        self.subgoals: List[np.ndarray] = []
        self.nominal_controls: List[np.ndarray] = []
        self.filtered_controls: List[np.ndarray] = []
        self.cbf_min_values: List[float] = []
        self.cbf_min_residuals: List[float] = []
        self.mpc_solve_times: List[float] = []
        self.cbf_solve_times: List[float] = []
        self.cbf_interventions = 0
        self.cbf_failures = 0
        self.mpc_failures = 0

    @property
    def observation_size(self) -> int:
        return self.plant.observation_size

    @property
    def state(self) -> np.ndarray:
        return self.plant.state

    def reset(
        self, seed: Optional[int] = None, randomize: bool = False
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        observation, info = self.plant.reset(seed=seed, randomize=randomize)
        self.mpc.reset()
        self.subgoals = []
        self.nominal_controls = []
        self.filtered_controls = []
        self.cbf_min_values = []
        self.cbf_min_residuals = []
        self.mpc_solve_times = []
        self.cbf_solve_times = []
        self.cbf_interventions = 0
        self.cbf_failures = 0
        self.mpc_failures = 0
        return observation, info

    def action_to_subgoal(self, action: Iterable[float]) -> np.ndarray:
        displacement = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        norm = float(np.linalg.norm(displacement))
        if norm > 1.0:
            displacement /= norm
        displacement *= self.config.environment.max_subgoal_distance
        world_delta = body_to_world(displacement, self.state[2])
        subgoal = self.state[:2] + world_delta
        xmin, xmax, ymin, ymax = self.config.environment.world_bounds
        padding = self.config.robot.radius
        subgoal[0] = np.clip(subgoal[0], xmin + padding, xmax - padding)
        subgoal[1] = np.clip(subgoal[1], ymin + padding, ymax - padding)
        return subgoal

    def step(
        self,
        action: Iterable[float],
        render: bool = False,
        render_axis=None,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, float]]:
        subgoal = self.action_to_subgoal(action)
        self.subgoals.append(subgoal.copy())
        total_reward = 0.0
        terminated = False
        truncated = False
        last_info: Dict[str, float] = {}
        predicted = None

        for _ in range(self.config.environment.subgoal_hold_steps):
            mpc_result = self.mpc.solve(self.state, subgoal)
            predicted = mpc_result.predicted_states
            if not mpc_result.success:
                self.mpc_failures += 1
            filter_result = self.safety_filter.filter(
                self.state, mpc_result.control, self.plant.obstacles
            )
            if filter_result.intervened:
                self.cbf_interventions += 1
            if not filter_result.success:
                self.cbf_failures += 1

            self.nominal_controls.append(filter_result.nominal_control.copy())
            self.filtered_controls.append(filter_result.control.copy())
            self.cbf_min_values.append(
                float(np.min(filter_result.barrier_values))
                if len(filter_result.barrier_values)
                else float("inf")
            )
            self.cbf_min_residuals.append(
                float(np.min(filter_result.constraint_residuals))
                if len(filter_result.constraint_residuals)
                else float("inf")
            )
            self.mpc_solve_times.append(mpc_result.solve_time)
            self.cbf_solve_times.append(filter_result.solve_time)

            observation, reward, terminated, truncated, last_info = self.plant.step(
                filter_result.control
            )
            self.mpc.notify_applied_control(filter_result.control)
            if filter_result.intervened:
                reward -= self.config.environment.cbf_intervention_penalty
            total_reward += reward
            if render:
                self.plant.render(render_axis, subgoal, predicted, pause=0.001)
            if terminated or truncated:
                break

        last_info = dict(last_info)
        last_info.update(
            {
                "subgoal_x": float(subgoal[0]),
                "subgoal_y": float(subgoal[1]),
                "cbf_interventions": float(self.cbf_interventions),
                "cbf_failures": float(self.cbf_failures),
                "mpc_failures": float(self.mpc_failures),
                "mean_mpc_solve_time": float(np.mean(self.mpc_solve_times)),
                "mean_cbf_solve_time": float(np.mean(self.cbf_solve_times)),
            }
        )
        return observation, float(total_reward), terminated, truncated, last_info
