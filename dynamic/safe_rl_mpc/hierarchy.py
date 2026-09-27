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
        self.config = config
        self.mode = mode
        self.optimization_status = -1.0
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
        self.subgoals: List[np.ndarray] = []
        self.nominal_controls: List[np.ndarray] = []
        self.applied_controls: List[np.ndarray] = []
        self.cbf_values: List[float] = []
        self.cbf_residuals: List[float] = []
        self.mpc_times: List[float] = []
        self.cbf_times: List[float] = []
        self.hocbf_slacks: List[float] = []
        self.predicted_hocbf_residuals: List[float] = []
        self.interventions = 0
        self.cbf_failures = 0
        self.mpc_failures = 0
        self.mpc_total_fails = 0
        

    # @property
    # def observation_size(self) -> int:
    #     return (
    #         self.plant.observation_size
    #         + int(self.config.environment.optimization_feedback)
    #     )

    @property
    def observation_size(self) -> int:
        return (
            self.plant.policy_observation_size
            + int(self.config.environment.optimization_feedback)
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
            ]
        )

    def reset(self, seed: Optional[int] = None, randomize: bool = True):
        observation, info = self.plant.reset(seed, randomize)
        self.mpc.reset()
        self.subgoals, self.nominal_controls, self.applied_controls = [], [], []
        self.cbf_values, self.cbf_residuals = [], []
        self.mpc_times, self.cbf_times, self.hocbf_slacks = [], [], []
        self.predicted_hocbf_residuals = []
        self.interventions = self.cbf_failures = self.mpc_failures = 0
        self.optimization_status = -1.0
        return self._policy_observation(observation), info
    

    def action_to_subgoal(self, action: Iterable[float]) -> np.ndarray:
        if not self.mode.use_rl:
            return self.plant.goal.copy()
        displacement = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        norm = float(np.linalg.norm(displacement))
        if norm > 1.0:
            displacement /= norm
        displacement *= self.config.environment.max_subgoal_distance
        subgoal = self.state[:2] + body_to_world(displacement, self.state[2])
        xmin, xmax, ymin, ymax = self.config.environment.world_bounds
        padding = self.config.robot.radius
        subgoal[0] = np.clip(subgoal[0], xmin + padding, xmax - padding)
        subgoal[1] = np.clip(subgoal[1], ymin + padding, ymax - padding)
        return subgoal

    def step(self, action=None, render: bool = False, render_axis=None):
        if self.mode.use_rl and action is None:
            raise ValueError("RL modes require a 2-D subgoal action")
        subgoal = self.action_to_subgoal([0.0, 0.0] if action is None else action)
        self.subgoals.append(subgoal.copy())
        total_reward = 0.0
        terminated = truncated = False
        info: Dict[str, float] = {}
        predicted = None
        interval_qp_failures = 0
        interval_qp_solves = 0
        for _ in range(self.config.environment.subgoal_hold_steps):
            perceived = self.plant.perceived_obstacles()
            mpc_result = self.mpc.solve(self.state, subgoal, perceived)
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
