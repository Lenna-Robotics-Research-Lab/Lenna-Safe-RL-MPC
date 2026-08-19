"""RL subgoal -> NMPC-with-embedded-HOCBF -> dynamic robot environment.

Previously this module ran a two-stage safety pipeline: an NMPC produced a
nominal control, then a separate `CBFSafetyFilter` projected it onto the
safe set via its own QP. That's now redundant: `controllers.mpc_cbf.NonlinearMPC`
enforces a High-Order CBF constraint directly inside its own solve (see
`mpc_cbf.py`), so its output is already safety-filtered. This module now
calls only that single solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

from .config import SystemConfig
from .controllers.mpc_cbf import NonlinearMPC
from .dynamics import body_to_world
from .envs.dynamic_navigation import DynamicNavigationEnv, MotionObstacle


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


def _min_predicted_clearance(
    predicted_states: np.ndarray, obstacles: List[MotionObstacle], robot_radius: float, dt: float
) -> float:
    """Worst-case clearance (h(x) under the barrier's own definition, i.e.
    squared-distance-based) along the MPC's predicted horizon. Purely a
    diagnostic — the actual safety guarantee comes from the HOCBF
    constraint enforced inside `NonlinearMPC.solve`, not from this check.
    """
    worst = float("inf")
    for step_index in range(1, predicted_states.shape[0]):
        position = predicted_states[step_index, :2]
        for obstacle in obstacles:
            center = obstacle.predicted_position(step_index * dt)
            clearance = float(np.linalg.norm(position - center) - robot_radius - obstacle.radius)
            worst = min(worst, clearance)
    return worst


class HierarchicalNavigationEnv:
    action_size = 2

    def __init__(self, config: SystemConfig, mode: HierarchyMode) -> None:
        self.config = config
        self.mode = mode
        self.plant = DynamicNavigationEnv(
            config.robot,
            config.environment,
            config.dynamic_obstacles,
            config.cbf.safety_margin,
            seed=config.seed,
        )
        # HOCBF safety constraints live inside this solver now; no separate
        # filter object is constructed.
        self.mpc = NonlinearMPC(config.robot, config.mpc, self.plant.obstacle_count)
        self.subgoals: List[np.ndarray] = []
        self.applied_controls: List[np.ndarray] = []
        self.cbf_values: List[float] = []
        self.mpc_times: List[float] = []
        self.mpc_failures = 0

    @property
    def observation_size(self) -> int:
        return self.plant.observation_size

    @property
    def state(self):
        return self.plant.state

    def reset(self, seed: Optional[int] = None, randomize: bool = True):
        observation, info = self.plant.reset(seed, randomize)
        self.mpc.reset()
        self.subgoals, self.applied_controls = [], []
        self.cbf_values = []
        self.mpc_times = []
        self.mpc_failures = 0
        return observation, info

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
        for _ in range(self.config.environment.subgoal_hold_steps):
            perceived = self.plant.perceived_obstacles()
            mpc_result = self.mpc.solve(self.state, subgoal, perceived)
            predicted = mpc_result.predicted_states
            self.mpc_times.append(mpc_result.solve_time)
            if not mpc_result.success:
                self.mpc_failures += 1

            # The HOCBF constraint is enforced inside the solve itself, so
            # the MPC's control is already the safe control to apply.
            applied = mpc_result.control.copy()
            self.cbf_values.append(
                _min_predicted_clearance(
                    predicted, perceived, self.config.robot.radius, self.config.robot.dt
                )
            )

            self.applied_controls.append(applied.copy())
            observation, reward, terminated, truncated, info = self.plant.step(applied)
            self.mpc.notify_applied_control(applied)
            total_reward += reward
            if render:
                self.plant.render(render_axis, subgoal, predicted)
            if terminated or truncated:
                break
        info = dict(info)
        info.update(
            {
                "mode": self.mode.name,
                "mpc_failures": float(self.mpc_failures),
                "path_length": self.plant.path_length(),
                "mean_mpc_ms": 1000.0 * float(np.mean(self.mpc_times)),
                "min_predicted_clearance": float(self.cbf_values[-1]) if self.cbf_values else float("inf"),
            }
        )
        return observation, float(total_reward), terminated, truncated, info
