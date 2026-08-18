"""Deterministic differential-drive navigation simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..config import EnvironmentConfig, RobotConfig
from ..dynamics import clip_control, rk4_step, world_to_body


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)


class DifferentialDriveEnv:
    """A small dependency-free environment with a Gymnasium-compatible API.

    ``step(control)`` returns ``(observation, reward, terminated, truncated,
    info)``.  The action is the acceleration vector ``[a, angular_accel]``.
    """

    def __init__(
        self,
        robot: RobotConfig,
        config: EnvironmentConfig,
        safety_margin: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.robot = robot
        self.config = config
        self.safety_margin = float(safety_margin)
        self.obstacles = [Obstacle(*values) for values in config.obstacles]
        self.goal = np.asarray(config.goal, dtype=np.float64)
        self._rng = np.random.default_rng(seed)
        self.state = np.asarray(config.start, dtype=np.float64)
        self.control_steps = 0
        self.collision_count = 0
        self.trajectory: List[np.ndarray] = []
        self.controls: List[np.ndarray] = []
        self.safety_margins: List[float] = []

    @property
    def observation_size(self) -> int:
        return 4 + 3 * len(self.obstacles)

    def reset(
        self,
        seed: Optional[int] = None,
        randomize: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.state = np.asarray(self.config.start, dtype=np.float64).copy()
        if randomize:
            self.state[1] += self._rng.uniform(-0.12, 0.12)
            self.state[2] += self._rng.uniform(-0.08, 0.08)
        self.control_steps = 0
        self.collision_count = 0
        self.trajectory = [self.state.copy()]
        self.controls = []
        self.safety_margins = [self.minimum_safety_margin()]
        info = self._info(collision=False)
        return self.observation(), info

    def observation(self) -> np.ndarray:
        """Return a normalized body-frame observation for subgoal learning."""

        heading = self.state[2]
        scale = max(self.config.sensor_range, 1.0e-6)
        goal_body = world_to_body(self.goal - self.state[:2], heading) / scale
        motion = np.array(
            [
                self.state[3] / max(self.robot.v_max, 1.0e-6),
                self.state[4] / max(abs(self.robot.omega_max), 1.0e-6),
            ]
        )
        obstacle_rows = []
        ordered = sorted(
            self.obstacles,
            key=lambda obstacle: np.linalg.norm(self.state[:2] - obstacle.center),
        )
        for obstacle in ordered:
            delta = obstacle.center - self.state[:2]
            relative = world_to_body(delta, heading) / scale
            clearance = (
                np.linalg.norm(delta) - obstacle.radius - self.robot.radius
            ) / scale
            obstacle_rows.extend([relative[0], relative[1], clearance])
        obs = np.concatenate([goal_body, motion, np.asarray(obstacle_rows)])
        return np.clip(obs, -2.0, 2.0).astype(np.float32)

    def step(
        self, control: Iterable[float]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, float]]:
        u = clip_control(control, self.robot)
        previous_distance = self.distance_to_goal()
        self.state = rk4_step(self.state, u, self.robot.dt, self.robot)
        self.control_steps += 1

        collision = self.in_collision()
        if collision:
            self.collision_count += 1
        success = self.distance_to_goal() <= self.config.goal_tolerance
        out_of_bounds = not self._inside_bounds()
        terminated = bool(collision or success or out_of_bounds)
        truncated = self.control_steps >= self.config.max_control_steps and not terminated

        progress = previous_distance - self.distance_to_goal()
        reward = self.config.progress_reward * progress - self.config.step_penalty
        reward -= self.config.control_penalty * float(np.dot(u, u))
        if success:
            reward += self.config.success_reward
        if collision or out_of_bounds:
            reward -= self.config.collision_penalty

        self.trajectory.append(self.state.copy())
        self.controls.append(u.copy())
        self.safety_margins.append(self.minimum_safety_margin())
        return self.observation(), float(reward), terminated, truncated, self._info(collision)

    def distance_to_goal(self) -> float:
        return float(np.linalg.norm(self.state[:2] - self.goal))

    def clearances(self, include_safety_margin: bool = False) -> np.ndarray:
        extra = self.safety_margin if include_safety_margin else 0.0
        return np.asarray(
            [
                np.linalg.norm(self.state[:2] - obstacle.center)
                - self.robot.radius
                - obstacle.radius
                - extra
                for obstacle in self.obstacles
            ],
            dtype=np.float64,
        )

    def minimum_safety_margin(self) -> float:
        return float(np.min(self.clearances(include_safety_margin=True)))

    def in_collision(self) -> bool:
        return bool(np.any(self.clearances(include_safety_margin=False) <= 0.0))

    def _inside_bounds(self) -> bool:
        xmin, xmax, ymin, ymax = self.config.world_bounds
        x, y = self.state[:2]
        return bool(xmin <= x <= xmax and ymin <= y <= ymax)

    def _info(self, collision: bool) -> Dict[str, float]:
        return {
            "distance_to_goal": self.distance_to_goal(),
            "minimum_clearance": float(np.min(self.clearances(False))),
            "minimum_safety_margin": self.minimum_safety_margin(),
            "collision": float(collision),
            "success": float(self.distance_to_goal() <= self.config.goal_tolerance),
            "control_steps": float(self.control_steps),
        }

    def render(
        self,
        ax=None,
        subgoal: Optional[np.ndarray] = None,
        predicted: Optional[np.ndarray] = None,
        pause: float = 0.001,
    ):
        """Render the current state and return the Matplotlib axes."""

        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))
        ax.clear()
        xmin, xmax, ymin, ymax = self.config.world_bounds
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
        ax.grid(True, alpha=0.25)
        for obstacle in self.obstacles:
            ax.add_patch(Circle(obstacle.center, obstacle.radius, color="tab:red", alpha=0.65))
            safe_radius = obstacle.radius + self.robot.radius + self.safety_margin
            ax.add_patch(Circle(obstacle.center, safe_radius, fill=False, ls="--", color="tab:red"))
        trajectory = np.asarray(self.trajectory)
        ax.plot(trajectory[:, 0], trajectory[:, 1], color="tab:blue", lw=1.5, label="robot path")
        ax.add_patch(Circle(self.state[:2], self.robot.radius, color="tab:blue", alpha=0.8))
        ax.arrow(
            self.state[0],
            self.state[1],
            0.35 * np.cos(self.state[2]),
            0.35 * np.sin(self.state[2]),
            width=0.025,
            color="navy",
        )
        ax.scatter(*self.goal, marker="*", s=180, color="tab:green", label="goal")
        if subgoal is not None:
            ax.scatter(*subgoal, marker="x", s=90, color="tab:orange", label="subgoal")
        if predicted is not None and len(predicted):
            ax.plot(predicted[:, 0], predicted[:, 1], "--", color="tab:purple", label="MPC")
        ax.legend(loc="upper left")
        ax.set_title("Hierarchical safe RL-MPC navigation")
        if pause > 0.0:
            plt.pause(pause)
        return ax
