"""Differential-drive navigation with static and moving circular obstacles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..config import DynamicObstacleConfig, EnvironmentConfig, RobotConfig
from ..dynamics import rk4_step, world_to_body


@dataclass
class MotionObstacle:
    """Circular obstacle state used consistently by perception, MPC, and CBF."""

    position: np.ndarray
    velocity: np.ndarray
    radius: float
    dynamic: bool = False
    behavior: str = "static"
    origin: Optional[np.ndarray] = None
    phase: float = 0.0
    speed: float = 0.0
    direction: Optional[np.ndarray] = None
    amplitude: float = 0.0

    def copy(self) -> "MotionObstacle":
        return MotionObstacle(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            radius=self.radius,
            dynamic=self.dynamic,
            behavior=self.behavior,
            origin=None if self.origin is None else self.origin.copy(),
            phase=self.phase,
            speed=self.speed,
            direction=(
                None if self.direction is None
                else self.direction.copy()
            ),
            amplitude=self.amplitude,
        )
        
    # def copy(self) -> "MotionObstacle":
    #     return MotionObstacle(
    #         self.position.copy(),
    #         self.velocity.copy(),
    #         self.radius,
    #         self.dynamic,
    #         self.behavior,
    #         None if self.origin is None else self.origin.copy(),
    #         self.phase,
    #         self.speed,
    #     )

    def predicted_position(self, time_offset: float) -> np.ndarray:
        """Constant-velocity prediction used by the NMPC."""

        return self.position + time_offset * self.velocity


class DynamicNavigationEnv:
    """Dependency-free, Gymnasium-style simulation environment."""

    def __init__(
        self,
        robot: RobotConfig,
        environment: EnvironmentConfig,
        dynamic: DynamicObstacleConfig,
        safety_margin: float,
        seed: int = 0,
    ) -> None:
        self.robot = robot
        self.config = environment
        self.dynamic_config = dynamic
        self.safety_margin = float(safety_margin)
        self.goal = np.asarray(environment.goal, dtype=np.float64)
        self._rng = np.random.default_rng(seed)
        self.state = np.asarray(environment.start, dtype=np.float64)
        self.static_obstacles = [
            MotionObstacle(np.array(values[:2], dtype=np.float64), np.zeros(2), values[2])
            for values in environment.static_obstacles
        ]
        self.dynamic_obstacles: List[MotionObstacle] = []
        self.control_steps = 0
        self.simulation_time = 0.0
        self.collision_count = 0
        self.safety_violation_steps = 0
        self.trajectory: List[np.ndarray] = []
        self.controls: List[np.ndarray] = []
        self.safety_margins: List[float] = []
        self.obstacle_history: List[np.ndarray] = []

    @property
    def obstacle_count(self) -> int:
        return len(self.static_obstacles) + self.dynamic_config.count

    @property
    def observation_size(self) -> int:
        # goal (2), robot motion (2), then [relative p, clearance,
        # relative velocity, dynamic flag] = 6 per obstacle.
        return 4 + 6 * self.obstacle_count

    def reset(self, seed: Optional[int] = None, randomize: bool = True):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.state = np.asarray(self.config.start, dtype=np.float64).copy()
        if randomize and self.dynamic_config.trajectories is None:
            self.state[1] += self._rng.uniform(-0.10, 0.10)
            self.state[2] += self._rng.uniform(-0.07, 0.07)
        self.dynamic_obstacles = self._spawn_dynamic_obstacles()
        self.control_steps = 0
        self.simulation_time = 0.0
        self.collision_count = 0
        self.safety_violation_steps = 0
        self.trajectory = [self.state.copy()]
        self.controls = []
        self.safety_margins = [self.minimum_safety_margin()]
        self.obstacle_history = [self._obstacle_positions()]
        return self.policy_observation(), self._info(False)

    def all_obstacles(self) -> List[MotionObstacle]:
        return [item.copy() for item in self.static_obstacles + self.dynamic_obstacles]

    def perceived_obstacles(self) -> List[MotionObstacle]:
        obstacles = self.all_obstacles()
        position_noise = self.dynamic_config.sensing_noise_position
        velocity_noise = self.dynamic_config.sensing_noise_velocity
        for obstacle in obstacles:
            if position_noise > 0.0:
                obstacle.position += self._rng.normal(0.0, position_noise, size=2)
            if obstacle.dynamic and velocity_noise > 0.0:
                obstacle.velocity += self._rng.normal(0.0, velocity_noise, size=2)
        return obstacles

    def observation(self, obstacles: Optional[Sequence[MotionObstacle]] = None) -> np.ndarray:
        obstacles = list(obstacles) if obstacles is not None else self.perceived_obstacles()
        heading = self.state[2]
        scale = self.config.sensor_range
        goal_body = world_to_body(self.goal - self.state[:2], heading) / scale
        robot_velocity = self.state[3] * np.array([np.cos(heading), np.sin(heading)])
        features: List[float] = [
            goal_body[0],
            goal_body[1],
            self.state[3] / self.robot.v_max,
            self.state[4] / abs(self.robot.omega_max),
        ]
        ordered = sorted(obstacles, key=lambda item: np.linalg.norm(item.position - self.state[:2]))
        for obstacle in ordered:
            relative_world = obstacle.position - self.state[:2]
            relative_body = world_to_body(relative_world, heading) / scale
            clearance = (
                np.linalg.norm(relative_world) - self.robot.radius - obstacle.radius
            ) / scale
            relative_velocity_body = world_to_body(
                obstacle.velocity - robot_velocity, heading
            ) / max(self.robot.v_max, self.dynamic_config.speed, 1.0e-6)
            features.extend(
                [
                    relative_body[0],
                    relative_body[1],
                    clearance,
                    relative_velocity_body[0],
                    relative_velocity_body[1],
                    float(obstacle.dynamic),
                ]
            )
        return np.clip(np.asarray(features, dtype=np.float32), -2.5, 2.5)
    
    @property
    def policy_observation_size(self) -> int:
        """Four robot/goal features and seven features per obstacle slot."""
        return 4 + 7 * self.config.policy_obstacle_capacity

    def policy_observation(
        self,
        obstacles: Optional[Sequence[MotionObstacle]] = None,
    ) -> np.ndarray:
        """Fixed-capacity observation with an explicit validity flag.

        Slot format:
        [relative_x, relative_y, clearance,
         relative_vx, relative_vy, dynamic, valid]

        Real obstacles have valid=1.
        Unused slots contain only zeros.
        Optimization feedback is appended later by the hierarchy.
        """
        capacity = self.config.policy_obstacle_capacity

        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError(
                "policy_obstacle_capacity must be a positive integer"
            )

        # Obtain one set of perceived obstacles for this observation.
        perceived = (
            self.perceived_obstacles()
            if obstacles is None
            else list(obstacles)
        )

        if len(perceived) > capacity:
            raise ValueError(
                f"Scene contains {len(perceived)} obstacles, "
                f"but policy capacity is {capacity}. "
                "Increase policy_obstacle_capacity or reduce the scene count."
            )

        # Reuse the existing normalization and nearest-first ordering.
        # Passing the list prevents another perception-noise sample.
        original = self.observation(obstacles=perceived)

        result = np.zeros(
            self.policy_observation_size,
            dtype=np.float32,
        )
        result[:4] = original[:4]

        count = len(perceived)
        if count:
            original_slots = original[4:].reshape(count, 6)
            padded_slots = result[4:].reshape(capacity, 7)

            padded_slots[:count, :6] = original_slots
            padded_slots[:count, 6] = 1.0

        return result

    def step(self, control: Iterable[float]):
        lower = np.array([self.robot.acceleration_min, self.robot.angular_acceleration_min])
        upper = np.array([self.robot.acceleration_max, self.robot.angular_acceleration_max])
        command = np.clip(np.asarray(control, dtype=np.float64), lower, upper)
        previous_distance = self.distance_to_goal()
        previous_position = self.state[:2].copy()

        self.state = rk4_step(self.state, command, self.robot.dt, self.robot)
        self.simulation_time += self.robot.dt
        self._advance_dynamic_obstacles()
        self.control_steps += 1

        collision = self.in_collision()
        if collision:
            self.collision_count += 1
        minimum_h = self.minimum_safety_margin()
        if minimum_h < 0.0:
            self.safety_violation_steps += 1
        success = self.distance_to_goal() <= self.config.goal_tolerance
        out_of_bounds = not self._inside_bounds()
        terminated = bool(collision or success or out_of_bounds)
        truncated = bool(self.control_steps >= self.config.max_control_steps and not terminated)

        progress = previous_distance - self.distance_to_goal()
        reward = self.config.progress_reward * progress - self.config.step_penalty
        reward -= self.config.control_penalty * float(command @ command)
        if success:
            reward += self.config.success_reward
        if collision or out_of_bounds:
            reward -= self.config.collision_penalty

        self.trajectory.append(self.state.copy())
        self.controls.append(command.copy())
        self.safety_margins.append(minimum_h)
        self.obstacle_history.append(self._obstacle_positions())
        info = self._info(collision)
        info["step_distance"] = float(np.linalg.norm(self.state[:2] - previous_position))
        return self.policy_observation(), float(reward), terminated, truncated, info

    def distance_to_goal(self) -> float:
        return float(np.linalg.norm(self.state[:2] - self.goal))

    def clearances(self, include_safety_margin: bool = False) -> np.ndarray:
        extra = self.safety_margin if include_safety_margin else 0.0
        return np.asarray(
            [
                np.linalg.norm(self.state[:2] - obstacle.position)
                - self.robot.radius
                - obstacle.radius
                - extra
                for obstacle in self.static_obstacles + self.dynamic_obstacles
            ]
        )

    def minimum_safety_margin(self) -> float:
        return float(np.min(self.clearances(True)))

    def in_collision(self) -> bool:
        return bool(np.any(self.clearances(False) <= 0.0))

    def path_length(self) -> float:
        positions = np.asarray(self.trajectory)[:, :2]
        return float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))

    def _inside_bounds(self) -> bool:
        xmin, xmax, ymin, ymax = self.config.world_bounds
        return bool(xmin <= self.state[0] <= xmax and ymin <= self.state[1] <= ymax)

    def _spawn_dynamic_obstacles(self) -> List[MotionObstacle]:
        specifications = self.dynamic_config.trajectories

        if specifications is not None:
            if len(specifications) != self.dynamic_config.count:
                raise ValueError(
                    "Trajectory count does not match dynamic obstacle count"
                )

            obstacles = []
            for spec in specifications:
                center = np.asarray(spec["center"], dtype=np.float64)
                direction = np.asarray(
                    spec["direction"], dtype=np.float64
                )
                amplitude = float(spec["amplitude"])
                speed = float(spec["speed"])
                phase = float(spec["phase"])

                if amplitude <= 0.0 or speed <= 0.0:
                    raise ValueError("Amplitude and speed must be positive")
                if not np.isclose(np.linalg.norm(direction), 1.0):
                    raise ValueError("Motion direction must have unit length")

                position = (
                    center + amplitude * np.sin(phase) * direction
                )
                velocity = speed * np.cos(phase) * direction

                obstacles.append(
                    MotionObstacle(
                        position=position,
                        velocity=velocity,
                        radius=self.dynamic_config.radius,
                        dynamic=True,
                        behavior="segment_sine",
                        origin=center,
                        phase=phase,
                        speed=speed,
                        direction=direction,
                        amplitude=amplitude,
                    )
                )

            return obstacles
        count = self.dynamic_config.count
        if count < 0 or count > 8:
            raise ValueError("dynamic obstacle count must be between 0 and 8")
        obstacles: List[MotionObstacle] = []
        if count == 0:
            return obstacles
        x_positions = np.linspace(1.35, 5.20, count)
        for index, x_position in enumerate(x_positions):
            requested = self.dynamic_config.behavior.lower()
            behavior = (
                "crossing" if requested == "mixed" and index % 2 == 0 else
                "sinusoidal" if requested == "mixed" else requested
            )
            phase = self._rng.uniform(-np.pi, np.pi)
            speed = self.dynamic_config.speed * self._rng.uniform(0.85, 1.15)
            if behavior == "crossing":
                direction = 1.0 if index % 2 == 0 else -1.0
                position = np.array([x_position, self._rng.uniform(-1.9, 1.9)])
                velocity = np.array([0.0, direction * speed])
                origin = position.copy()
            elif behavior == "sinusoidal":
                amplitude = 1.75
                omega = speed / amplitude
                origin = np.array([x_position, 0.0])
                position = origin + np.array([0.0, amplitude * np.sin(phase)])
                velocity = np.array([0.0, amplitude * omega * np.cos(phase)])
            else:
                raise ValueError("behavior must be crossing, sinusoidal, or mixed")
            obstacles.append(
                MotionObstacle(
                    position=position,
                    velocity=velocity,
                    radius=self.dynamic_config.radius,
                    dynamic=True,
                    behavior=behavior,
                    origin=origin,
                    phase=phase,
                    speed=speed,
                )
            )
        return obstacles

    def _advance_dynamic_obstacles(self) -> None:
        _, _, ymin, ymax = self.config.world_bounds
        dt = self.robot.dt
        uncertainty = self.dynamic_config.motion_uncertainty
        for obstacle in self.dynamic_obstacles:
            if obstacle.behavior == "segment_sine":
                omega = obstacle.speed / obstacle.amplitude
                angle = omega * self.simulation_time + obstacle.phase

                obstacle.position = (
                    obstacle.origin
                    + obstacle.amplitude
                    * np.sin(angle)
                    * obstacle.direction
                )
                obstacle.velocity = (
                    obstacle.speed
                    * np.cos(angle)
                    * obstacle.direction
                )
                continue
            if obstacle.behavior == "crossing":
                perturbation = uncertainty * np.sin(0.8 * self.simulation_time + obstacle.phase)
                obstacle.velocity[0] = perturbation
                obstacle.position += dt * obstacle.velocity
                low = ymin + obstacle.radius
                high = ymax - obstacle.radius
                if obstacle.position[1] <= low or obstacle.position[1] >= high:
                    obstacle.position[1] = np.clip(obstacle.position[1], low, high)
                    obstacle.velocity[1] *= -1.0
            else:
                amplitude = 1.75
                omega = obstacle.speed / amplitude
                argument = omega * self.simulation_time + obstacle.phase
                obstacle.position[0] = obstacle.origin[0] + uncertainty * np.sin(0.55 * self.simulation_time + obstacle.phase)
                obstacle.position[1] = amplitude * np.sin(argument)
                obstacle.velocity[0] = uncertainty * 0.55 * np.cos(0.55 * self.simulation_time + obstacle.phase)
                obstacle.velocity[1] = amplitude * omega * np.cos(argument)

    def _obstacle_positions(self) -> np.ndarray:
        return np.asarray([item.position.copy() for item in self.static_obstacles + self.dynamic_obstacles])

    def _info(self, collision: bool) -> Dict[str, float]:
        return {
            "distance_to_goal": self.distance_to_goal(),
            "minimum_clearance": float(np.min(self.clearances(False))),
            "minimum_safety_margin": self.minimum_safety_margin(),
            "collision": float(collision),
            "success": float(self.distance_to_goal() <= self.config.goal_tolerance),
            "out_of_bounds": float(not self._inside_bounds()),
            "control_steps": float(self.control_steps),
            "safety_violation_steps": float(self.safety_violation_steps),
        }

    def render(self, ax=None, subgoal=None, predicted=None, pause: float = 0.001):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))
        ax.clear()
        xmin, xmax, ymin, ymax = self.config.world_bounds
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
        ax.grid(True, alpha=0.25)
        for obstacle in self.static_obstacles:
            ax.add_patch(Circle(obstacle.position, obstacle.radius, color="tab:red", alpha=0.65))
        for obstacle in self.dynamic_obstacles:
            ax.add_patch(Circle(obstacle.position, obstacle.radius, color="tab:orange", alpha=0.8))
            ax.arrow(*obstacle.position, *(0.5 * obstacle.velocity), width=0.015, color="darkorange")
        path = np.asarray(self.trajectory)
        ax.plot(path[:, 0], path[:, 1], color="tab:blue", lw=1.8)
        ax.add_patch(Circle(self.state[:2], self.robot.radius, color="tab:blue", alpha=0.8))
        ax.scatter(*self.goal, marker="*", s=170, color="tab:green")
        if subgoal is not None:
            ax.scatter(*subgoal, marker="x", s=80, color="black")
        if predicted is not None:
            ax.plot(predicted[:, 0], predicted[:, 1], "--", color="tab:purple")
        ax.set_title("Dynamic-crowd safe RL-MPC")
        if pause:
            plt.pause(pause)
        return ax
