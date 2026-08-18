"""Deterministic subgoal policy used for baselines and SAC bootstrapping."""

from __future__ import annotations

from typing import Tuple

import numpy as np


class HeuristicSubgoalPolicy:
    """Potential-field waypoint policy operating on normalized observations."""

    def __init__(self, obstacle_count: int = 3) -> None:
        self.obstacle_count = obstacle_count

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64)
        attractive = obs[:2]
        attractive_norm = float(np.linalg.norm(attractive))
        direction = attractive / max(attractive_norm, 1.0e-6)

        for index in range(self.obstacle_count):
            offset = 4 + 3 * index
            relative = obs[offset : offset + 2]
            clearance = float(obs[offset + 2])
            distance = max(float(np.linalg.norm(relative)), 0.05)
            in_front = relative[0] > -0.10
            influence = np.clip((0.50 - clearance) / 0.50, 0.0, 1.0)
            if in_front and influence > 0.0:
                away = -relative / distance
                if abs(relative[1]) < 0.05:
                    tangent = np.array([0.0, 1.0])
                else:
                    tangent = np.array([relative[1], -relative[0]]) / distance
                direction += influence * (0.65 * away + 1.15 * tangent)

        norm = float(np.linalg.norm(direction))
        if norm < 1.0e-8:
            return np.zeros(2, dtype=np.float32)
        return (direction / max(1.0, norm)).astype(np.float32)

    def synthetic_dataset(
        self,
        count: int,
        observation_size: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create diverse, physically structured demonstrations for actor warm start."""

        observations = np.zeros((count, observation_size), dtype=np.float32)
        targets = np.zeros((count, 2), dtype=np.float32)
        for row in range(count):
            goal_angle = rng.uniform(-np.pi, np.pi)
            goal_distance = rng.uniform(0.15, 1.6)
            observations[row, :2] = goal_distance * np.array(
                [np.cos(goal_angle), np.sin(goal_angle)]
            )
            observations[row, 2:4] = rng.uniform(-0.5, 0.5, size=2)
            for obstacle_index in range(self.obstacle_count):
                offset = 4 + 3 * obstacle_index
                angle = rng.uniform(-np.pi, np.pi)
                distance = rng.uniform(0.08, 1.0)
                observations[row, offset : offset + 2] = distance * np.array(
                    [np.cos(angle), np.sin(angle)]
                )
                observations[row, offset + 2] = rng.uniform(-0.05, 0.8)
            targets[row] = self.act(observations[row])
        return observations, targets
