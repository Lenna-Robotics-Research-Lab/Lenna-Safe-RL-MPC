"""Interaction-aware waypoint heuristic used only for SAC curriculum/baselines."""

from __future__ import annotations

import numpy as np


class HeuristicSubgoalPolicy:
    def __init__(self, obstacle_capacity: int) -> None:
        self.obstacle_capacity = int(obstacle_capacity)
        if self.obstacle_capacity < 1:
            raise ValueError("obstacle_capacity must be positive")

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64).reshape(-1)
        base_size = 4 + 7 * self.obstacle_capacity

        if obs.size not in (base_size, base_size + 1, base_size + 26):
            raise ValueError(
                f"Expected {base_size} inputs, or {base_size + 1} "
                f"with feedback; received {obs.size}"
            )
        goal = obs[:2]
        goal_direction = goal / max(float(np.linalg.norm(goal)), 1.0e-6)
        # Once the goal is within roughly 0.45 m, do not let obstacles that
        # are behind the robot induce a needless orbit around the target.
        if np.linalg.norm(goal) < 0.10:
            return goal_direction.astype(np.float32)

        # A small velocity-aware candidate lattice supplies stable expert
        # demonstrations without solving another optimization problem.  All
        # calculations use the normalized observation convention documented
        # by DynamicNavigationEnv.
        base_angle = np.arctan2(goal_direction[1], goal_direction[0])
        offsets = np.array([0.0, 0.38, -0.38, 0.72, -0.72, 1.02, -1.02])
        times = np.linspace(0.25, 3.0, 12)
        candidates, scores = [], []
        for angle_offset in offsets:
            angle = base_angle + angle_offset
            candidate = np.array([np.cos(angle), np.sin(angle)])
            score = 1.8 * float(candidate @ goal_direction) - 0.20 * angle_offset**2
            # 1.35 m waypoint range / 4.5 m sensor scale = 0.30.
            progress = np.minimum(0.30, (0.78 / 4.5) * times)
            robot_path = progress[:, None] * candidate[None, :]
            for index in range(self.obstacle_capacity):
                offset = 4 + 7 * index

                # An unused slot represents no physical obstacle.
                if obs[offset + 6] < 0.5:
                    continue
                relative = obs[offset : offset + 2]
                clearance = float(obs[offset + 2])
                relative_velocity = obs[offset + 3 : offset + 5]
                dynamic = obs[offset + 5] > 0.5
                radius_normalized = max(float(np.linalg.norm(relative)) - clearance, 0.0)
                # Relative velocity is scaled by approximately v_max=1.05.
                obstacle_velocity = 1.05 * relative_velocity + np.array([obs[2] * 1.05, 0.0])
                predicted_obstacle = relative[None, :] + (times[:, None] / 4.5) * obstacle_velocity
                predicted_clearance = np.linalg.norm(predicted_obstacle - robot_path, axis=1)
                predicted_clearance -= radius_normalized + 0.16 / 4.5
                minimum = float(np.min(predicted_clearance))
                danger = max(0.0, 0.11 - minimum)
                score -= (13.0 if dynamic else 9.0) * danger
                if minimum < 0.0:
                    score -= 18.0 * minimum**2
                # Yield behind a lateral crosser instead of trying to pass in
                # front of its motion.  This removes a common reciprocal
                # dance failure in the teacher data.
                if dynamic and relative[0] > -0.02 and abs(obstacle_velocity[1]) > 0.18:
                    moving_side = np.sign(obstacle_velocity[1])
                    score -= 1.35 * max(0.0, moving_side * candidate[1])
            candidates.append(candidate)
            scores.append(score)
        return candidates[int(np.argmax(scores))].astype(np.float32)
    
    def synthetic_dataset(self, count: int, observation_size: int, rng):
        base_size = 4 + 7 * self.obstacle_capacity

        if observation_size not in (base_size, base_size + 1, base_size + 26):
            raise ValueError("Unexpected synthetic observation size")

        observations = np.zeros(
            (count, observation_size),
            dtype=np.float32,
        )
        targets = np.zeros((count, 2), dtype=np.float32)

        if observation_size == base_size + 1:
            # Synthetic states have no actual optimization history.
            observations[:, -1] = -1.0

        for row in range(count):
            angle = rng.uniform(-np.pi, np.pi)
            distance = rng.uniform(0.1, 1.5)
            observations[row, :2] = distance * np.array(
                [np.cos(angle), np.sin(angle)]
            )
            observations[row, 2:4] = rng.uniform(-0.5, 0.5, 2)

            slots = observations[row, 4:base_size].reshape(
                self.obstacle_capacity, 7
            )

            # Include examples with different numbers of valid slots.
            active_count = int(
                rng.integers(0, self.obstacle_capacity + 1)
            )

            for index in range(active_count):
                obstacle_angle = rng.uniform(-np.pi, np.pi)
                obstacle_distance = rng.uniform(0.08, 1.0)

                slots[index, :2] = obstacle_distance * np.array(
                    [np.cos(obstacle_angle), np.sin(obstacle_angle)]
                )
                slots[index, 2] = rng.uniform(-0.05, 0.8)
                slots[index, 3:5] = rng.uniform(-0.8, 0.8, 2)
                slots[index, 5] = float(rng.integers(0, 2))
                slots[index, 6] = 1.0

            # Match the nearest-first ordering of real observations.
            if active_count:
                active = slots[:active_count].copy()
                order = np.argsort(
                    np.linalg.norm(active[:, :2], axis=1)
                )
                slots[:active_count] = active[order]

            targets[row] = self.act(observations[row])

        return observations, targets    

    # def synthetic_dataset(self, count: int, observation_size: int, rng):
    #     observations = np.zeros((count, observation_size), dtype=np.float32)
    #     base_size = 4 + 6 * self.obstacle_count

    #     if observation_size == base_size + 1:
    #         # Synthetic examples have no actual controller history.
    #         observations[:, -1] = -1.0
    #     elif observation_size != base_size:
    #         raise ValueError("Unexpected synthetic observation size")
        
    #     targets = np.zeros((count, 2), dtype=np.float32)
    #     for row in range(count):
    #         angle = rng.uniform(-np.pi, np.pi)
    #         distance = rng.uniform(0.1, 1.5)
    #         observations[row, :2] = distance * np.array([np.cos(angle), np.sin(angle)])
    #         observations[row, 2:4] = rng.uniform(-0.5, 0.5, 2)
    #         for index in range(self.obstacle_count):
    #             offset = 4 + 6 * index
    #             obstacle_angle = rng.uniform(-np.pi, np.pi)
    #             obstacle_distance = rng.uniform(0.08, 1.0)
    #             observations[row, offset : offset + 2] = obstacle_distance * np.array(
    #                 [np.cos(obstacle_angle), np.sin(obstacle_angle)]
    #             )
    #             observations[row, offset + 2] = rng.uniform(-0.05, 0.8)
    #             observations[row, offset + 3 : offset + 5] = rng.uniform(-0.8, 0.8, 2)
    #             observations[row, offset + 5] = float(index >= self.obstacle_count // 2)
    #         targets[row] = self.act(observations[row])
    #     return observations, targets
