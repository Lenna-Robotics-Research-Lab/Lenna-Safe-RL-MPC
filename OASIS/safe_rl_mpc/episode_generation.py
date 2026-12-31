"""Reproducible random navigation scenes.

Version 1:
- variable obstacle counts;
- random static maps and start/goal pairs;
- smooth segment motion for dynamic obstacles;
- initial-clearance and static-connectivity checks.
"""

from collections import deque
from copy import deepcopy

import numpy as np


GENERATOR_VERSION = "random_scenes_v1"

# Inclusive count ranges: (static range, dynamic range).
FAMILIES = {
    "sparse_mixed": ((0, 2), (1, 3)),
    "static_only": ((2, 6), (0, 0)),
    "dynamic_only": ((0, 0), (2, 8)),
    "moderate_mixed": ((2, 4), (2, 5)),
    "dense_mixed": ((3, 4), (6, 8)),
}


def segment_distance(point, start, end):
    """Distance from a point to a closed line segment."""
    delta = end - start
    denominator = float(delta @ delta)
    if denominator == 0.0:
        return float(np.linalg.norm(point - start))

    fraction = np.clip(
        float((point - start) @ delta) / denominator,
        0.0,
        1.0,
    )
    closest = start + fraction * delta
    return float(np.linalg.norm(point - closest))


def static_route_exists(
    start, goal, obstacles, bounds, robot_radius, margin, resolution=0.15
):
    """Conservative grid connectivity check for the static map.

    This checks geometric connectivity, not dynamic feasibility.
    """
    xmin, xmax, ymin, ymax = bounds
    padding = robot_radius + margin

    if xmax - xmin <= 2 * padding or ymax - ymin <= 2 * padding:
        return False

    xs = np.linspace(
        xmin + padding,
        xmax - padding,
        int(np.ceil((xmax - xmin - 2 * padding) / resolution)) + 1,
    )
    ys = np.linspace(
        ymin + padding,
        ymax - padding,
        int(np.ceil((ymax - ymin - 2 * padding) / resolution)) + 1,
    )

    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    points = np.stack([xx, yy], axis=-1)
    free = np.ones(xx.shape, dtype=bool)

    # Extra inflation makes adjacent free-cell connections conservative.
    grid_allowance = resolution / np.sqrt(2.0)

    for obstacle in obstacles:
        center = np.asarray(obstacle[:2])
        inflated_radius = (
            obstacle[2] + robot_radius + margin + grid_allowance
        )
        free &= np.linalg.norm(points - center, axis=-1) > inflated_radius

    start_index = (
        int(np.argmin(abs(xs - start[0]))),
        int(np.argmin(abs(ys - start[1]))),
    )
    goal_index = (
        int(np.argmin(abs(xs - goal[0]))),
        int(np.argmin(abs(ys - goal[1]))),
    )

    if not free[start_index] or not free[goal_index]:
        return False

    # Validate the exact endpoints' connections to the grid.
    for endpoint, index in ((start, start_index), (goal, goal_index)):
        for obstacle in obstacles:
            if segment_distance(
                np.asarray(obstacle[:2]), endpoint, points[index]
            ) <= obstacle[2] + robot_radius + margin:
                return False

    pending = deque([start_index])
    visited = {start_index}

    while pending:
        current = pending.popleft()
        if current == goal_index:
            return True

        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = (current[0] + di, current[1] + dj)
            if (
                0 <= neighbor[0] < len(xs)
                and 0 <= neighbor[1] < len(ys)
                and free[neighbor]
                and neighbor not in visited
            ):
                visited.add(neighbor)
                pending.append(neighbor)

    return False


def sample_episode_config(base, scene_seed, family, *, fixed_layout_spec=False):
    """Return (episode_config, scene_metadata), leaving base unchanged."""
    if fixed_layout_spec:
        # Keep the requested counts and endpoints, but sample all obstacles.
        ns = len(base.environment.static_obstacles)
        nd = base.dynamic_obstacles.count
        static_range, dynamic_range = (ns, ns), (nd, nd)
    elif family not in FAMILIES:
        raise ValueError(f"Unknown scene family: {family}")

    else:
        static_range, dynamic_range = FAMILIES[family]
    capacity = base.environment.policy_obstacle_capacity

    if static_range[1] + dynamic_range[1] > capacity:
        raise ValueError(
            f"Family {family} requires capacity of at least "
            f"{static_range[1] + dynamic_range[1]}"
        )

    rng = np.random.default_rng(scene_seed)
    static_count = int(rng.integers(static_range[0], static_range[1] + 1))
    dynamic_count = int(rng.integers(dynamic_range[0], dynamic_range[1] + 1))

    bounds = base.environment.world_bounds
    xmin, xmax, ymin, ymax = bounds
    robot_radius = base.robot.radius
    moving_radius = base.dynamic_obstacles.radius
    spawn_margin = max(0.10, base.cbf.safety_margin)
    initial_reaction_time = 0.5  # seconds
    acceleration_bound = base.cbf.obstacle_acceleration_bound

    if dynamic_count and acceleration_bound <= 0:
        raise ValueError("Smooth dynamic scenes require a positive acceleration bound")

    robot_low = np.array([xmin, ymin]) + robot_radius + spawn_margin
    robot_high = np.array([xmax, ymax]) - robot_radius - spawn_margin

    if np.any(robot_low >= robot_high):
        raise ValueError("World is too small for the robot")

    def clear_of(point, radius, occupied):
        return all(
            np.linalg.norm(point - np.asarray(item[:2]))
            > radius + item[2] + spawn_margin
            for item in occupied
        )

    # Resample geometry, not counts, if placement/connectivity fails.
    for attempt in range(200):
        if fixed_layout_spec:
            start = np.asarray(base.environment.start[:2])
            goal = np.asarray(base.environment.goal)
            for point in (start, goal):
                if np.any(point < robot_low) or np.any(point > robot_high):
                    raise ValueError("Fixed endpoint outside usable workspace")
        else:
            start = rng.uniform(robot_low, robot_high)
            goal = rng.uniform(robot_low, robot_high)
            if not 3.0 <= np.linalg.norm(goal - start) <= 6.0:
                continue

        # Keep the whole success region clear of static obstacles initially.
        protected = [
            (*start, robot_radius),
            (*goal, robot_radius + base.environment.goal_tolerance),
        ]

        static = []
        for _ in range(static_count):
            for _ in range(500):
                radius = float(rng.uniform(0.25, 0.40))
                low = np.array([xmin, ymin]) + radius + spawn_margin
                high = np.array([xmax, ymax]) - radius - spawn_margin
                point = rng.uniform(low, high)

                if clear_of(point, radius, protected + static):
                    static.append(
                        (float(point[0]), float(point[1]), radius)
                    )
                    break
            else:
                break

        if len(static) != static_count:
            continue

        if not static_route_exists(
            start, goal, static, bounds, robot_radius, spawn_margin
        ):
            continue

        trajectories = []
        initial_dynamic = []

        for _ in range(dynamic_count):
            for _ in range(1000):
                amplitude = float(rng.uniform(0.8, 2.5))
                angle = float(rng.uniform(-np.pi, np.pi))
                direction = np.array([np.cos(angle), np.sin(angle)])

                # The entire segment must remain inside the world.
                extent = amplitude * np.abs(direction)
                low = (
                    np.array([xmin, ymin])
                    + moving_radius + spawn_margin + extent
                )
                high = (
                    np.array([xmax, ymax])
                    - moving_radius - spawn_margin - extent
                )

                if np.any(low >= high):
                    continue

                center = rng.uniform(low, high)
                segment_start = center - amplitude * direction
                segment_end = center + amplitude * direction

                # Moving obstacles must not pass through static obstacles.
                if any(
                    segment_distance(
                        np.asarray(item[:2]), segment_start, segment_end
                    ) <= moving_radius + item[2] + spawn_margin
                    for item in static
                ):
                    continue

                # Peak acceleration is speed**2 / amplitude.
                speed_limit = min(
                    0.65,
                    np.sqrt(0.95 * acceleration_bound * amplitude),
                )
                if speed_limit < 0.25:
                    continue

                speed = float(rng.uniform(0.25, speed_limit))
                phase = float(rng.uniform(-np.pi, np.pi))
                position = center + amplitude * np.sin(phase) * direction

                if not clear_of(
                    position,
                    moving_radius,
                    protected + static + initial_dynamic,
                ):
                    continue
                # Guarantee initial clearance for a stationary robot over
                # the reaction interval, using the obstacle's peak speed.
                required_start_distance = (
                    robot_radius
                    + moving_radius
                    + spawn_margin
                    + speed * initial_reaction_time
                )

                if np.linalg.norm(position - start) <= required_start_distance:
                    continue
                trajectories.append({
                    "center": center.tolist(),
                    "direction": direction.tolist(),
                    "amplitude": amplitude,
                    "speed": speed,
                    "phase": phase,
                })
                initial_dynamic.append(
                    (float(position[0]), float(position[1]), moving_radius)
                )
                break
            else:
                break

        if len(trajectories) != dynamic_count:
            continue

        config = deepcopy(base)
        heading = float(
            np.arctan2(goal[1] - start[1], goal[0] - start[0])
            + rng.uniform(-0.30, 0.30)
        )

        config.seed = int(scene_seed)
        config.environment.start = (
            float(start[0]), float(start[1]), heading, 0.0, 0.0
        )
        if fixed_layout_spec:
            config.environment.start = base.environment.start
        config.environment.goal = (float(goal[0]), float(goal[1]))
        config.environment.static_obstacles = static
        config.dynamic_obstacles.count = dynamic_count
        config.dynamic_obstacles.trajectories = trajectories

        # The explicit trajectories already define their motion.
        config.dynamic_obstacles.motion_uncertainty = 0.0

        # Keep observation normalization constant across sampled scenes.
        config.dynamic_obstacles.speed = 0.65

        metadata = {
            "generator_version": GENERATOR_VERSION,
            "scene_seed": int(scene_seed),
            "family": family,
            "static_count": static_count,
            "dynamic_count": dynamic_count,
            "sampling_attempts": attempt + 1,
            "initial_reaction_time_s": initial_reaction_time,            
        }
        return config, metadata

    raise RuntimeError(
        f"Could not generate a valid {family} scene for seed {scene_seed}. "
        "Inspect sampling constraints instead of silently skipping the seed."
    )
    
def scheduled_episode_config(base, scene_root, phase, episode):
    """Choose a reproducible family and scene for one episode.

    Each block of five episodes contains every family once.
    Demonstration, training, validation, and test streams are separate.
    """
    phase_ids = {
        "demonstration": 0,
        "training": 1,
        "validation": 2,
        "test": 3,
    }

    if phase not in phase_ids:
        raise ValueError(f"Unknown phase: {phase}")
    if scene_root < 0 or episode < 0:
        raise ValueError("Seeds and episode indices must be non-negative")

    phase_id = phase_ids[phase]
    families = tuple(FAMILIES)
    block, position = divmod(episode, len(families))

    # Family order depends on the block, not on policy behavior.
    order_rng = np.random.default_rng(
        np.random.SeedSequence([scene_root, phase_id, block, 0])
    )
    order = order_rng.permutation(len(families))
    family = families[int(order[position])]

    # Each episode gets its own independently derived scene seed.
    scene_seed = int(
        np.random.SeedSequence(
            [scene_root, phase_id, episode, 1]
        ).generate_state(1, dtype=np.uint64)[0]
    )

    config, metadata = sample_episode_config(
        base, scene_seed, family
    )
    metadata["scene_root"] = int(scene_root)
    return config, metadata