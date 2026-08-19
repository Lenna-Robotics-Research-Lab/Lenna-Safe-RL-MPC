"""Typed experiment configuration with YAML overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml


@dataclass
class RobotConfig:
    dt: float = 0.1
    radius: float = 0.25
    v_min: float = 0.0
    v_max: float = 1.05
    omega_min: float = -1.8
    omega_max: float = 1.8
    acceleration_min: float = -2.8
    acceleration_max: float = 1.6
    angular_acceleration_min: float = -3.2
    angular_acceleration_max: float = 3.2


# @dataclass
# class MPCConfig:
#     horizon: int = 15
#     backend: str = "auto"
#     max_iterations: int = 70
#     solver_tolerance: float = 2.0e-4
#     position_weight: float = 5.0
#     heading_weight: float = 0.25
#     speed_weight: float = 0.35
#     acceleration_weight: float = 0.07
#     angular_acceleration_weight: float = 0.05
#     control_rate_weight: float = 0.10
#     terminal_weight: float = 25.0
#     obstacle_slack_weight: float = 2.0e4
#     planning_margin: float = 0.18


# @dataclass
# class CBFConfig:
#     safety_margin: float = 0.16
#     gamma1: float = 3.2
#     gamma2: float = 3.2
#     active_distance: float = 2.2
#     backend: str = "auto"
#     tolerance: float = 2.0e-5
#     acceleration_weight: float = 1.0
#     angular_acceleration_weight: float = 0.25
#     # Worst-case unmodelled obstacle acceleration projected on the
#     # robot-obstacle line of sight [m/s^2].  It is subtracted from the
#     # nominal h_ddot model, yielding a conservative robust HOCBF.
#     obstacle_acceleration_bound: float = 0.16
#     predictive_guard_horizon: float = 2.0
#     predictive_guard_margin: float = 0.10
#     predictive_braking_gain: float = 1.35

@dataclass
class MPCConfig:
    """Horizon, solver, and cost/constraint tuning for NonlinearMPC."""
 
    horizon: int = 20
    backend: str = "auto"  # "auto" (prefer CasADi, fall back to SciPy), "casadi", or "scipy"
 
    solver_tolerance: float = 1.0e-4
    max_iterations: int = 200
 
    # Extra clearance added on top of robot.radius + obstacle.radius when
    # building the safety constraint.
    planning_margin: float = 0.05
 
    # Stage-cost weights.
    position_weight: float = 6.0
    heading_weight: float = 0.8
    speed_weight: float = 1.0
    acceleration_weight: float = 0.05
    angular_acceleration_weight: float = 0.02
    control_rate_weight: float = 0.10
    terminal_weight: float = 12.0
 
    # Penalty on the HOCBF slack variables (see NonlinearMPC / _CasadiMPC).
    # Kept large relative to the other weights so the solver only dips into
    # the slack when the constraint would otherwise be infeasible.
    obstacle_slack_weight: float = 800.0
 
    # HOCBF class-K gains: alpha_1(r) = cbf_gamma1 * r, alpha_2(r) = cbf_gamma2 * r.
    # Equal gains give critically-damped barrier dynamics (double pole at
    # -gamma). Increase for a more aggressive/late response, decrease for
    # more conservative, earlier braking around obstacles.
    cbf_gamma1: float = 4.0
    cbf_gamma2: float = 4.0


@dataclass
class DynamicObstacleConfig:
    count: int = 3
    radius: float = 0.28
    speed: float = 0.48
    behavior: str = "mixed"  # crossing, sinusoidal, or mixed
    motion_uncertainty: float = 0.10
    sensing_noise_position: float = 0.0
    sensing_noise_velocity: float = 0.0


@dataclass
class EnvironmentConfig:
    start: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    goal: Tuple[float, float] = (6.0, 0.0)
    goal_tolerance: float = 0.30
    world_bounds: Tuple[float, float, float, float] = (-0.7, 6.7, -2.5, 2.5)
    max_control_steps: int = 140
    subgoal_hold_steps: int = 4
    max_subgoal_distance: float = 1.35
    sensor_range: float = 4.5
    static_obstacles: List[Tuple[float, float, float]] = field(
        default_factory=lambda: [
            (1.9, 1.12, 0.38),
            (3.25, -1.05, 0.40),
            (4.70, 1.05, 0.40),
        ]
    )
    progress_reward: float = 10.0
    step_penalty: float = 0.07
    control_penalty: float = 0.012
    intervention_penalty: float = 0.02
    success_reward: float = 120.0
    collision_penalty: float = 120.0


@dataclass
class SACConfig:
    hidden_sizes: Tuple[int, int] = (192, 192)
    replay_capacity: int = 120_000
    batch_size: int = 64
    discount: float = 0.99
    target_smoothing: float = 0.005
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 3.0e-4
    alpha_learning_rate: float = 3.0e-4
    target_entropy: float = -2.0
    reward_scale: float = 0.1
    behavior_cloning_steps: int = 1000
    demonstration_episodes: int = 6
    online_imitation_steps: int = 80
    imitation_weight: float = 3.0
    imitation_decay_steps: int = 5000
    updates_per_step: int = 1
    deployment_residual_weight: float = 0.10


@dataclass
class SystemConfig:
    seed: int = 7
    robot: RobotConfig = field(default_factory=RobotConfig)
    mpc: MPCConfig = field(default_factory=MPCConfig)
    cbf: CBFConfig = field(default_factory=CBFConfig)
    dynamic_obstacles: DynamicObstacleConfig = field(default_factory=DynamicObstacleConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    sac: SACConfig = field(default_factory=SACConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge(instance: Any, values: Dict[str, Any]) -> Any:
    valid = {item.name for item in fields(instance)}
    for key, value in values.items():
        if key not in valid:
            raise KeyError("Unknown configuration key: {}".format(key))
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            if isinstance(current, tuple) and isinstance(value, Sequence):
                value = tuple(value)
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path | None = None) -> SystemConfig:
    config = SystemConfig()
    if path is None:
        return config
    with Path(path).open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError("Configuration root must be a mapping.")
    return _merge(config, values)
