"""Typed configuration for the complete hierarchical controller."""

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
    v_max: float = 1.0
    omega_min: float = -1.8
    omega_max: float = 1.8
    acceleration_min: float = -2.5
    acceleration_max: float = 1.5
    angular_acceleration_min: float = -3.0
    angular_acceleration_max: float = 3.0


@dataclass
class MPCConfig:
    horizon: int = 15
    backend: str = "auto"
    max_iterations: int = 80
    solver_tolerance: float = 1.0e-4
    position_weight: float = 5.0
    heading_weight: float = 0.25
    speed_weight: float = 0.4
    acceleration_weight: float = 0.08
    angular_acceleration_weight: float = 0.05
    control_rate_weight: float = 0.12
    terminal_weight: float = 24.0
    obstacle_slack_weight: float = 2.0e4
    planning_margin: float = 0.22


@dataclass
class CBFConfig:
    safety_margin: float = 0.18
    gamma1: float = 3.0
    gamma2: float = 3.0
    control_weight_acceleration: float = 1.0
    control_weight_angular: float = 0.25
    active_distance: float = 2.25
    tolerance: float = 1.0e-6
    backend: str = "auto"


@dataclass
class EnvironmentConfig:
    start: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    goal: Tuple[float, float] = (6.0, 0.0)
    goal_tolerance: float = 0.30
    world_bounds: Tuple[float, float, float, float] = (-0.75, 6.75, -2.75, 2.75)
    max_control_steps: int = 220
    subgoal_hold_steps: int = 5
    max_subgoal_distance: float = 1.40
    sensor_range: float = 4.0
    obstacles: List[Tuple[float, float, float]] = field(
        default_factory=lambda: [
            (1.8, 0.20, 0.48),
            (3.4, -0.65, 0.52),
            (4.8, 0.45, 0.50),
        ]
    )
    progress_reward: float = 10.0
    step_penalty: float = 0.08
    control_penalty: float = 0.015
    cbf_intervention_penalty: float = 0.025
    success_reward: float = 120.0
    collision_penalty: float = 120.0


@dataclass
class SACConfig:
    hidden_sizes: Tuple[int, int] = (256, 256)
    replay_capacity: int = 250_000
    batch_size: int = 256
    discount: float = 0.99
    target_smoothing: float = 0.005
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 3.0e-4
    alpha_learning_rate: float = 3.0e-4
    target_entropy: float = -2.0
    reward_scale: float = 0.1
    warmup_steps: int = 0
    updates_per_step: int = 1
    behavior_cloning_steps: int = 600
    demonstration_episodes: int = 3
    online_imitation_steps: int = 120
    imitation_weight: float = 4.0
    imitation_decay_steps: int = 10_000


@dataclass
class SystemConfig:
    seed: int = 7
    robot: RobotConfig = field(default_factory=RobotConfig)
    mpc: MPCConfig = field(default_factory=MPCConfig)
    cbf: CBFConfig = field(default_factory=CBFConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    sac: SACConfig = field(default_factory=SACConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _update_dataclass(instance: Any, values: Dict[str, Any]) -> Any:
    valid = {item.name: item for item in fields(instance)}
    for key, value in values.items():
        if key not in valid:
            raise KeyError("Unknown configuration key: {}".format(key))
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            if isinstance(current, tuple) and isinstance(value, Sequence):
                value = tuple(value)
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path | None = None) -> SystemConfig:
    """Load YAML values on top of validated defaults."""

    config = SystemConfig()
    if path is None:
        return config
    with Path(path).expanduser().open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError("The configuration root must be a mapping.")
    return _update_dataclass(config, values)
