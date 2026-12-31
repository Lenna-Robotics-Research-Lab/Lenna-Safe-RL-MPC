"""Reusable training/evaluation helpers and metric definitions.

The ablation runner deliberately calls these helpers with identical episode
seeds.  A reset reconstructs each dynamic crowd from its seed, so controller
comparisons are paired rather than confounded by different pedestrians.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from .hierarchy import HierarchicalNavigationEnv


@dataclass
class EpisodeRecord:
    metrics: Dict[str, float]
    trajectory: np.ndarray
    obstacle_history: np.ndarray
    controls: np.ndarray
    nominal_controls: np.ndarray
    subgoals: np.ndarray
    safety_margins: np.ndarray
    hocbf_values: np.ndarray
    hocbf_slacks: np.ndarray
    predicted_hocbf_residuals: np.ndarray
    control_diagnostics: list = field(default_factory=list)


def seed_everything(seed: int) -> None:
    """Seed NumPy and PyTorch without requiring PyTorch for evaluation."""

    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def run_episode(
    environment: HierarchicalNavigationEnv,
    policy: Optional[Any],
    seed: int,
    deterministic: bool = True,
) -> EpisodeRecord:
    observation, _ = environment.reset(seed=seed, randomize=True)
    done = False
    total_reward = 0.0
    reward_components = dict.fromkeys(("navigation_reward", "qp_failure_penalty", "emergency_stop_penalty", "optimization_penalty"), 0.0)
    high_level_steps = 0
    info: Dict[str, float] = {}
    while not done:
        if environment.mode.use_rl:
            if policy is None:
                raise ValueError("RL ablation requires a subgoal policy")
            try:
                action = policy.act(observation, deterministic=deterministic)
            except TypeError:
                action = policy.act(observation)
        else:
            action = None
        observation, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        for key in reward_components:
            reward_components[key] += info[key]
        high_level_steps += 1
        done = bool(terminated or truncated)

    controls = np.asarray(environment.applied_controls, dtype=np.float64)
    nominal = np.asarray(environment.nominal_controls, dtype=np.float64)
    dt = environment.config.robot.dt
    effort = float(dt * np.sum(controls**2)) if controls.size else 0.0
    smoothness = (
        float(np.sum(np.diff(controls, axis=0) ** 2) / max(len(controls) - 1, 1))
        if len(controls) > 1
        else 0.0
    )
    slacks = np.asarray(environment.hocbf_slacks, dtype=np.float64)
    predicted_residuals = np.asarray(
        environment.predicted_hocbf_residuals, dtype=np.float64
    )
    finite_predicted_residuals = predicted_residuals[
        np.isfinite(predicted_residuals)
    ]
    path_length = environment.plant.path_length()
    straight_distance = float(
        np.linalg.norm(
            np.asarray(environment.config.environment.goal)
            - np.asarray(environment.config.environment.start[:2])
        )
    )
    success = bool(info.get("success", 0.0))
    collision = bool(info.get("collision", 0.0))
    margins = np.asarray(environment.plant.safety_margins, dtype=np.float64)
    residuals = np.asarray(environment.cbf_residuals, dtype=np.float64)
    finite_residuals = residuals[np.isfinite(residuals)]
    metrics = {
        "seed": float(seed),
        "reward": float(total_reward),
        **reward_components,
        "success": float(success),
        "collision": float(collision),
        "out_of_bounds": float(info.get("out_of_bounds", 0.0)),
        "duration_s": float(environment.plant.control_steps * dt),
        "time_to_goal_s": float(environment.plant.control_steps * dt) if success else float("nan"),
        "path_length_m": float(path_length),
        "path_efficiency_pct": (
            float(100.0 * straight_distance / max(path_length, straight_distance))
            if success
            else 0.0
        ),
        "minimum_safety_margin_m": float(np.min(margins)),
        "safety_violation_steps": float(environment.plant.safety_violation_steps),
        "control_effort": effort,
        "control_smoothness": smoothness,
        # No downstream safety projection exists in the unified architecture.
        "interventions": 0.0,
        "intervention_rate_pct": 0.0,
        "mean_intervention_magnitude": 0.0,
        "mpc_failures": float(environment.mpc_failures),
        "mpc_recovery_steps": float(sum(
            item["backend"].startswith("mpc_recovery_")
            for item in environment.control_diagnostics
        )),
        "emergency_stop_steps": float(sum(
            item["backend"] == "emergency_stop"
            for item in environment.control_diagnostics
        )),
        "cbf_failures": float(environment.cbf_failures),
        "mean_mpc_ms": float(1000.0 * np.mean(environment.mpc_times)),
        "p95_mpc_ms": float(1000.0 * np.percentile(environment.mpc_times, 95)),
        "mean_cbf_ms": (
            float(1000.0 * np.mean(environment.cbf_times)) if environment.cbf_times else 0.0
        ),
        "p95_cbf_ms": (
            float(1000.0 * np.percentile(environment.cbf_times, 95))
            if environment.cbf_times
            else 0.0
        ),
        "minimum_hocbf_residual": (
            float(np.min(finite_residuals)) if len(finite_residuals) else float("nan")
        ),
        "maximum_hocbf_slack": float(np.max(slacks)) if len(slacks) else 0.0,
        "hocbf_relaxed_steps": float(
            np.sum(slacks > environment.config.mpc.slack_tolerance)
        ),
        "minimum_predicted_hocbf_residual": (
            float(np.min(finite_predicted_residuals))
            if len(finite_predicted_residuals)
            else float("nan")
        ),
        "high_level_steps": float(high_level_steps),
    }
    return EpisodeRecord(
        metrics=metrics,
        trajectory=np.asarray(environment.plant.trajectory),
        obstacle_history=np.asarray(environment.plant.obstacle_history),
        controls=controls,
        nominal_controls=nominal,
        subgoals=np.asarray(environment.subgoals),
        safety_margins=margins,
        hocbf_values=np.asarray(environment.cbf_values),
        hocbf_slacks=slacks,
        predicted_hocbf_residuals=predicted_residuals,
        control_diagnostics=list(environment.control_diagnostics),       
    )


def summarize(rows):
    """Aggregate numeric episode dictionaries without hiding failed runs."""

    keys = [key for key in rows[0] if key != "seed"]
    summary = {"episodes": len(rows)}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        valid = values[np.isfinite(values)]
        summary[key + "_mean"] = float(np.mean(valid)) if len(valid) else float("nan")
        summary[key + "_std"] = float(np.std(valid, ddof=0)) if len(valid) else float("nan")
    summary["success_rate_pct"] = 100.0 * summary["success_mean"]
    summary["collision_rate_pct"] = 100.0 * summary["collision_mean"]
    return summary
