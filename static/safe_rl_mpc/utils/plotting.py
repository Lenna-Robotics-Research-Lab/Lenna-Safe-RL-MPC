"""Publication-quality evaluation and training plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from ..envs.navigation import Obstacle


def plot_evaluation(
    output_dir: str | Path,
    trajectory: np.ndarray,
    subgoals: np.ndarray,
    obstacles: Sequence[Obstacle],
    robot_radius: float,
    safety_margin: float,
    goal: np.ndarray,
    nominal_controls: np.ndarray,
    filtered_controls: np.ndarray,
    cbf_values: np.ndarray,
    dt: float,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for index, obstacle in enumerate(obstacles):
        label = "obstacle" if index == 0 else None
        ax.add_patch(Circle(obstacle.center, obstacle.radius, color="tab:red", alpha=0.65, label=label))
        safe_radius = obstacle.radius + robot_radius + safety_margin
        ax.add_patch(Circle(obstacle.center, safe_radius, fill=False, ls="--", lw=1.2, color="tab:red"))
    ax.plot(trajectory[:, 0], trajectory[:, 1], lw=2.0, color="tab:blue", label="robot trajectory")
    if len(subgoals):
        ax.scatter(subgoals[:, 0], subgoals[:, 1], s=28, marker="x", color="tab:orange", label="RL subgoals")
    ax.scatter(*trajectory[0, :2], marker="o", s=70, color="black", label="start")
    ax.scatter(*goal, marker="*", s=180, color="tab:green", label="goal")
    ax.set(xlabel="x [m]", ylabel="y [m]", title="Safe hierarchical navigation")
    ax.axis("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", ncol=2)
    fig.savefig(output / "trajectory.png", dpi=180)
    plt.close(fig)

    if len(filtered_controls):
        time = np.arange(len(filtered_controls)) * dt
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
        labels = [("linear acceleration", "a [m/s²]"), ("angular acceleration", "alpha [rad/s²]")]
        for index, (title, ylabel) in enumerate(labels):
            axes[index].plot(time, nominal_controls[:, index], "--", color="0.45", label="MPC nominal")
            axes[index].plot(time, filtered_controls[:, index], color="tab:blue", label="CBF filtered")
            axes[index].set(ylabel=ylabel, title=title)
            axes[index].grid(True, alpha=0.25)
        axes[0].legend(loc="best")
        axes[-1].set_xlabel("time [s]")
        fig.savefig(output / "controls.png", dpi=180)
        plt.close(fig)

    if len(cbf_values):
        time = np.arange(len(cbf_values)) * dt
        fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
        ax.plot(time, cbf_values, color="tab:purple", lw=1.8, label="minimum h")
        ax.axhline(0.0, color="tab:red", ls="--", label="safe-set boundary")
        ax.set(xlabel="time [s]", ylabel="h [m]", title="Minimum control-barrier value")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        fig.savefig(output / "cbf_values.png", dpi=180)
        plt.close(fig)


def plot_training(metrics: Iterable[Dict[str, float]], output_path: str | Path) -> None:
    rows = list(metrics)
    if not rows:
        return
    episodes = np.asarray([row["episode"] for row in rows])
    rewards = np.asarray([row["reward"] for row in rows])
    window = min(20, len(rewards))
    smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    axes[0].plot(episodes, rewards, alpha=0.35, color="tab:blue", label="episode")
    axes[0].plot(episodes[window - 1 :], smooth, color="navy", label="moving mean")
    axes[0].set_ylabel("reward")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(episodes, [row["minimum_safety_margin"] for row in rows], color="tab:purple")
    axes[1].axhline(0.0, color="tab:red", ls="--")
    axes[1].set(xlabel="episode", ylabel="minimum h [m]")
    axes[1].grid(True, alpha=0.25)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
