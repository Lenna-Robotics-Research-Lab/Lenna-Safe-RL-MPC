#!/usr/bin/env python3
"""Run paired A-E dynamic-crowd ablations and generate all report artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.patches import Circle
import numpy as np

from safe_rl_mpc.config import load_config
from safe_rl_mpc.experiments import run_episode, seed_everything, summarize
from safe_rl_mpc.hierarchy import ABLATION_MODES, HierarchicalNavigationEnv
from safe_rl_mpc.rl.sac import SACAgent
from safe_rl_mpc.rl.deployment import ResidualSACSubgoalPolicy
from safe_rl_mpc.rl.heuristic import HeuristicSubgoalPolicy
from safe_rl_mpc.utils.io import write_csv, write_json


def load_agent(checkpoint, environment, config, device):
    agent = SACAgent(environment.observation_size, 2, config.sac, device)
    metadata = agent.load(checkpoint)
    agent.actor.eval()
    # prior = HeuristicSubgoalPolicy(environment.plant.obstacle_count)
    prior = HeuristicSubgoalPolicy(
        environment.config.environment.policy_obstacle_capacity
    )
    deployment = ResidualSACSubgoalPolicy(
        agent, prior, config.sac.deployment_residual_weight
    )
    return deployment, metadata


def plot_summary(summary_rows, output):
    specs = [
        ("success_rate_pct", "Success [%]", True),
        ("collision_rate_pct", "Collision [%]", False),
        ("safety_violation_steps_mean", "Unsafe steps", False),
        ("path_efficiency_pct_mean", "Path efficiency [%]", True),
        ("duration_s_mean", "Duration [s]", False),
        ("control_effort_mean", "Control effort", False),
    ]
    labels = [row["configuration"] for row in summary_rows]
    colors = ["#2a9d8f", "#e9c46a", "#457b9d", "#f4a261", "#6a4c93"]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, (key, title, _) in zip(axes.flat, specs):
        values = [row[key] for row in summary_rows]
        axis.bar(labels, values, color=colors)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", labelrotation=25)
        for index, value in enumerate(values):
            axis.text(index, value, "{:.1f}".format(value), ha="center", va="bottom", fontsize=8)
    figure.suptitle("Paired dynamic-crowd ablation (mean over matched seeds)")
    figure.tight_layout()
    figure.savefig(output, dpi=190)
    plt.close(figure)


def plot_trajectories(records, config, output):
    figure, axes = plt.subplots(1, len(records), figsize=(4.0 * len(records), 4.2), sharex=True, sharey=True)
    if len(records) == 1:
        axes = [axes]
    static_count = len(config.environment.static_obstacles)
    for axis, (key, record) in zip(axes, records.items()):
        for x, y, radius in config.environment.static_obstacles:
            axis.add_patch(Circle((x, y), radius, color="tab:red", alpha=0.45))
        history = record.obstacle_history
        for obstacle_index in range(static_count, history.shape[1]):
            axis.plot(history[:, obstacle_index, 0], history[:, obstacle_index, 1], color="tab:orange", alpha=0.55)
            axis.scatter(*history[0, obstacle_index], color="tab:orange", s=18)
        axis.plot(record.trajectory[:, 0], record.trajectory[:, 1], color="tab:blue", lw=2.0)
        if len(record.subgoals):
            axis.scatter(record.subgoals[:, 0], record.subgoals[:, 1], marker="x", s=18, color="black", alpha=0.55)
        axis.scatter(*config.environment.start[:2], marker="o", color="tab:blue")
        axis.scatter(*config.environment.goal, marker="*", s=120, color="tab:green")
        axis.set_title(key)
        axis.set_aspect("equal")
        axis.grid(alpha=0.2)
    xmin, xmax, ymin, ymax = config.environment.world_bounds
    axes[0].set(xlim=(xmin, xmax), ylim=(ymin, ymax), ylabel="y [m]")
    for axis in axes:
        axis.set_xlabel("x [m]")
    figure.suptitle("Representative matched-seed trajectories")
    figure.tight_layout()
    figure.savefig(output, dpi=190)
    plt.close(figure)


def plot_full_method(record, config, output):
    dt = config.robot.dt
    time = np.arange(len(record.controls)) * dt
    figure, axes = plt.subplots(1, 4, figsize=(18, 3.9))
    for x, y, radius in config.environment.static_obstacles:
        axes[0].add_patch(Circle((x, y), radius, color="tab:red", alpha=0.45))
    static_count = len(config.environment.static_obstacles)
    for index in range(static_count, record.obstacle_history.shape[1]):
        axes[0].plot(record.obstacle_history[:, index, 0], record.obstacle_history[:, index, 1], color="tab:orange")
    axes[0].plot(record.trajectory[:, 0], record.trajectory[:, 1], color="tab:blue", lw=2)
    axes[0].scatter(*config.environment.goal, marker="*", s=120, color="tab:green")
    axes[0].set(title="A: trajectory and crowd", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    axes[0].grid(alpha=0.2)
    axes[1].plot(time, record.controls[:, 0], label="a")
    axes[1].plot(time, record.controls[:, 1], label=r"$\alpha$")
    axes[1].set(title="Applied controls", xlabel="time [s]", ylabel="input")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    margin_time = np.arange(len(record.safety_margins)) * dt
    axes[2].plot(margin_time, record.safety_margins, color="tab:green", label="true h")
    axes[2].axhline(0.0, color="tab:red", linestyle="--", label="safety boundary")
    axes[2].set(title="Minimum safety margin", xlabel="time [s]", ylabel="h [m]")
    axes[2].legend()
    axes[2].grid(alpha=0.2)
    residual_time = np.arange(len(record.hocbf_values)) * dt
    axes[3].plot(
        residual_time,
        record.hocbf_values,
        color="tab:blue",
        label="current nested residual",
    )
    axes[3].plot(
        residual_time,
        record.predicted_hocbf_residuals,
        color="tab:orange",
        alpha=0.75,
        label="nonlinear predicted minimum",
    )
    axes[3].axhline(0.0, color="tab:red", linestyle="--", linewidth=1)
    axes[3].set(title="HOCBF diagnostics", xlabel="time [s]", ylabel="residual")
    axes[3].legend(fontsize=8)
    axes[3].grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=190)
    plt.close(figure)


def create_animation(record, config, output):
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    xmin, xmax, ymin, ymax = config.environment.world_bounds
    axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    axis.grid(alpha=0.2)
    for x, y, radius in config.environment.static_obstacles:
        axis.add_patch(Circle((x, y), radius, color="tab:red", alpha=0.5))
    dynamic_count = config.dynamic_obstacles.count
    dynamic_circles = [
        Circle((0.0, 0.0), config.dynamic_obstacles.radius, color="tab:orange", alpha=0.8)
        for _ in range(dynamic_count)
    ]
    for patch in dynamic_circles:
        axis.add_patch(patch)
    robot = Circle(tuple(record.trajectory[0, :2]), config.robot.radius, color="tab:blue", alpha=0.85)
    axis.add_patch(robot)
    path, = axis.plot([], [], color="tab:blue", lw=2)
    axis.scatter(*config.environment.goal, marker="*", s=150, color="tab:green")
    title = axis.set_title("")
    static_count = len(config.environment.static_obstacles)

    def update(frame):
        robot.center = tuple(record.trajectory[frame, :2])
        path.set_data(record.trajectory[: frame + 1, 0], record.trajectory[: frame + 1, 1])
        for index, patch in enumerate(dynamic_circles):
            patch.center = tuple(record.obstacle_history[frame, static_count + index])
        title.set_text("A: RL + unified MPC-HOCBF QP, t={:.1f}s".format(frame * config.robot.dt))
        return [robot, path, title, *dynamic_circles]

    writer = PillowWriter(fps=max(5, int(1.0 / config.robot.dt / 2)))
    indices = list(range(0, len(record.trajectory), 2))
    if indices[-1] != len(record.trajectory) - 1:
        indices.append(len(record.trajectory) - 1)
    from matplotlib.animation import FuncAnimation

    animation = FuncAnimation(figure, update, frames=indices, blit=False)
    animation.save(output, writer=writer, dpi=110)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dynamic_crowd.yaml")
    parser.add_argument("--policy", required=True, help="policy trained without CBF (A/B)")
    parser.add_argument("--filter-policy", required=True, help="policy trained with CBF (E)")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-base", type=int, default=4000)
    parser.add_argument("--output-dir", default="results/dynamic_ablation")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(config.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_rows, summaries, representative = [], [], {}
    training_metadata = {}

    for key in ["A", "B", "C", "D", "E"]:
        environment = HierarchicalNavigationEnv(config, ABLATION_MODES[key])
        policy = None
        if environment.mode.use_rl:
            checkpoint = args.filter_policy if key == "E" else args.policy
            policy, metadata = load_agent(checkpoint, environment, config, args.device)
            training_metadata[key] = metadata
        rows = []
        for episode in range(args.episodes):
            seed = args.seed_base + episode
            record = run_episode(environment, policy, seed, deterministic=True)
            row = {"configuration": key, "name": environment.mode.name, **record.metrics}
            rows.append(record.metrics)
            all_rows.append(row)
            if episode == 0:
                representative[key] = record
            print(
                "{} ep={:02d} success={} collision={} min_h={:7.3f} path={:6.2f} time={:5.1f}s".format(
                    key,
                    episode,
                    int(record.metrics["success"]),
                    int(record.metrics["collision"]),
                    record.metrics["minimum_safety_margin_m"],
                    record.metrics["path_length_m"],
                    record.metrics["duration_s"],
                ),
                flush=True,
            )
        summary = {"configuration": key, "name": environment.mode.name, **summarize(rows)}
        summaries.append(summary)

    write_csv(output / "episode_metrics.csv", all_rows)
    write_csv(output / "summary.csv", summaries)
    write_json(
        output / "summary.json",
        {
            "assumptions": {
                "paired_episode_seeds": [args.seed_base + i for i in range(args.episodes)],
                "constant_velocity_mpc_prediction": True,
                "hocbf_obstacle_acceleration_bound_mps2": config.cbf.obstacle_acceleration_bound,
                "unified_qp": True,
                "mpc_horizon": config.mpc.horizon,
                "safety_margin_m": config.cbf.safety_margin,
                "position_noise_std_m": config.dynamic_obstacles.sensing_noise_position,
                "velocity_noise_std_mps": config.dynamic_obstacles.sensing_noise_velocity,
            },
            "summaries": summaries,
            "training_metadata": training_metadata,
        },
    )
    for key, record in representative.items():
        np.savez_compressed(
            output / ("trajectory_{}.npz".format(key)),
            trajectory=record.trajectory,
            obstacle_history=record.obstacle_history,
            controls=record.controls,
            nominal_controls=record.nominal_controls,
            subgoals=record.subgoals,
            safety_margins=record.safety_margins,
            hocbf_values=record.hocbf_values,
            hocbf_slacks=record.hocbf_slacks,
            predicted_hocbf_residuals=record.predicted_hocbf_residuals,
        )
    plot_summary(summaries, output / "ablation_metrics.png")
    plot_trajectories(representative, config, output / "trajectories.png")
    plot_full_method(representative["A"], config, output / "full_method_detail.png")
    create_animation(representative["A"], config, output / "full_method.gif")

    columns = [
        "configuration",
        "success_rate_pct",
        "collision_rate_pct",
        "safety_violation_steps_mean",
        "path_efficiency_pct_mean",
        "duration_s_mean",
        "control_effort_mean",
    ]
    print("\n" + " | ".join(columns))
    print(" | ".join(["---"] * len(columns)))
    for row in summaries:
        print(" | ".join([str(row["configuration"])] + ["{:.3f}".format(row[key]) for key in columns[1:]]))
    print("SAVED {}".format(output), flush=True)


if __name__ == "__main__":
    main()
