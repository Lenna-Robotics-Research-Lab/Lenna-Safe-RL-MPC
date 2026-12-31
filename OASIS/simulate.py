#!/usr/bin/env python3
"""Evaluate one selected hierarchy mode across a configurable scenario suite.

Example:
    python simulate_scenarios.py --mode A --policy checkpoints/sac_unfiltered.pt \
        --episodes 3 --gif all --output-dir results/scenario_suite_A
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np

from safe_rl_mpc.episode_generation import sample_episode_config
from safe_rl_mpc.config import SystemConfig, load_config
from safe_rl_mpc.experiments import EpisodeRecord, run_episode, seed_everything, summarize
from safe_rl_mpc.hierarchy import ABLATION_MODES, HierarchicalNavigationEnv
from safe_rl_mpc.rl.deployment import ResidualSACSubgoalPolicy
from safe_rl_mpc.rl.heuristic import HeuristicSubgoalPolicy
from safe_rl_mpc.rl.sac import SACAgent
from safe_rl_mpc.scenarios import ScenarioDefinition, apply_scenario, load_scenario_suite
from safe_rl_mpc.utils.io import write_csv, write_json

import json


def _checkpoint_observation_size(path: str | Path) -> int:
    """Read only the network input size before constructing the SAC modules."""

    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    return int(checkpoint["observation_size"])


def load_policy(checkpoint, environment, config, device):
    """Load a fixed-size SAC actor and adapt it to the scenario at inference."""

    observation_size = _checkpoint_observation_size(checkpoint)
    agent = SACAgent(observation_size, 2, config.sac, device)
    metadata = agent.load(checkpoint)
    agent.actor.eval()
    # This reproduces the deployment policy used in the A/B ablation.  The
    # heuristic sees all scenario obstacles; only the learned residual is
    # resized to the checkpoint's fixed number of slots.
    # prior = HeuristicSubgoalPolicy(environment.plant.obstacle_count)
    prior = HeuristicSubgoalPolicy(
        environment.config.environment.policy_obstacle_capacity
    )
    policy = ResidualSACSubgoalPolicy(
        agent, prior, config.sac.deployment_residual_weight
    )
    return policy, metadata, observation_size


def _scenario_facts(config: SystemConfig) -> Dict[str, object]:
    return {
        "static_obstacles": len(config.environment.static_obstacles),
        "dynamic_obstacles": config.dynamic_obstacles.count,
        "total_obstacles": len(config.environment.static_obstacles)
        + config.dynamic_obstacles.count,
        "dynamic_speed_mps": config.dynamic_obstacles.speed,
        "behavior": config.dynamic_obstacles.behavior,
        "motion_uncertainty": config.dynamic_obstacles.motion_uncertainty,
        "position_noise_m": config.dynamic_obstacles.sensing_noise_position,
        "velocity_noise_mps": config.dynamic_obstacles.sensing_noise_velocity,
    }


def plot_metrics(summary_rows: List[Dict[str, object]], output: Path) -> None:
    labels = [str(row["scenario"]).replace("_", "\n") for row in summary_rows]
    specifications = [
        ("success_rate_pct", "Success [%]", "tab:green", 0.0),
        ("collision_rate_pct", "Collision [%]", "tab:red", 0.0),
        ("minimum_safety_margin_m_mean", "Minimum safety margin [m]", "tab:blue", 0.0),
        ("duration_s_mean", "Duration [s]", "tab:purple", 0.0),
        ("path_efficiency_pct_mean", "Path efficiency [%]", "tab:orange", 0.0),
        ("p95_mpc_ms_mean", "Mean episode p95 QP time [ms]", "tab:cyan", 100.0),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    for axis, (key, title, color, reference) in zip(axes.flat, specifications):
        values = [float(row[key]) for row in summary_rows]
        axis.bar(labels, values, color=color, alpha=0.82)
        axis.axhline(reference, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.22)
        axis.tick_params(axis="x", labelrotation=0, labelsize=8)
        for index, value in enumerate(values):
            axis.text(index, value, "{:.2f}".format(value), ha="center", va="bottom", fontsize=7)
    figure.suptitle("Selected controller across scenario suite")
    figure.tight_layout()
    figure.savefig(output, dpi=190)
    plt.close(figure)


def _draw_scenario(axis, config: SystemConfig, record: EpisodeRecord, title: str) -> None:
    safety_margin = config.cbf.safety_margin
    for x, y, radius in config.environment.static_obstacles:
        axis.add_patch(Circle((x, y), radius, color="tab:red", alpha=0.48))
        axis.add_patch(
            Circle(
                (x, y),
                radius + config.robot.radius + safety_margin,
                fill=False,
                edgecolor="tab:red",
                linestyle=":",
                linewidth=0.8,
                alpha=0.45,
            )
        )
    static_count = len(config.environment.static_obstacles)
    for index in range(static_count, record.obstacle_history.shape[1]):
        axis.plot(
            record.obstacle_history[:, index, 0],
            record.obstacle_history[:, index, 1],
            color="tab:orange",
            alpha=0.55,
            linewidth=1.0,
        )
    axis.plot(record.trajectory[:, 0], record.trajectory[:, 1], color="tab:blue", linewidth=2.1)
    if len(record.subgoals):
        axis.scatter(
            record.subgoals[:, 0], record.subgoals[:, 1],
            marker="x", s=20, color="black", alpha=0.50,
        )
    axis.scatter(*config.environment.start[:2], color="tab:blue", s=28)
    axis.scatter(*config.environment.goal, marker="*", color="tab:green", s=130)
    xmin, xmax, ymin, ymax = config.environment.world_bounds
    axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    status = "success" if record.metrics["success"] else "collision" if record.metrics["collision"] else "timeout"
    axis.set_title("{}\n{}; min h={:.3f} m".format(title, status, record.metrics["minimum_safety_margin_m"]))
    axis.grid(alpha=0.2)


def plot_trajectories(
    representatives: Dict[str, Tuple[EpisodeRecord, SystemConfig]], output: Path
) -> None:
    count = len(representatives)
    columns = min(3, count)
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.4 * rows), squeeze=False)
    for axis, (identifier, (record, config)) in zip(axes.flat, representatives.items()):
        _draw_scenario(axis, config, record, identifier.replace("_", " "))
    for axis in list(axes.flat)[count:]:
        axis.set_visible(False)
    figure.suptitle("Representative mode trajectories (first seed per scenario)")
    figure.tight_layout()
    figure.savefig(output, dpi=190)
    plt.close(figure)


def create_animation(
    identifier: str,
    mode: str,
    record: EpisodeRecord,
    config: SystemConfig,
    output: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7.8, 5.1))
    xmin, xmax, ymin, ymax = config.environment.world_bounds
    axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    axis.grid(alpha=0.2)
    for x, y, radius in config.environment.static_obstacles:
        axis.add_patch(Circle((x, y), radius, color="tab:red", alpha=0.55))
    dynamic_circles = [
        Circle((0.0, 0.0), config.dynamic_obstacles.radius, color="tab:orange", alpha=0.82)
        for _ in range(config.dynamic_obstacles.count)
    ]
    for patch in dynamic_circles:
        axis.add_patch(patch)
    robot = Circle(tuple(record.trajectory[0, :2]), config.robot.radius, color="tab:blue", alpha=0.88)
    safety_ring = Circle(
        tuple(record.trajectory[0, :2]),
        config.robot.radius + config.cbf.safety_margin,
        fill=False,
        edgecolor="tab:blue",
        linestyle="--",
        linewidth=1.0,
    )
    axis.add_patch(safety_ring)
    axis.add_patch(robot)
    path, = axis.plot([], [], color="tab:blue", linewidth=2.0)
    subgoals = axis.scatter([], [], marker="x", s=22, color="black", alpha=0.5)
    axis.scatter(*config.environment.goal, marker="*", s=155, color="tab:green")
    title = axis.set_title("")
    static_count = len(config.environment.static_obstacles)
    subgoal_hold = config.environment.subgoal_hold_steps

    def update(frame):
        robot.center = tuple(record.trajectory[frame, :2])
        safety_ring.center = robot.center
        path.set_data(record.trajectory[: frame + 1, 0], record.trajectory[: frame + 1, 1])
        available_subgoals = min(len(record.subgoals), frame // subgoal_hold + 1)
        subgoals.set_offsets(record.subgoals[:available_subgoals] if available_subgoals else np.empty((0, 2)))
        for index, patch in enumerate(dynamic_circles):
            patch.center = tuple(record.obstacle_history[frame, static_count + index])
        margin_index = min(frame, len(record.safety_margins) - 1)
        title.set_text(
            "{} / mode {}, t={:.1f}s, min h={:.3f}m".format(
                identifier.replace("_", " "), mode, frame * config.robot.dt,
                record.safety_margins[margin_index],
            )
        )
        return [robot, safety_ring, path, subgoals, title, *dynamic_circles]

    indices = list(range(0, len(record.trajectory), 2))
    if indices[-1] != len(record.trajectory) - 1:
        indices.append(len(record.trajectory) - 1)
    animation = FuncAnimation(figure, update, frames=indices, blit=False)
    animation.save(output, writer=PillowWriter(fps=5), dpi=105)
    plt.close(figure)


def save_record(path: Path, record: EpisodeRecord) -> None:
    np.savez_compressed(
        path,
        trajectory=record.trajectory,
        obstacle_history=record.obstacle_history,
        controls=record.controls,
        nominal_controls=record.nominal_controls,
        subgoals=record.subgoals,
        safety_margins=record.safety_margins,
        hocbf_values=record.hocbf_values,
        hocbf_slacks=record.hocbf_slacks,
        predicted_hocbf_residuals=record.predicted_hocbf_residuals,
        control_diagnostics_json=np.asarray(
            [
                json.dumps(item, allow_nan=False)
                for item in record.control_diagnostics
            ],
            dtype=np.str_,
        ),
    )


def _select_scenarios(
    definitions: Iterable[ScenarioDefinition], requested: str
) -> List[ScenarioDefinition]:
    definitions = list(definitions)
    if requested.strip().lower() == "all":
        return definitions
    identifiers = [item.strip() for item in requested.split(",") if item.strip()]
    lookup = {item.identifier: item for item in definitions}
    missing = [item for item in identifiers if item not in lookup]
    if missing:
        raise KeyError("Unknown scenarios: {}".format(", ".join(missing)))
    return [lookup[item] for item in identifiers]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/predictive_oasis.yaml")
    parser.add_argument("--suite", default="configs/predictive_scenarios.yaml")
    parser.add_argument("--mode", choices=sorted(ABLATION_MODES), default="E")
    parser.add_argument("--policy", help="SAC checkpoint override; required for B; A/E default to current general/dense OASIS")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed-base", type=int, default=9000)
    parser.add_argument("--scenarios", default="all", help="all or comma-separated scenario ids")
    parser.add_argument("--gif", choices=("all", "first", "none"), default="all")
    parser.add_argument("--output-dir", default="results/scenario_suite_A")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    mode = ABLATION_MODES[args.mode]
    if mode.use_rl and not args.policy and args.mode == "B":
        parser.error("--policy is required for mode B")

    base_config = load_config(args.config)
    definitions = _select_scenarios(load_scenario_suite(args.suite), args.scenarios)
    seed_everything(base_config.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    episode_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    representatives: Dict[str, Tuple[EpisodeRecord, SystemConfig]] = {}
    all_episodes: Dict[str, List[Tuple[EpisodeRecord, SystemConfig]]] = {}  # Store all episodes for GIFs
    scenario_documents: Dict[str, object] = {}
    checkpoint_metadata: Dict[str, object] = {}
    policy_observation_size = None

    for scenario_index, definition in enumerate(definitions):
        config = apply_scenario(base_config, definition)
        selected_policy = args.policy
        if mode.use_rl and selected_policy is None:
            # Current general policy plus the separately trained Dense-8 specialist.
            dense = definition.identifier in ("dense8", "dense_mixed")
            profile = "dense" if dense else "general"
            selected_policy = Path(__file__).resolve().parent / "checkpoints" / "predictive_best" / f"OASIS_{profile}.pt"
            config.environment.policy_obstacle_capacity = 18 if dense else 12
            config.environment.optimization_feedback = True
        randomized = definition.identifier in ("nominal_mixed", "dense8")
        if randomized:
            config.environment.start = (0., 0., 0., 0., 0.)
            config.environment.goal = (6., -1.)
        episode_configs = []
        policy = None
        rows = []
        episode_records = []  # Store all episode records for this scenario
        
        for episode in range(args.episodes):
            seed = args.seed_base + definition.seed_offset + episode
            current = config
            if randomized:
                current, _ = sample_episode_config(
                    config, seed, definition.identifier, fixed_layout_spec=True
                )
                episode_configs.append(current.to_dict())
            environment = HierarchicalNavigationEnv(current, mode)
            if mode.use_rl and policy is None:
                policy, checkpoint_metadata, policy_observation_size = load_policy(
                    selected_policy, environment, current, args.device
                )
            facts = _scenario_facts(current)
            record = run_episode(environment, policy, seed, deterministic=True)
            row = {
                "scenario": definition.identifier,
                "description": definition.description,
                "mode": args.mode,
                **facts,
                **record.metrics,
            }
            rows.append(record.metrics)
            episode_rows.append(row)
            
            # Save all episodes
            save_record(output / ("trajectory_{}_ep{:02d}.npz".format(definition.identifier, episode)), record)
            
            # Store all episodes for potential GIF generation
            episode_records.append((record, current))
            
            # Keep the first episode as representative for trajectory plotting
            if episode == 0:
                representatives[definition.identifier] = (record, current)
                
            print(
                "{} ep={:02d} seed={} success={} collision={} min_h={:7.3f} "
                "path={:6.2f} time={:5.1f}s qp95={:6.1f}ms".format(
                    definition.identifier,
                    episode,
                    seed,
                    int(record.metrics["success"]),
                    int(record.metrics["collision"]),
                    record.metrics["minimum_safety_margin_m"],
                    record.metrics["path_length_m"],
                    record.metrics["duration_s"],
                    record.metrics["p95_mpc_ms"],
                ),
                flush=True,
            )
        
        # Store all episodes for this scenario
        all_episodes[definition.identifier] = episode_records
        
        summary_rows.append(
            {
                "scenario": definition.identifier,
                "description": definition.description,
                "mode": args.mode,
                **facts,
                **summarize(rows),
            }
        )
        scenario_documents[definition.identifier] = {
            "policy_checkpoint": str(selected_policy) if mode.use_rl else None,
            "policy_observation_size": policy_observation_size if mode.use_rl else None,
            "checkpoint_metadata": checkpoint_metadata if mode.use_rl else {},
            "description": definition.description,
            "seed_offset": definition.seed_offset,
            "effective_config": episode_records[0][1].to_dict(),
            "episode_configs": episode_configs,
        }

    write_csv(output / "episode_metrics.csv", episode_rows)
    write_csv(output / "summary.csv", summary_rows)
    write_json(
        output / "summary.json",
        {
            "mode": args.mode,
            "mode_name": mode.name,
            "episodes_per_scenario": args.episodes,
            "seed_base": args.seed_base,
            "policy_checkpoint": str(args.policy) if args.policy else ("scenario-specific; see scenarios" if mode.use_rl else None),
            "policy_observation_size": policy_observation_size,
            "policy_obstacle_slots": (
                (policy_observation_size - 4) // 7 if policy_observation_size is not None else None
            ),
            "checkpoint_metadata": checkpoint_metadata,
            "scenario_definitions": scenario_documents,
            "summaries": summary_rows,
            "observation_adapter": (
                "nearest trained number of slots; far-away padding when fewer"
                if mode.use_rl else "not applicable"
            ),
        },
    )
    plot_metrics(summary_rows, output / "scenario_metrics.png")
    plot_trajectories(representatives, output / "scenario_trajectories.png")
    
    # Generate GIFs for all episodes if requested
    if args.gif != "none":
        for scenario_id, episode_records in all_episodes.items():
            for episode_idx, (record, config) in enumerate(episode_records):
                if args.gif == "first" and episode_idx > 0:
                    break  # Only generate GIF for first episode of each scenario
                create_animation(
                    scenario_id, args.mode, record, config,
                    output / ("{}_ep{:02d}.gif".format(scenario_id, episode_idx)),
                )

    print("\nscenario | obstacles | success[%] | collision[%] | min_h[m] | duration[s] | qp95[ms]")
    print("--- | ---: | ---: | ---: | ---: | ---: | ---:")
    for row in summary_rows:
        print(
            "{} | {} | {:.1f} | {:.1f} | {:.3f} | {:.2f} | {:.1f}".format(
                row["scenario"], row["total_obstacles"], row["success_rate_pct"],
                row["collision_rate_pct"], row["minimum_safety_margin_m_mean"],
                row["duration_s_mean"], row["p95_mpc_ms_mean"],
            )
        )
    print("SAVED {}".format(output), flush=True)


if __name__ == "__main__":
    main()