#!/usr/bin/env python3
"""Train the SAC subgoal recommender inside the MPC-CBF closed loop."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from safe_rl_mpc.config import load_config
from safe_rl_mpc.hierarchy import HierarchicalNavigationEnv
from safe_rl_mpc.rl.heuristic import HeuristicSubgoalPolicy
from safe_rl_mpc.rl.replay_buffer import ReplayBuffer
from safe_rl_mpc.rl.sac import SACAgent
from safe_rl_mpc.utils.plotting import plot_training
from safe_rl_mpc.utils.reproducibility import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default="runs/default")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mpc-backend", choices=["auto", "casadi", "scipy"], default=None)
    parser.add_argument("--no-bc", action="store_true", help="Disable heuristic actor warm start.")
    parser.add_argument("--randomize", action="store_true", help="Randomize the reset pose slightly.")
    parser.add_argument("--smoke", action="store_true", help="Run a short CI/dependency smoke training.")
    return parser.parse_args()


def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config.seed = args.seed
    if args.mpc_backend is not None:
        config.mpc.backend = args.mpc_backend
    episodes = args.episodes
    if args.smoke:
        episodes = min(episodes, 3)
        config.mpc.horizon = max(10, min(config.mpc.horizon, 10))
        config.environment.max_control_steps = min(config.environment.max_control_steps, 120)
        config.sac.warmup_steps = 0
        config.sac.batch_size = min(config.sac.batch_size, 32)
        config.sac.behavior_cloning_steps = min(config.sac.behavior_cloning_steps, 80)
        config.sac.demonstration_episodes = min(config.sac.demonstration_episodes, 2)
        config.sac.online_imitation_steps = min(config.sac.online_imitation_steps, 80)

    output_dir = Path(args.output)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config.to_dict(), stream, sort_keys=False)

    seed_everything(config.seed)
    rng = np.random.default_rng(config.seed)
    env = HierarchicalNavigationEnv(config)
    agent = SACAgent(env.observation_size, env.action_size, config.sac, device=args.device)
    replay = ReplayBuffer(
        env.observation_size,
        env.action_size,
        config.sac.replay_capacity,
        config.seed,
    )

    heuristic = HeuristicSubgoalPolicy(len(env.plant.obstacles))
    if not args.no_bc and config.sac.behavior_cloning_steps > 0:
        demonstrations = max(2048, 4 * config.sac.batch_size)
        demo_observations, demo_actions = heuristic.synthetic_dataset(
            demonstrations, env.observation_size, rng
        )
        bc_loss = agent.behavior_clone(
            demo_observations,
            demo_actions,
            config.sac.behavior_cloning_steps,
            batch_size=config.sac.batch_size,
            seed=config.seed,
        )
        print("Behavior-cloning warm start: loss={:.6f}".format(bc_loss), flush=True)

    metrics: List[Dict[str, float]] = []
    demonstration_observations: List[np.ndarray] = []
    demonstration_actions: List[np.ndarray] = []
    total_steps = 0
    latest_losses = {"actor_loss": float("nan"), "critic_loss": float("nan"), "alpha": 1.0}
    for episode in range(1, episodes + 1):
        observation, _ = env.reset(seed=config.seed + episode, randomize=args.randomize)
        episode_reward = 0.0
        terminated = truncated = False
        last_info: Dict[str, float] = {}
        while not (terminated or truncated):
            using_demonstration = (
                not args.no_bc and episode <= config.sac.demonstration_episodes
            )
            if using_demonstration:
                action = heuristic.act(observation)
                demonstration_observations.append(observation.copy())
                demonstration_actions.append(action.copy())
            elif total_steps < config.sac.warmup_steps:
                action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                action = agent.act(observation, deterministic=False)
            next_observation, reward, terminated, truncated, last_info = env.step(action)
            replay.add(observation, action, reward, next_observation, terminated)
            observation = next_observation
            episode_reward += reward
            total_steps += 1
            if len(replay) >= config.sac.batch_size:
                for _ in range(config.sac.updates_per_step):
                    decay = max(
                        0.0,
                        1.0 - total_steps / max(1, config.sac.imitation_decay_steps),
                    )
                    latest_losses = agent.update(
                        replay,
                        config.sac.batch_size,
                        np.asarray(demonstration_observations)
                        if demonstration_observations
                        else None,
                        np.asarray(demonstration_actions)
                        if demonstration_actions
                        else None,
                        imitation_weight=config.sac.imitation_weight * decay,
                    )

        if using_demonstration and demonstration_observations:
            imitation_loss = agent.behavior_clone(
                np.asarray(demonstration_observations),
                np.asarray(demonstration_actions),
                config.sac.online_imitation_steps,
                batch_size=min(config.sac.batch_size, len(demonstration_observations)),
                seed=config.seed + episode,
            )
            latest_losses["imitation_loss"] = imitation_loss
        elif demonstration_observations and total_steps <= config.sac.imitation_decay_steps:
            # A short DAgger-style refresh prevents early, high-variance critic
            # updates from immediately erasing the demonstrated safe behavior.
            imitation_loss = agent.behavior_clone(
                np.asarray(demonstration_observations),
                np.asarray(demonstration_actions),
                max(10, config.sac.online_imitation_steps // 3),
                batch_size=min(config.sac.batch_size, len(demonstration_observations)),
                seed=config.seed + episode,
            )
            latest_losses["imitation_loss"] = imitation_loss

        row = {
            "episode": float(episode),
            "reward": float(episode_reward),
            "success": float(last_info.get("success", 0.0)),
            "collisions": float(env.plant.collision_count),
            "minimum_safety_margin": float(np.min(env.plant.safety_margins)),
            "control_steps": float(env.plant.control_steps),
            "cbf_interventions": float(env.cbf_interventions),
            "cbf_failures": float(env.cbf_failures),
            "mpc_failures": float(env.mpc_failures),
            "mean_mpc_solve_ms": 1000.0 * float(np.mean(env.mpc_solve_times)),
            "mean_cbf_solve_ms": 1000.0 * float(np.mean(env.cbf_solve_times)),
            "demonstration_episode": float(using_demonstration),
            **latest_losses,
        }
        metrics.append(row)
        print(
            "episode={:04d} reward={:8.2f} success={} collisions={} min_h={:7.3f} "
            "cbf_edits={} mpc_ms={:6.1f}".format(
                episode,
                episode_reward,
                int(row["success"]),
                int(row["collisions"]),
                row["minimum_safety_margin"],
                int(row["cbf_interventions"]),
                row["mean_mpc_solve_ms"],
            ),
            flush=True,
        )
        if episode % 25 == 0:
            agent.save(checkpoint_dir / "episode_{:04d}.pt".format(episode), metadata=row)
            write_csv(output_dir / "training_metrics.csv", metrics)

    agent.save(checkpoint_dir / "final.pt", metadata=metrics[-1] if metrics else {})
    write_csv(output_dir / "training_metrics.csv", metrics)
    plot_training(metrics, output_dir / "training_curve.png")
    tail = metrics[-min(20, len(metrics)) :]
    summary = {
        "episodes": len(metrics),
        "average_reward_last_20": float(np.mean([row["reward"] for row in tail])),
        "success_rate_last_20": float(np.mean([row["success"] for row in tail])),
        "total_collisions": int(sum(row["collisions"] for row in metrics)),
        "minimum_safety_margin": float(min(row["minimum_safety_margin"] for row in metrics)),
        "total_high_level_steps": total_steps,
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
