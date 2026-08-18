#!/usr/bin/env python3
"""Evaluate a trained SAC policy or the deterministic heuristic baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np

from safe_rl_mpc.config import load_config
from safe_rl_mpc.hierarchy import HierarchicalNavigationEnv
from safe_rl_mpc.rl.heuristic import HeuristicSubgoalPolicy
from safe_rl_mpc.utils.plotting import plot_evaluation
from safe_rl_mpc.utils.reproducibility import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="runs/default/checkpoints/final.pt")
    parser.add_argument("--policy", choices=["sac", "heuristic"], default="sac")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output", default="runs/evaluation")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mpc-backend", choices=["auto", "casadi", "scipy"], default=None)
    parser.add_argument("--render", action="store_true", help="Show a real-time Matplotlib GUI.")
    parser.add_argument("--randomize", action="store_true", help="Perturb the initial lateral pose and heading.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.render:
        matplotlib.use("Agg")
    config = load_config(args.config)
    if args.mpc_backend is not None:
        config.mpc.backend = args.mpc_backend
    seed_everything(config.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = HierarchicalNavigationEnv(config)

    if args.policy == "sac":
        checkpoint = Path(args.checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(
                "Checkpoint {} does not exist. Run train.py first or pass --policy heuristic.".format(
                    checkpoint
                )
            )
        from safe_rl_mpc.rl.sac import SACAgent

        policy = SACAgent(env.observation_size, env.action_size, config.sac, device=args.device)
        policy.load(checkpoint)
        act = lambda observation: policy.act(observation, deterministic=True)
    else:
        policy = HeuristicSubgoalPolicy(len(env.plant.obstacles))
        act = policy.act

    axis = None
    if args.render:
        import matplotlib.pyplot as plt

        plt.ion()
        _, axis = plt.subplots(figsize=(8, 5))

    rows: List[Dict[str, float]] = []
    for episode in range(1, args.episodes + 1):
        observation, _ = env.reset(
            seed=config.seed + 10_000 + episode, randomize=args.randomize
        )
        total_reward = 0.0
        terminated = truncated = False
        info: Dict[str, float] = {}
        while not (terminated or truncated):
            action = act(observation)
            observation, reward, terminated, truncated, info = env.step(
                action, render=args.render, render_axis=axis
            )
            total_reward += reward
        row = {
            "episode": float(episode),
            "reward": float(total_reward),
            "success": float(info.get("success", 0.0)),
            "collisions": float(env.plant.collision_count),
            "minimum_safety_margin": float(np.min(env.plant.safety_margins)),
            "control_steps": float(env.plant.control_steps),
            "cbf_interventions": float(env.cbf_interventions),
            "cbf_failures": float(env.cbf_failures),
            "mpc_failures": float(env.mpc_failures),
            "mean_mpc_solve_ms": 1000.0 * float(np.mean(env.mpc_solve_times)),
            "mean_cbf_solve_ms": 1000.0 * float(np.mean(env.cbf_solve_times)),
        }
        rows.append(row)
        print(
            "evaluation episode={} reward={:.2f} success={} collisions={} min_h={:.3f}".format(
                episode, total_reward, int(row["success"]), int(row["collisions"]), row["minimum_safety_margin"]
            ),
            flush=True,
        )

    with (output_dir / "evaluation_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "policy": args.policy,
        "episodes": len(rows),
        "average_reward": float(np.mean([row["reward"] for row in rows])),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "safety_violations": int(sum(row["collisions"] for row in rows)),
        "minimum_safety_margin": float(min(row["minimum_safety_margin"] for row in rows)),
        "mean_mpc_solve_ms": float(np.mean([row["mean_mpc_solve_ms"] for row in rows])),
        "mean_cbf_solve_ms": float(np.mean([row["mean_cbf_solve_ms"] for row in rows])),
    }
    with (output_dir / "evaluation_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    plot_evaluation(
        output_dir,
        np.asarray(env.plant.trajectory),
        np.asarray(env.subgoals),
        env.plant.obstacles,
        config.robot.radius,
        config.cbf.safety_margin,
        env.plant.goal,
        np.asarray(env.nominal_controls),
        np.asarray(env.filtered_controls),
        np.asarray(env.cbf_min_values),
        config.robot.dt,
    )
    print(json.dumps(summary, indent=2), flush=True)
    if summary["safety_violations"] != 0:
        raise SystemExit("Safety verification failed: a collision occurred.")


if __name__ == "__main__":
    main()
