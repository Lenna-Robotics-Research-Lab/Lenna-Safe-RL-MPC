#!/usr/bin/env python3
"""Train a SAC subgoal policy, optionally with the HOCBF active in the loop."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import json
from copy import deepcopy

from safe_rl_mpc.episode_generation import (
    GENERATOR_VERSION,
    scheduled_episode_config,
)

from safe_rl_mpc.config import load_config
from safe_rl_mpc.experiments import seed_everything
from safe_rl_mpc.hierarchy import ABLATION_MODES, HierarchicalNavigationEnv
from safe_rl_mpc.rl.heuristic import HeuristicSubgoalPolicy
from safe_rl_mpc.rl.replay_buffer import ReplayBuffer
from safe_rl_mpc.rl.sac import SACAgent
from safe_rl_mpc.utils.io import write_csv, write_json

import shutil
from time import time_ns

from safe_rl_mpc.training_checkpoint import (
    save_training_checkpoint,
    load_training_checkpoint,
)


def collect_demonstrations(make_episode, heuristic, replay, episode_count):
    observations, actions = [], []
    rows = []
    for episode in range(episode_count):
        # observation, _ = environment.reset(seed=seed + episode, randomize=True)
        environment, observation, scene_info = make_episode(
            "demonstration", episode
        )
        total_reward = 0.0
        reward_components = dict.fromkeys(("navigation_reward", "qp_failure_penalty", "emergency_stop_penalty", "optimization_penalty"), 0.0)
        done = False
        while not done:
            action = heuristic.act(observation)
            next_observation, reward, terminated, truncated, info = environment.step(action)
            # replay.add(observation, action, reward, next_observation, terminated or truncated)
            replay.add(
                observation,
                action,
                reward,
                next_observation,
                terminated,
            )
            observations.append(observation.copy())
            actions.append(action.copy())
            observation = next_observation
            total_reward += reward
            for key in reward_components:
                reward_components[key] += info[key]
            done = bool(terminated or truncated)
        rows.append(
            {
                **scene_info,
                "phase": "demonstration",
                "episode": episode,
                "reward": total_reward,
                **reward_components,
                "success": info["success"],
                "collision": info["collision"],
                "minimum_safety_margin_m": min(environment.plant.safety_margins),
                "path_length_m": environment.plant.path_length(),
                "updates": 0,
                        "mpc_failures": environment.mpc_failures,
                "qp_solves": len(environment.mpc_times),
                "qp_failure_rate_pct": (
                    100.0 * environment.mpc_failures
                    / max(len(environment.mpc_times), 1)
                ),
            }
        )
        print(
            "DEMO {:02d} reward={:8.2f} success={} collision={} min_h={:7.3f}".format(
                episode,
                total_reward,
                int(info["success"]),
                int(info["collision"]),
                min(environment.plant.safety_margins),
            ),
            flush=True,
        )
    return np.asarray(observations), np.asarray(actions), rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dynamic_crowd.yaml")
    parser.add_argument("--episodes", type=int, default=10, help="online SAC episodes")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--with-cbf", action="store_true", help="activate CBF during data collection")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--random-scenes",
        action="store_true",
        help="Generate a new seeded scene for each episode",
    )
    parser.add_argument(
        "--scene-seed",
        type=int,
        default=None,
        help="Root seed for scene generation; defaults to --seed",
    )
    parser.add_argument(
        "--demo-episodes",
        type=int,
        default=None,
        help="Override the number of demonstration episodes",
    )
    parser.add_argument(
        "--optimization-feedback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override feedback with --optimization-feedback "
             "or --no-optimization-feedback",
    )
    
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Save resumable state every N completed online episodes",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the training checkpoint associated with --output",
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="Save and exit after this many total online episodes; "
             "used to test resuming",
    )
    
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")
    if args.stop_after is not None:
        if not 1 <= args.stop_after <= args.episodes:
            raise ValueError("--stop-after must be between 1 and --episodes")

    config = load_config(args.config)
    seed = config.seed if args.seed is None else args.seed
    scene_root = seed if args.scene_seed is None else args.scene_seed

    if seed < 0 or scene_root < 0:
        raise ValueError("Seeds must be non-negative")
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1")

    config.seed = seed

    if args.optimization_feedback is not None:
        config.environment.optimization_feedback = (
            args.optimization_feedback
        )

    if args.demo_episodes is not None:
        config.sac.demonstration_episodes = args.demo_episodes

    if config.sac.demonstration_episodes < 1:
        raise ValueError("At least one demonstration episode is required")

    seed_everything(seed)
    mode = ABLATION_MODES["E"] if args.with_cbf else ABLATION_MODES["B"]

    capacity = config.environment.policy_obstacle_capacity
    observation_size = (
        4 + 7 * capacity
        + 26 * int(config.environment.optimization_feedback)
    )

    heuristic = HeuristicSubgoalPolicy(capacity)
    agent = SACAgent(observation_size, 2, config.sac, args.device)
    replay = ReplayBuffer(
        observation_size, 2, config.sac.replay_capacity, seed
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output.with_suffix(".scenes.jsonl")
    training_path = output.with_name(
        output.stem + "_training.pt"
    )

    # Canonical string allows strict comparison despite tuples/lists.
    signature = json.dumps(
        {
            "config": config.to_dict(),
            "seed": seed,
            "scene_root": scene_root,
            "random_scenes": args.random_scenes,
            "with_cbf": args.with_cbf,
            "episodes": args.episodes,
            "generator_version": GENERATOR_VERSION,
            "observation_format": "padded_obstacles_action_history5_v1",
        },
        sort_keys=True,
    )

    restored = None

    if args.resume:
        if output.exists():
            raise FileExistsError(
                "The final model already exists. "
                "Check whether this run has already completed."
            )
        if not training_path.exists():
            raise FileNotFoundError(training_path)

        restored = load_training_checkpoint(
            training_path, agent, replay, signature
        )

        # Preserve the interrupted attempt's manifest before rolling back
        # to the checkpoint's completed episode boundary.
        if manifest_path.exists():
            backup = manifest_path.with_name(
                manifest_path.name + f".before_resume_{time_ns()}"
            )
            shutil.copy2(manifest_path, backup)

        manifest_path.write_text(
            restored["manifest_text"],
            encoding="utf-8",
        )
    else:
        if (
            output.exists()
            or manifest_path.exists()
            or training_path.exists()
        ):
            raise FileExistsError(
                "Run files already exist. Use --resume for a saved "
                "training checkpoint, or choose a new output filename."
            )
        manifest_path.touch(exist_ok=False)

    previous_wall_time = (
        float(restored["wall_time_s"]) if restored else 0.0
    )
    started = perf_counter()

    # output = Path(args.output)
    # output.parent.mkdir(parents=True, exist_ok=True)
    # manifest_path = output.with_suffix(".scenes.jsonl")

    # # Require a new output name so records from different runs cannot mix.
    # if output.exists() or manifest_path.exists():
    #     raise FileExistsError(
    #         f"Output or scene manifest already exists for {output}. "
    #         "Choose a new output filename."
    #     )

    # manifest_path.touch(exist_ok=False)
    # started = perf_counter()

    def make_episode(phase, episode):
        if args.random_scenes:
            episode_config, scene_info = scheduled_episode_config(
                config, scene_root, phase, episode
            )
            episode_seed = scene_info["scene_seed"]
        else:
            # Retain the original scene-generation option.
            episode_config = deepcopy(config)
            offset = 100 if phase == "demonstration" else 1000
            episode_seed = seed + offset + episode

            scene_info = {
                "generator_version": "legacy",
                "scene_seed": int(episode_seed),
                "family": "configured",
                "static_count": len(
                    episode_config.environment.static_obstacles
                ),
                "dynamic_count": episode_config.dynamic_obstacles.count,
            }

        environment = HierarchicalNavigationEnv(episode_config, mode)
        observation, _ = environment.reset(
            seed=episode_seed,
            randomize=True,
        )

        if observation.shape != (observation_size,):
            raise ValueError(
                f"Unexpected observation shape: {observation.shape}"
            )

        # Save before running the episode, including its exact trajectories.
        record = {
            "phase": phase,
            "episode": int(episode),
            "scene": scene_info,
            "config": episode_config.to_dict(),
        }
        with manifest_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

        print(
            f"SCENE phase={phase} episode={episode} "
            f"family={scene_info['family']} "
            f"static={scene_info['static_count']} "
            f"dynamic={scene_info['dynamic_count']} "
            f"seed={episode_seed}",
            flush=True,
        )

        return environment, observation, scene_info

    # demo_observations, demo_actions, logs = collect_demonstrations(
    #     make_episode,
    #     heuristic,
    #     replay,
    #     config.sac.demonstration_episodes,
    # )
    
    # # config = load_config(args.config)
    # # seed = config.seed if args.seed is None else args.seed
    # # seed_everything(seed)
    # # mode = ABLATION_MODES["E"] if args.with_cbf else ABLATION_MODES["B"]
    # # environment = HierarchicalNavigationEnv(config, mode)
    # # # heuristic = HeuristicSubgoalPolicy(environment.plant.obstacle_count)
    # # heuristic = HeuristicSubgoalPolicy(
    # #     environment.config.environment.policy_obstacle_capacity
    # # )
    # # agent = SACAgent(environment.observation_size, 2, config.sac, args.device)
    # # replay = ReplayBuffer(
    # #     environment.observation_size, 2, config.sac.replay_capacity, seed
    # # )
    # # output = Path(args.output)
    # # output.parent.mkdir(parents=True, exist_ok=True)
    # # started = perf_counter()

    # # demo_observations, demo_actions, logs = collect_demonstrations(
    # #     environment,
    # #     heuristic,
    # #     replay,
    # #     config.sac.demonstration_episodes,
    # #     seed + 100,
    # # )
    # # synthetic_obs, synthetic_actions = heuristic.synthetic_dataset(
    # #     3500, environment.observation_size, np.random.default_rng(seed + 1)
    # # )
    # synthetic_obs, synthetic_actions = heuristic.synthetic_dataset(
    #     3500,
    #     observation_size,
    #     np.random.default_rng(seed + 1),
    # )
    # bc_observations = np.concatenate([synthetic_obs, demo_observations])
    # bc_actions = np.concatenate([synthetic_actions, demo_actions])
    # bc_loss = agent.behavior_clone(
    #     bc_observations,
    #     bc_actions,
    #     config.sac.behavior_cloning_steps,
    #     seed=seed,
    # )
    # print("BC steps={} final_loss={:.6f}".format(config.sac.behavior_cloning_steps, bc_loss))

    # total_updates = 0
    
    if restored is None:
        demo_observations, demo_actions, logs = collect_demonstrations(
            make_episode,
            heuristic,
            replay,
            config.sac.demonstration_episodes,
        )

        synthetic_obs, synthetic_actions = heuristic.synthetic_dataset(
            3500,
            observation_size,
            np.random.default_rng(seed + 1),
        )

        bc_observations = np.concatenate(
            [synthetic_obs, demo_observations]
        )
        bc_actions = np.concatenate(
            [synthetic_actions, demo_actions]
        )

        bc_loss = agent.behavior_clone(
            bc_observations,
            bc_actions,
            config.sac.behavior_cloning_steps,
            seed=seed,
        )
        print(
            f"BC steps={config.sac.behavior_cloning_steps} "
            f"final_loss={bc_loss:.6f}",
            flush=True,
        )

        start_episode = 0
        total_updates = 0
    else:
        demo_observations = restored["demo_observations"]
        demo_actions = restored["demo_actions"]
        synthetic_obs = restored["synthetic_obs"]
        synthetic_actions = restored["synthetic_actions"]
        logs = restored["logs"]
        bc_loss = restored["bc_loss"]
        start_episode = int(restored["next_episode"])
        total_updates = int(restored["total_updates"])

        print(
            f"RESUMED next_episode={start_episode} "
            f"updates={total_updates} replay_size={len(replay)}",
            flush=True,
        )

    def write_metrics_snapshot():
        temporary_csv = output.with_suffix(".csv.tmp")
        write_csv(temporary_csv, logs)
        temporary_csv.replace(output.with_suffix(".csv"))

    def checkpoint(next_episode):
        progress = {
            "next_episode": int(next_episode),
            "total_updates": int(total_updates),
            "demo_observations": demo_observations,
            "demo_actions": demo_actions,
            "synthetic_obs": synthetic_obs,
            "synthetic_actions": synthetic_actions,
            "bc_loss": bc_loss,
            "logs": logs,
            "manifest_text": manifest_path.read_text(encoding="utf-8"),
            "wall_time_s": (
                previous_wall_time + perf_counter() - started
            ),
        }
        save_training_checkpoint(
            training_path, agent, replay, signature, progress
        )
        write_metrics_snapshot()
        print(
            f"CHECKPOINT next_episode={next_episode} "
            f"updates={total_updates} path={training_path}",
            flush=True,
        )

    if restored is None:
        # Protect the demonstrations and behavior-cloned starting policy.
        checkpoint(0)
    else:
        write_metrics_snapshot()

    if args.stop_after is not None and start_episode >= args.stop_after:
        print("Requested stopping point already reached.", flush=True)
        return
    
    # for episode in range(args.episodes):
    for episode in range(start_episode, args.episodes):
        # observation, _ = environment.reset(seed=seed + 1000 + episode, randomize=True)
        environment, observation, scene_info = make_episode(
            "training", episode
        )
        total_reward = 0.0
        reward_components = dict.fromkeys(("navigation_reward", "qp_failure_penalty", "emergency_stop_penalty", "optimization_penalty"), 0.0)
        done = False
        latest_losses = {}
        while not done:
            # A short, decaying curriculum prevents early critic noise from
            # destroying the demonstrator warm start.
            use_teacher = np.random.random() < max(0.05, 0.25 * (1.0 - episode / max(args.episodes, 1)))
            action = heuristic.act(observation) if use_teacher else agent.act(observation)
            next_observation, reward, terminated, truncated, info = environment.step(action)
            # replay.add(observation, action, reward, next_observation, terminated or truncated)
            replay.add(
                observation,
                action,
                reward,
                next_observation,
                terminated,
            )
            observation = next_observation
            total_reward += reward
            for key in reward_components:
                reward_components[key] += info[key]
            done = bool(terminated or truncated)
            if len(replay) >= config.sac.batch_size:
                for _ in range(config.sac.updates_per_step):
                    weight = config.sac.imitation_weight * max(
                        0.05, 1.0 - total_updates / max(config.sac.imitation_decay_steps, 1)
                    )
                    latest_losses = agent.update(
                        replay,
                        config.sac.batch_size,
                        (demo_observations, demo_actions),
                        weight,
                    )
                    total_updates += 1
        row = {
            **scene_info,
            "phase": "online_sac_cbf" if args.with_cbf else "online_sac",
            "episode": episode,
            "reward": total_reward,
            **reward_components,
            "success": info["success"],
            "collision": info["collision"],
            "minimum_safety_margin_m": min(environment.plant.safety_margins),
            "path_length_m": environment.plant.path_length(),
            "updates": total_updates,
                    "mpc_failures": environment.mpc_failures,
            "qp_solves": len(environment.mpc_times),
            "qp_failure_rate_pct": (
                100.0 * environment.mpc_failures
                / max(len(environment.mpc_times), 1)
            ),
        }
        row.update(latest_losses)
        logs.append(row)
        print(
            "TRAIN {:02d} reward={:8.2f} success={} collision={} min_h={:7.3f} updates={}".format(
                episode,
                total_reward,
                int(info["success"]),
                int(info["collision"]),
                min(environment.plant.safety_margins),
                total_updates,
            ),
            flush=True,
        )
        completed = episode + 1
        pause_requested = (
            args.stop_after is not None
            and completed >= args.stop_after
        )

        # Metrics remain available even between model checkpoints.
        write_metrics_snapshot()

        if (
            completed % args.checkpoint_every == 0
            or completed == args.episodes
            or pause_requested
        ):
            checkpoint(completed)

        if pause_requested:
            print(
                f"PAUSED after {completed} online episodes. "
                "Resume with --resume and without --stop-after.",
                flush=True,
            )
            return
    agent.save(
        output.with_name(output.stem + "_before_post_bc" + output.suffix),
        {
            "optimization_feedback": config.environment.optimization_feedback,
            "filter_active_during_training": args.with_cbf,
            "seed": seed,
            "config": config.to_dict(),
            "training_stage": "before_post_bc",
            "random_scenes": args.random_scenes,
            "scene_root": int(scene_root),
            "scene_generator": (
                GENERATOR_VERSION if args.random_scenes else "legacy"
            ),
            "scene_manifest": manifest_path.name,
            "policy_obstacle_capacity": capacity,
        },
    )
    # Re-anchor the stochastic SAC actor to successful on-manifold expert
    # states before deployment.  This is a standard demonstration-regularized
    # SAC pattern and avoids selecting a critic-induced local optimum after a
    # deliberately short research validation run.
    anchored_observations = np.concatenate(
        [synthetic_obs, np.repeat(demo_observations, 12, axis=0)]
    )
    anchored_actions = np.concatenate(
        [synthetic_actions, np.repeat(demo_actions, 12, axis=0)]
    )
    post_bc_steps = max(600, config.sac.behavior_cloning_steps // 2)
    post_bc_loss = agent.behavior_clone(
        anchored_observations,
        anchored_actions,
        post_bc_steps,
        seed=seed + 9,
    )
    print("POST_BC steps={} final_loss={:.6f}".format(post_bc_steps, post_bc_loss))

    metadata = {
        "algorithm": "Soft Actor-Critic with demonstrator warm start",
        "filter_active_during_training": args.with_cbf,
        "seed": seed,
        "demonstration_episodes": config.sac.demonstration_episodes,
        "online_episodes": args.episodes,
        "updates": total_updates,
        "behavior_cloning_final_loss": bc_loss,
        "post_training_behavior_cloning_steps": post_bc_steps,
        "post_training_behavior_cloning_loss": post_bc_loss,
        # "wall_time_s": perf_counter() - started,
        "wall_time_s": previous_wall_time + perf_counter() - started,
        "config": config.to_dict(),
        "optimization_feedback": config.environment.optimization_feedback,
        "optimization_feedback_encoding": {
            "unknown": -1.0,
            "any_qp_failed": 0.0,
            "all_qps_succeeded": 1.0,
        },
        "optimization_feedback_aggregation": "previous_subgoal_interval",
        "random_scenes": args.random_scenes,
        "scene_root": int(scene_root),
        "scene_generator": (
            GENERATOR_VERSION if args.random_scenes else "legacy"
        ),
        "scene_manifest": manifest_path.name,
        "policy_obstacle_capacity": capacity,

    }
    agent.save(output, metadata)
    write_csv(output.with_suffix(".csv"), logs)
    write_json(output.with_suffix(".json"), metadata)

    online = [row for row in logs if row["phase"].startswith("online")]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot([row["episode"] for row in online], [row["reward"] for row in online], marker="o")
    axes[0].set(title="SAC training reward", xlabel="Episode", ylabel="Return")
    axes[1].plot(
        [row["episode"] for row in online],
        [row["minimum_safety_margin_m"] for row in online],
        marker="o",
    )
    axes[1].axhline(0.0, color="tab:red", linestyle="--", linewidth=1)
    axes[1].set(title="Minimum safety margin", xlabel="Episode", ylabel="h [m]")
    figure.tight_layout()
    figure.savefig(output.with_suffix(".png"), dpi=180)
    plt.close(figure)
    print("SAVED {}".format(output), flush=True)


if __name__ == "__main__":
    main()
