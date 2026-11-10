from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

from safe_rl_mpc.config import load_config
from safe_rl_mpc.scenarios import load_scenario_suite, apply_scenario
from safe_rl_mpc.envs.dynamic_navigation import DynamicNavigationEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-base", type=int, default=7300000)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--output-dir", default="environment_figures")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    base = load_config(
        root / "paper_results/three_seed_study/paired/base_config.yaml"
    )

    definitions = {}
    for suite in [
        root / "paper_evaluation/scenarios.yaml",
        root / "paper_results/three_seed_study/dense7_best100/scenarios.yaml",
    ]:
        for scenario in load_scenario_suite(suite):
            definitions[scenario.identifier] = scenario

    selected = [
        ("nominal_mixed", "Nominal mixed"),
        ("static_slalom", "Static slalom"),
        ("dense_mixed", "Dense mixed — 6 moving"),
        ("dense_mixed_7", "Dense mixed — 7 moving"),
        ("noisy_uncertain", "Noisy / uncertain"),
    ]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    figure, axes = plt.subplots(
        2, 3, figsize=(15, 8), constrained_layout=True
    )

    for index, (identifier, title) in enumerate(selected):
        scenario = definitions[identifier]
        config = apply_scenario(base, scenario)

        # Same episode-seed construction as the paper evaluator.
        seed = int(np.random.SeedSequence([
            args.seed_base, scenario.seed_offset, args.episode
        ]).generate_state(1)[0])

        env = DynamicNavigationEnv(
            config.robot,
            config.environment,
            config.dynamic_obstacles,
            config.cbf.safety_margin,
            seed=config.seed,
        )
        env.reset(seed=seed, randomize=True)

        counts = (
            f"{len(env.static_obstacles)} static, "
            f"{len(env.dynamic_obstacles)} moving"
        )

        def draw(ax):
            env.render(ax=ax, pause=0)
            ax.set_title(f"{title}\n{counts}")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")

        draw(axes.flat[index])

        individual, ax = plt.subplots(
            figsize=(7, 5), constrained_layout=True
        )
        draw(ax)
        individual.savefig(output / f"{identifier}.png")
        individual.savefig(output / f"{identifier}.pdf")
        plt.close(individual)

    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    legend_axis.legend(
        handles=[
            Patch(facecolor="tab:blue", label="Robot"),
            Patch(facecolor="tab:red", alpha=0.65,
                  label="Static obstacle"),
            Patch(facecolor="tab:orange", alpha=0.8,
                  label="Moving obstacle"),
            Line2D([], [], marker="*", linestyle="none",
                   color="tab:green", markersize=14, label="Goal"),
        ],
        loc="center",
        frameon=False,
        fontsize=12,
    )

    figure.savefig(output / "all_environments.png")
    figure.savefig(output / "all_environments.pdf")
    plt.close(figure)

    print(f"Saved figures to: {output}")


if __name__ == "__main__":
    main()