#!/usr/bin/env python3
"""Compute paired A-vs-B statistics from an existing ablation CSV."""

from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.stats import wilcoxon

from safe_rl_mpc.utils.io import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/dynamic_ablation/episode_metrics.csv")
    parser.add_argument("--output", default="results/dynamic_ablation/paired_analysis.json")
    args = parser.parse_args()
    with open(args.input, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {
        key: sorted(
            [row for row in rows if row["configuration"] == key],
            key=lambda row: float(row["seed"]),
        )
        for key in ("A", "B")
    }
    if [row["seed"] for row in grouped["A"]] != [row["seed"] for row in grouped["B"]]:
        raise RuntimeError("A and B seeds are not paired")
    metrics = [
        "minimum_safety_margin_m",
        "duration_s",
        "path_length_m",
        "path_efficiency_pct",
        "control_effort",
        "control_smoothness",
    ]
    output = {"comparison": "A_RL_MPC_CBF minus B_RL_MPC", "episodes": len(grouped["A"]), "metrics": {}}
    for metric in metrics:
        a = np.asarray([float(row[metric]) for row in grouped["A"]])
        b = np.asarray([float(row[metric]) for row in grouped["B"]])
        difference = a - b
        output["metrics"][metric] = {
            "A_mean": float(np.mean(a)),
            "B_mean": float(np.mean(b)),
            "paired_mean_difference": float(np.mean(difference)),
            "paired_median_difference": float(np.median(difference)),
            "wilcoxon_two_sided_p": float(wilcoxon(difference).pvalue),
        }
    write_json(args.output, output)
    for metric, values in output["metrics"].items():
        print(
            "{:<28} delta={: .5f} p={:.6f}".format(
                metric,
                values["paired_mean_difference"],
                values["wilcoxon_two_sided_p"],
            )
        )


if __name__ == "__main__":
    main()
