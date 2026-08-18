# Result artifacts

These files were produced by `run_ablations.py` with 10 episodes per
configuration and matched seeds 4000–4009.

- `episode_metrics.csv`: one row per episode and configuration.
- `summary.csv` / `summary.json`: mean and population standard deviation.
- `paired_analysis.json`: paired A–B Wilcoxon analysis.
- `trajectory_A.npz` … `trajectory_E.npz`: representative arrays.
- `ablation_metrics.png`: metric bars.
- `trajectories.png`: matched-seed path comparison.
- `full_method_detail.png`: full-method trajectory, inputs, and safety margin.
- `full_method.gif`: animated full-method rollout.

See `../../docs/VALIDATION_REPORT.md` for interpretation and limitations.
