# Optimization feedback × reward experiment

This experiment tests a hypothesis, not a promised improvement: does directly rewarding reliable optimization make the existing binary feedback useful?

| Config suffix | Observation feedback | Failure / emergency weights |
|---|---|---|
| no_feedback_no_penalty | off | 0 / 0 |
| feedback_no_penalty | on | 0 / 0 |
| no_feedback_penalty | off | 0.5 / 1.0 |
| feedback_penalty | on | 0.5 / 1.0 |

Files are `configs/ablation_<suffix>.yaml`. They copy the current optimization_aware configuration; only these three fields differ. Existing YAML files remain unchanged and omitted weights default to zero.

For each high-level action, let N be executed control steps, F original MPC-CBF failures, and S emergency-stop steps. The reward is:

    navigation_reward - 0.5 * F/N - 1.0 * S/N

A successful pure-MPC recovery still counts in F; an emergency stop counts in both F and S. A shortened terminal interval uses its actual N. This penalty is applied to demonstrations and online replay rewards alike. It does not alter observations, controller constraints, fallback logic, or actions directly. Existing SAC reward scaling still applies. These modest initial weights need validation: a policy could reduce failures by avoiding difficult progress. Always inspect success, collisions and timeouts alongside failures.

`navigation_reward`, `qp_failure_penalty`, `emergency_stop_penalty`, and `optimization_penalty` are summed into training CSV and evaluation episode metrics. `reward` is the shaped total. Compare navigation reward across variants, not differently shaped reward totals. This tests optimization reliability, not directly solve latency; evaluate timing on the same hardware under comparable load.

## Running

From the dynamic directory, with the correct Python environment active:

```bash
nohup bash run_optimization_ablation.sh 42 > optimization_ablation_launcher.log 2>&1 < /dev/null &
```

This runs four NEW trainings sequentially, each with 5000 online episodes, 50 demonstrations, CUDA, and a checkpoint every 25 episodes. Outputs and per-run logs go into `newcheckpoints/optimization_ablation`. The existing heuristic mixing, imitation loss and final behavior cloning are preserved across all arms to avoid changing multiple experimental factors.

For five independent training seeds, after checking the pilot:

```bash
nohup bash run_optimization_ablation.sh 42 43 44 45 46 >> optimization_ablation_launcher.log 2>&1 < /dev/null &
```

Completed outputs are skipped; training checkpoints resume automatically. Re-run the same command after server interruption. `nohup` does not prevent university session shutdown, but checkpoints limit lost progress. Do not change configurations/code mid-experiment. Old checkpoints lack the new configuration signature: keep this experiment in its own output directory and train fresh.

Optional environment overrides: `PYTHON`, `DEVICE`, `EPISODES`, `RUN_DIR`. Keep them identical on resume. Use a separate RUN_DIR for a shorter pilot. A lock prevents duplicate launchers sharing that output directory.

## Evaluation protocol

Within a training seed, all four arms use the same scene root (10000 + seed), scene generation rules and training budget. Different observation dimensions and learned actions mean their stochastic training trajectories are not identical. Check generated scene manifests for matching episode scenarios.

Use held-out scene seeds shared across all four arms, with enough episodes in each of the five scene families. Match controller settings and obstacle capacity at evaluation; enable observation feedback only for feedback checkpoints. Use deterministic actions. Evaluate both `*_before_post_bc.pt` and final `.pt` policies on a validation set because final cloning can erase learned differences. Choose the checkpoint rule before testing, then use an untouched test set.

Report per-family success, collisions, timeouts, boundary exits, original QP failures, recovery steps, emergency stops, travel time, and solver latency. Report uncertainty across independent training seeds. The key comparisons are feedback vs no-feedback at each penalty setting, and penalty vs no-penalty at each feedback setting. Evidence that feedback helps more with a penalty supports the proposed mechanism; an improvement from the penalty alone does not establish a benefit from feedback. This change alone does not establish publication-level novelty or safety guarantees.
