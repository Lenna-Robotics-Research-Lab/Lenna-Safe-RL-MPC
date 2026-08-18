# Validation Report: Dynamic-Crowd Safe RL–MPC–HOCBF

Date: 2026-08-18  
Platform: Linux x86_64, Python 3.12.13, CPU-only PyTorch

## Scope

This report records the validation actually executed for the accompanying
implementation. It is not a simulated example log. All A–E configurations
used seeds 4000–4009, the same YAML, the same static map, and reconstructed
crowd initial conditions. A and B loaded the same ordinary-training
checkpoint. E loaded the checkpoint collected with the filter active.

## Verification status

| Check | Result | Evidence |
|---|---|---|
| Python compilation | passed | `python -m compileall` completed without output/errors |
| Unit tests | 10/10 passed in 0.61 s | `artifacts/tests.log` |
| Ordinary SAC run | completed, 268 online updates | `artifacts/train_unfiltered.log` and checkpoint JSON |
| Filter-aware SAC run (E) | completed, 253 online updates | `artifacts/train_filter.log` and checkpoint JSON |
| A–E ablation | 50 closed-loop episodes completed | `artifacts/ablation.log` and episode CSV |
| Numerical aggregation | regenerated from raw CSV | `summary.csv` and `summary.json` |
| Paired statistics | regenerated from raw CSV | `paired_analysis.json` |
| Plot/GIF generation | completed and visually inspected | four rendered artifacts |

The 50-episode `ablation.log` ends with a Matplotlib math-text escaping error
that occurred only after all episode CSV/JSON/NPZ data and two plots had been
written. The label was corrected, the detail plot and GIF were regenerated
from the saved arrays, and the patched end-to-end plotting path was then run
successfully on a separate five-configuration smoke seed; see
`artifacts/ablation_smoke.log`. No numerical result was changed.

The unit suite covers straight/accelerated RK4 motion and bounds, seeded crowd
reconstruction, agent motion, observation dimensions, constant-velocity MPC
prediction, horizon shape, a moving-obstacle HOCBF braking constraint and QP
feasibility, far-obstacle nonintervention, exact A–E switches, body-to-world
subgoals, and residual-policy action bounds.

## Training evidence

The ordinary checkpoint used six successful demonstrations, 1000 warm-start
behavior-cloning updates, eight online episodes, 268 SAC gradient updates, and
600 post-training deployment-anchoring updates. The validation-scale online
phase itself had one success and one collision, which is why raw SAC-only
deployment was rejected.

The filter-aware checkpoint used six successful filtered demonstrations, 1000
warm-start updates, eight filtered online episodes, 253 SAC updates, and 600
anchoring updates. Optional configuration E is therefore complete. The short
online phase still had two collisions caused by QP infeasibility under poor
exploratory subgoals; the deployed 10% residual policy did not collide in the
10-episode E evaluation.

## Quantitative ablation

| Config | Success | Collision | Unsafe steps/ep | Margin (m) | Duration (s) | Path (m) | Efficiency | Effort | Smoothness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 90% | 0% | 0.0 | 0.134 | 10.35 | 8.21 | 63.24% | 28.35 | 1.60 |
| B | 100% | 0% | 0.0 | 0.066 | 9.59 | 8.76 | 68.95% | 27.67 | 1.21 |
| C | 90% | 10% | 8.1 | -0.004 | 8.99 | 5.72 | 90.00% | 14.41 | 1.03 |
| D | 100% | 0% | 0.0 | 0.060 | 6.37 | 6.22 | 95.14% | 12.28 | 0.85 |
| E | 90% | 0% | 0.0 | 0.131 | 10.37 | 8.45 | 63.23% | 28.59 | 1.38 |

For A minus B, the paired mean margin difference was +0.06828 m and was
positive in all ten seeds (two-sided Wilcoxon signed-rank p=0.001953). The
duration difference was +0.76 s (p=0.06445), path efficiency was -5.70
percentage points (p=0.55664), control effort was +0.68 (p=1.0), and
smoothness cost was +0.385 (p=0.43164). These p-values are descriptive because
the sample is small and no multiple-comparison correction was applied.

Mean computation time for A was 13.46 ms per NMPC solve and 1.71 ms per CBF-QP
solve, below the 100 ms sample period. Timing is wall-clock Python timing in
this container, not a hard real-time guarantee.

## Direct research conclusion

The experiment supports a narrow, provisional positive answer: on the learned
subgoal pathway, the modular filter significantly increased clearance with no
statistically significant duration, path-efficiency, effort, or smoothness
penalty at this sample size. It does not establish universal reliability.
There was no collision-rate reduction to demonstrate because both A and B had
zero collisions, and A had one timeout versus none for B.

The pure-MPC comparison is a warning against overclaiming. C had one collision
and 8.1 unsafe steps per episode while D had neither. In those cases the
goal-seeking nominal controller reached states where hard acceleration-level
HOCBF rows were infeasible; emergency stopping could not prevent a moving
agent from entering the robot's footprint. A modular CBF is only as strong as
its feasibility assumptions and backup policy.

## Artifact audit trail

- `results/dynamic_ablation/episode_metrics.csv`: all 50 episode rows.
- `results/dynamic_ablation/summary.csv`: exact table aggregates.
- `results/dynamic_ablation/summary.json`: aggregates, seed list, uncertainty
  settings, and embedded training metadata.
- `results/dynamic_ablation/paired_analysis.json`: A–B paired statistics.
- `results/dynamic_ablation/trajectory_*.npz`: state, crowd, control, subgoal,
  and margin arrays for the representative seed.
- `results/dynamic_ablation/ablation_metrics.png`: aggregate metrics.
- `results/dynamic_ablation/trajectories.png`: matched representative paths.
- `results/dynamic_ablation/full_method_detail.png`: A path, inputs, and true
  safety margin.
- `results/dynamic_ablation/full_method.gif`: animated A rollout.
- `artifacts/*.log`: exact terminal logs.
- `artifacts/environment.txt`: tested dependency versions.

## Reproduction commands

```bash
source .venv/bin/activate
pytest -q

python train_policy.py --config configs/dynamic_crowd.yaml \
  --episodes 8 --seed 17 --output checkpoints/sac_unfiltered.pt

python train_policy.py --config configs/dynamic_crowd.yaml \
  --episodes 8 --seed 23 --with-cbf \
  --output checkpoints/sac_filter_trained.pt

python run_ablations.py --config configs/dynamic_crowd.yaml \
  --policy checkpoints/sac_unfiltered.pt \
  --filter-policy checkpoints/sac_filter_trained.pt \
  --episodes 10 --seed-base 4000 \
  --output-dir results/dynamic_ablation

python analyze_results.py
```

## Threats to validity

The map and sample are small; pedestrian response is non-social; the predictor
is constant velocity; the HOCBF robustness term does not cover arbitrary
acceleration or perception error; the predictive steering row is a local
linearization; emergency stopping is not a controlled-invariant backup set;
and raw SAC was not trained to convergence. Hardware effects, occlusion,
latency, wheel slip, and actuator dynamics are absent. These are explicit
boundaries on the conclusion, not implementation omissions hidden from the
metrics.
