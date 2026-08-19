# Unified MPC–HOCBF QP: implementation and validation report

## 1. What changed

The active low-level loop previously solved nonlinear MPC and then passed the
first acceleration through an independent CBF-QP. It now constructs one
condensed horizon QP. Safe and nominal modes share the same dynamics
linearization, objective, actuator bounds, state bounds, warm start, solver,
and fallback. The only ablation switch is whether HOCBF rows and their explicit
future slack variables are included.

The commanded action is exactly `MPCResult.control`. There is no call to
`CBFSafetyFilter.filter()` in `HierarchicalNavigationEnv.step()`.

## 2. Exact runtime data flow

1. The observation contains a body-frame goal, robot speed/yaw rate, and six
   features per obstacle.
2. SAC plus the heuristic residual prior produces a normalized 2-D body-frame
   subgoal displacement.
3. The hierarchy converts it to a bounded world-frame waypoint.
4. The controller shifts its previous horizon to create a reference.
5. RK4 dynamics are numerically linearized around that reference.
6. State sensitivities are condensed into the complete control increment
   vector.
7. Safe modes linearize `h`, `psi1`, and robust `psi2` for every predicted
   obstacle and stage.
8. OSQP solves one QP. SciPy is used only when OSQP cannot be imported.
9. The first QP input is applied to the RK4 plant.
10. The complete process repeats after 0.1 s.

## 3. Safety semantics

The protected radius is

`robot radius + obstacle radius + 0.06 m`.

The environment uses the same 0.06 m definition for `minimum_safety_margin`
and `safety_violation_steps`.

The current-stage highest-order HOCBF row is hard. The nested initial `h` and
`psi1` checks and future prediction rows use reported slack because they may be
uncontrollable or locally infeasible. This design prefers a usable optimizer
over falsely hiding infeasibility, but nonzero slack removes a formal forward-
invariance claim.

The following diagnostics distinguish the cases:

- `minimum_hocbf_residual`: minimum current nested HOCBF value across obstacles;
- `minimum_predicted_hocbf_residual`: minimum value on the nonlinear rollout;
- `maximum_hocbf_slack`: maximum QP relaxation;
- `hocbf_relaxed_steps`: control instants exceeding the slack tolerance;
- `mpc_failures`: QP failures leading to emergency braking;
- `cbf_failures`: current nested-set feasibility failures.

## 4. Tests

Command:

```bash
pytest -q
```

Output:

```text
11 passed, 3 warnings in 0.42s
```

The unified tests cover:

- 15-stage horizon and result dimensions;
- OSQP solution path;
- current-state HOCBF response to an approaching obstacle;
- embedded-HOCBF enable/disable ablation switching;
- absence of HOCBF slack in nominal modes;
- robot dynamics, clipping, environment motion, observation sizes, and SAC
  deployment behavior.

## 5. Training integration test

Command:

```bash
python train_policy.py \
  --config configs/dynamic_crowd.yaml \
  --episodes 5 --seed 29 --with-cbf --device cpu \
  --output checkpoints/sac_unified_filter_trained.pt
```

Selected output:

```text
DEMO 00 reward=167.41 success=1 collision=0 min_h=0.059
DEMO 05 reward=168.88 success=1 collision=0 min_h=0.206
BC steps=1000 final_loss=0.149221
TRAIN 00 reward=24.34 success=0 collision=0 min_h=0.013
TRAIN 01 reward=-119.62 success=0 collision=1 min_h=-0.088
TRAIN 03 reward=-129.03 success=0 collision=1 min_h=-0.090
TRAIN 04 reward=-117.46 success=0 collision=1 min_h=-0.063
POST_BC steps=600 final_loss=0.096109
```

This verifies that SAC collection and optimization run with the unified QP,
but it also disproves any claim that the controller guarantees collision-free
exploration. Three of five exploratory online episodes collided.

## 6. Matched-seed evaluation

Seeds: 7100–7104. Dynamic obstacle density: three moving plus three static
obstacles. The ordinary supplied checkpoint was used for A/B. The new
five-episode unified-safe collection checkpoint was used for E.

| Mode | Success rate | Collision rate | Unsafe steps/episode | Margin (m) | Path efficiency | Duration (s) | Control effort | QP time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 100% | 0% | 0.0 | 0.1877 | 75.35% | 8.34 | 15.21 | 30.31 |
| B | 80% | 20% | 0.4 | 0.0866 | 62.51% | 8.26 | 15.54 | 5.27 |
| C | 40% | 60% | 2.0 | 0.0492 | 40.00% | 4.70 | 15.34 | 36.03 |
| D | 20% | 80% | 1.6 | -0.0459 | 20.00% | 2.98 | 8.73 | 5.39 |
| E | 100% | 0% | 0.0 | 0.1511 | 75.85% | 8.66 | 21.79 | 29.76 |

Paired A minus B:

```text
minimum safety margin: +0.10113 m, p=0.0625
duration:              +0.08000 s, p=0.5000
path length:           -0.00567 m, p=1.0000
control effort:        -0.32879,   p=0.3125
```

The sample is too small for statistical significance. It supports only a
preliminary engineering statement: on these five matched crowds, integrated
HOCBF constraints removed the one collision observed in B and increased
clearance without a meaningful duration penalty.

## 7. Failure analysis

C and D head directly toward the final goal rather than selecting crowd-aware
subgoals. C improved over D but still collided frequently. The main mechanisms
are:

- a single local linearization around a poor reference;
- future HOCBF relaxation;
- current nested-set violations that acceleration cannot immediately repair;
- QP infeasibility followed by bounded emergency braking;
- lateral crossing geometry where acceleration has limited instantaneous
  authority;
- noisy, constant-velocity crowd prediction.

This demonstrates why the RL subgoal layer and integrated safety constraints
are complementary rather than interchangeable.

## 8. Reproduction artifacts

- `artifacts/unified_tests.log`
- `artifacts/unified_training.log`
- `artifacts/unified_ablation.log`
- `artifacts/unified_paired_analysis.log`
- `results/unified_validation/summary.csv`
- `results/unified_validation/episode_metrics.csv`
- `results/unified_validation/ablation_metrics.png`
- `results/unified_validation/trajectories.png`
- `results/unified_validation/full_method_detail.png`
- `results/unified_validation/full_method.gif`

## 9. Required work before a paper claim

1. Train at least five independent policies for substantially more episodes.
2. Evaluate 50–100 or more matched seeds per configuration.
3. Report bootstrap confidence intervals and paired effect sizes.
4. Sweep margin, HOCBF gains, slack weight, acceleration uncertainty, density,
   perception noise, and speed.
5. Replace one-shot linearization with a verified sequential convexification
   strategy or add a terminal invariant/backup set.
6. Analyze every QP failure and every nonzero slack event.
7. Add real-time and hardware/model-mismatch experiments.
