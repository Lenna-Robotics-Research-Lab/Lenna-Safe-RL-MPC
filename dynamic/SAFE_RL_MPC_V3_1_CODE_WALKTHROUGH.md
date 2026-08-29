# Safe RL + Unified MPC–HOCBF QP v3.1.0

## Verified code walkthrough

This walkthrough describes the code in `safe-rl-mpc-unified-qp-v3.1.0(1).zip`. It follows the executed data paths rather than only the high-level design. The archive identifies itself as package version `3.1.0` in `pyproject.toml`.

The central runtime architecture is:

```mermaid
flowchart TD
    O["Goal, robot, and obstacle observation"]
    P["Heuristic prior and SAC residual"]
    S["Body-frame 2-D subgoal"]
    Q["Unified horizon MPC-HOCBF QP"]
    U["First acceleration command"]
    E["RK4 robot and moving-obstacle simulation"]
    O --> P --> S --> Q --> U --> E --> O
```

There is no independent CBF filter after MPC. In safe modes, safety inequalities are part of the same horizon-wide optimization that computes the control. The first control returned by that QP is applied directly to the robot.

## 1. What v3.1.0 adds or changes

Relative to the earlier two-controller design, the current archive contains these important changes:

- The old `MPC -> CBF filter` sequence has been replaced by one condensed MPC–HOCBF QP in `safe_rl_mpc/controllers/unified_qp.py`.
- The horizon is 15 samples at 0.1 s, giving a 1.5 s prediction window.
- The controller and evaluator both use a 0.06 m clearance beyond the physical robot and obstacle radii.
- Modes A, C, and E enable embedded HOCBF constraints; B and D use the same QP with those rows disabled.
- The scenario-suite extension adds `safe_rl_mpc/scenarios.py`, `simulate_scenarios.py`, and `configs/scenario_suite.yaml`.
- A saved six-obstacle SAC checkpoint can be evaluated in smaller or larger crowds through a nearest-slot observation adapter. The low-level controller still receives every obstacle.
- The scenario runner exports per-episode metrics, aggregate tables, plots, compressed trajectory arrays, and GIFs.
- The current test directory contains 14 tests. `artifacts/scenario_suite_tests.log` records 14 passing tests and three OSQP warnings. The older 11-test count in the README predates the three scenario tests.

One later file discussed outside this archive, `run_paper_experiments.py`, is not contained in v3.1.0. It should therefore be treated as a separate add-on, not as part of the code walked through here.

## 2. Project map

| File | Role |
|---|---|
| `configs/dynamic_crowd.yaml` | Main robot, MPC, HOCBF, environment, crowd, and SAC parameters. |
| `configs/scenario_suite.yaml` | Five named scenario overrides. |
| `safe_rl_mpc/config.py` | Typed dataclasses and recursive YAML merging. |
| `safe_rl_mpc/dynamics.py` | Second-order unicycle dynamics, RK4 integration, angle wrapping, and frame transforms. |
| `safe_rl_mpc/envs/dynamic_navigation.py` | Simulation, observations, moving obstacles, rewards, termination, collisions, and safety-margin measurements. |
| `safe_rl_mpc/rl/heuristic.py` | Velocity-aware hand-designed subgoal expert. |
| `safe_rl_mpc/rl/sac.py` | Actor, twin critics, entropy tuning, SAC updates, behavior cloning, and checkpoint I/O. |
| `safe_rl_mpc/rl/deployment.py` | Blends the heuristic prior with the learned SAC action. |
| `safe_rl_mpc/controllers/unified_qp.py` | RTI-SQP linearization, QP construction, HOCBF inequalities, OSQP/SciPy solving, diagnostics, and emergency braking. |
| `safe_rl_mpc/hierarchy.py` | Converts actions to subgoals and connects policy, QP, and plant. Defines modes A–E. |
| `safe_rl_mpc/experiments.py` | Reproducible episode execution and metric definitions. |
| `safe_rl_mpc/scenarios.py` | Scenario loading, validated overrides, and policy-observation resizing. |
| `train_policy.py` | Demonstrations, initial behavior cloning, online SAC, and post-training re-anchoring. |
| `run_ablations.py` | Paired A–E evaluation on identical environment seeds. |
| `simulate_scenarios.py` | Runs one selected mode across the named stress scenarios and creates GIFs/results. |
| `analyze_results.py` | Post-processes paired ablation results. |
| `tests/` | Fourteen controller, dynamics, environment, hierarchy, deployment, and scenario tests. |

## 3. Configuration and initialization

`load_config()` begins with a `SystemConfig` composed of dataclasses and recursively replaces fields found in YAML. Unknown keys raise `KeyError`, which prevents silent configuration typos.

The supplied main configuration uses:

| Parameter | Value |
|---|---:|
| Controller period | 0.1 s |
| MPC horizon | 15 |
| Robot radius | 0.25 m |
| Maximum forward speed | 1.05 m/s |
| Safety margin | 0.06 m |
| HOCBF gains used by unified QP | 3.2, 3.2 |
| Obstacle acceleration bound | 0.16 m/s² |
| Static obstacles | 3 |
| Dynamic obstacles | 3 |
| High-level subgoal hold | 4 controller samples = 0.4 s |
| Maximum subgoal distance | 1.35 m |
| SAC hidden layers | 192, 192 |
| Deployment residual weight | 0.10 |

`HierarchicalNavigationEnv` creates two main objects:

1. `DynamicNavigationEnv`, which owns the simulated robot and obstacles.
2. `UnifiedMPCQP`, constructed once with the scenario's total obstacle count and with HOCBF rows enabled or disabled according to the selected mode.

The obstacle count may vary between separately constructed scenario environments, but it cannot change after a controller has been constructed.

## 4. Robot and environment

The robot state and input are

\[
x=[p_x,p_y,\theta,v,\omega]^\top,\qquad
u=[a,\alpha]^\top.
\]

`continuous_dynamics()` implements

\[
\dot p_x=v\cos\theta,\quad
\dot p_y=v\sin\theta,\quad
\dot\theta=\omega,\quad
\dot v=a,\quad
\dot\omega=\alpha.
\]

`rk4_step()` performs fourth-order integration, clips speed and yaw rate to the robot limits, and wraps the heading.

### Observation format

The observation size is

\[
4+6n_o,
\]

where \(n_o\) is the number of static and dynamic obstacles. The first four values are:

1. goal x in the robot body frame, divided by sensor range;
2. goal y in the body frame, divided by sensor range;
3. normalized forward speed;
4. normalized yaw rate.

Each obstacle contributes:

```text
[relative_x, relative_y, clearance, relative_vx, relative_vy, dynamic_flag]
```

Obstacles are sorted by current distance before encoding. Position is normalized by the sensor range, and relative velocity is normalized by the largest relevant speed. The observation is clipped to `[-2.5, 2.5]`.

### Dynamic obstacles

The environment supports:

- `crossing`: pedestrians move laterally and reflect at world boundaries;
- `sinusoidal`: pedestrians oscillate laterally with a small uncertain x component;
- `mixed`: alternating crossing and sinusoidal agents.

The actual simulation is nonlinear and includes configured motion uncertainty. The controller, however, predicts each perceived obstacle with constant velocity over the MPC horizon. Independent Gaussian noise can be added to perceived position and velocity.

### Collision and safety definitions

Physical collision is measured using

\[
\lVert p-c_i\rVert-r_r-r_i\le 0.
\]

The reported safety margin additionally subtracts 0.06 m:

\[
m_i=\lVert p-c_i\rVert-r_r-r_i-0.06.
\]

A negative reported margin is therefore a requested-clearance violation, but not necessarily a physical collision.

### Reward and termination

Each low-level step rewards goal progress and subtracts a step cost and quadratic control cost. Success adds 120; collision or leaving the world subtracts 120. An episode ends on success, collision, or out-of-bounds, and is truncated at the configured maximum number of control steps.

## 5. High-level policy and subgoals

### Heuristic expert

`HeuristicSubgoalPolicy.act()` evaluates seven candidate directions centered on the goal direction:

```text
0, ±0.38, ±0.72, ±1.02 radians
```

It predicts candidate interaction geometry at 12 times between 0.25 and 3.0 s. Candidate scores combine goal alignment, detour cost, predicted clearance, a stronger penalty for dynamic obstacles, and a yield-behind preference for lateral crossers.

The heuristic generates training demonstrations and remains active at deployment as the prior in the residual policy.

### SAC actor

`SACAgent` uses a two-layer MLP actor. It predicts Gaussian mean and log standard deviation, samples through the reparameterization trick, and applies `tanh`, producing a bounded two-dimensional action. Twin critics reduce positive value bias. The implementation also learns the entropy coefficient and uses Polyak target updates.

### Actual deployed action

`ResidualSACSubgoalPolicy` computes

\[
a_{deploy}=0.9a_{heuristic}+0.1a_{SAC}
\]

with the supplied `deployment_residual_weight: 0.10`, then projects the result onto the unit disk if needed. Thus, modes A, B, and E do not deploy the SAC actor by itself. The published result should be described as a heuristic-prior/residual-SAC subgoal policy.

### Converting the action to a waypoint

`HierarchicalNavigationEnv.action_to_subgoal()` clips the 2-D action to the unit disk, scales it by the 1.35 m maximum subgoal distance, rotates it from robot frame to world frame, adds the robot position, and clips the result inside the world boundary.

Modes C and D ignore the learned action and pass the final goal directly to the QP.

## 6. A–E modes

| Mode | Subgoal source | Embedded HOCBF | Checkpoint |
|---|---|---:|---|
| A | heuristic + ordinary SAC residual | Yes | `sac_unfiltered.pt` |
| B | heuristic + ordinary SAC residual | No | `sac_unfiltered.pt` |
| C | final goal | Yes | None |
| D | final goal | No | None |
| E | heuristic + safe-collection SAC residual | Yes | `sac_unified_filter_trained.pt` |

A versus B isolates the effect of embedded HOCBF rows with the same policy. C versus D does the same without RL. A versus C tests the learned/heuristic subgoal hierarchy under the same safe controller. A versus E changes training exposure, although the included E checkpoint is only a short integration checkpoint.

## 7. Unified MPC–HOCBF QP

`UnifiedMPCQP.solve()` executes one real-time-iteration SQP step per control sample.

### 7.1 Warm start and nonlinear rollout

The previous accepted horizon is shifted by one sample. On the first call, a proportional tracking controller creates the reference controls. The code rolls this reference through nonlinear RK4 dynamics.

### 7.2 Numerical linearization and condensation

For every stage, central finite differences produce discrete \(A_k\) and \(B_k\) matrices around the reference. The state deviations are condensed so that every future state is a linear function of the complete control-increment vector:

\[
\delta x_k=S_k\Delta U.
\]

This removes state variables from the QP. The base optimization vector contains `2 × horizon = 30` control increments. Safe modes add `3 × horizon × obstacle_count` nonnegative HOCBF relaxation variables.

### 7.3 Objective

The quadratic objective penalizes:

- position, heading, and speed tracking error;
- acceleration and angular acceleration;
- control changes relative to the previously applied and preceding horizon inputs;
- terminal position error;
- HOCBF slack with weight 20,000.

### 7.4 Ordinary constraints

The QP enforces:

- acceleration and angular-acceleration limits;
- trust regions on the control increments;
- predicted forward-speed and yaw-rate limits.

### 7.5 HOCBF constraints

For obstacle center \(c\), relative position \(r=p-c\), and protected radius

\[
R=r_{robot}+r_{obstacle}+0.06,
\]

the squared-distance barrier is

\[
h=r^\top r-R^2.
\]

The controller forms

\[
\psi_1=\dot h+\gamma_1h
\]

and

\[
\psi_2=\ddot h+(\gamma_1+\gamma_2)\dot h+\gamma_1\gamma_2h.
\]

For dynamic obstacles, it subtracts the robust term

\[
2\lVert r\rVert\bar a_o
\]

from \(\ddot h\), where the supplied acceleration bound is 0.16 m/s². The code numerically linearizes `h`, `psi1`, and `psi2` with respect to state and control at every stage and for every obstacle.

At stage zero, the `psi2` row is hard because it directly constrains the input applied now. Initial `h`/`psi1` and future rows have explicit slack. Nonzero slack must be interpreted as relaxed predicted safety, not as a guarantee.

### 7.6 Solver and fallback

With backend `auto`, OSQP is selected when installed. SciPy SLSQP is used only when OSQP cannot be imported; the code does not retry an OSQP-infeasible problem through SciPy. After solving, it verifies constraint violation against tolerance.

If construction or solving raises an exception, `_emergency_stop()` commands bounded deceleration and angular deceleration. That fallback improves behavior but does not guarantee avoidance.

### 7.7 Applied input

The controller rolls out the optimized input sequence, reports diagnostics, shifts the accepted horizon for the next warm start, and returns `controls[0]`. `HierarchicalNavigationEnv.step()` applies this exact value. The `nominal_controls` and `applied_controls` logs are therefore equal in this architecture.

## 8. Timing hierarchy

The SAC/heuristic layer chooses one subgoal every four controller samples. The QP and plant still execute at every 0.1 s sample:

```mermaid
sequenceDiagram
    participant Policy
    participant Hierarchy
    participant QP
    participant Plant
    Policy->>Hierarchy: One 2-D action
    loop Four low-level samples
        Hierarchy->>QP: State, subgoal, perceived obstacles
        QP-->>Hierarchy: First horizon input
        Hierarchy->>Plant: Apply input
        Plant-->>Hierarchy: New state and observation
    end
```

This separation is why the small network is rarely the runtime bottleneck. The repeated horizon QP, numerical derivatives, simulation, and plotting are CPU work.

## 9. Training pipeline

`train_policy.py` chooses mode B for ordinary collection and mode E when `--with-cbf` is present.

The full pipeline is:

1. Collect six heuristic demonstration episodes and add their transitions to replay.
2. Generate 3,500 synthetic observation/action pairs from the heuristic.
3. Run 1,000 actor behavior-cloning steps over synthetic and real demonstrations.
4. Run the requested number of online SAC episodes.
5. During online collection, use the heuristic with a probability that decays from 25% toward a 5% floor.
6. Once replay contains at least 64 samples, update SAC once per environment step.
7. Add a demonstration imitation loss to the actor objective, decaying toward 5% of its initial weight.
8. After online training, re-anchor the actor with at least 600 additional behavior-cloning steps.
9. Save `.pt` weights, `.json` metadata, `.csv` episode logs, and a `.png` learning plot.

The included ordinary checkpoint used eight online episodes in the earlier integration run. The included unified-safe E checkpoint used five online episodes and 135 SAC updates. These are functional checkpoints, not converged multi-seed training results.

### GPU behavior

`SACAgent(device="auto")` selects CUDA when `torch.cuda.is_available()` is true. Use `--device cuda` to fail explicitly when CUDA is not available. Only PyTorch actor/critic computation runs on the GPU. OSQP, finite-difference linearization, RK4 simulation, scenario generation, and GIF rendering remain CPU-bound.

## 10. Matched A–E evaluation

`run_ablations.py` constructs modes A through E and runs every mode with the same episode seeds. A and B load the ordinary checkpoint; E loads the safe-collection checkpoint; C and D use no policy.

Each episode is deterministic at policy inference and returns:

- success, collision, and out-of-bounds flags;
- duration and successful time to goal;
- path length and efficiency;
- minimum safety margin and unsafe-step count;
- control effort and smoothness;
- QP and HOCBF failure counters;
- mean and p95 MPC time;
- current and predicted HOCBF residuals;
- maximum slack and number of relaxed steps.

The runner preserves every episode, including failures, in `episode_metrics.csv`; it does not average only successful runs.

Run the supplied five-seed validation:

```bash
python run_ablations.py \
  --config configs/dynamic_crowd.yaml \
  --policy checkpoints/sac_unfiltered.pt \
  --filter-policy checkpoints/sac_unified_filter_trained.pt \
  --episodes 5 \
  --seed-base 7100 \
  --device auto \
  --output-dir results/unified_validation_new
```

The included archived results are:

| Mode | Success | Collision | Mean minimum margin | Duration | Mean QP time |
|---|---:|---:|---:|---:|---:|
| A | 100% | 0% | 0.188 m | 8.34 s | 30.31 ms |
| B | 80% | 20% | 0.087 m | 8.26 s | 5.27 ms |
| C | 40% | 60% | 0.049 m | 4.70 s | 36.03 ms |
| D | 20% | 80% | -0.046 m | 2.98 s | 5.39 ms |
| E | 100% | 0% | 0.151 m | 8.66 s | 29.76 ms |

These five seeds support engineering validation, not statistical or universal safety claims.

## 11. Scenario suite and GIF generation

`load_scenario_suite()` reads named YAML scenarios. `apply_scenario()` deep-copies the base configuration, validates every override against dataclass fields, and prevents one scenario from mutating the next.

The supplied suite contains:

| Scenario | Static | Dynamic | Main stressor |
|---|---:|---:|---|
| `nominal_mixed` | 3 | 3 | Original mixed crowd |
| `static_slalom` | 6 | 0 | Static geometric navigation |
| `dense_mixed` | 4 | 6 | Ten total obstacles and QP load |
| `fast_crossing` | 3 | 5 | 0.8 m/s lateral crossers |
| `noisy_uncertain` | 3 | 4 | Strong motion and sensing uncertainty |

### Fixed-size checkpoint adapter

The included checkpoint was trained with six obstacle slots. `simulate_scenarios.py` reads the checkpoint's stored input dimension before constructing the actor. `adapt_policy_observation()` then:

- keeps the first four robot/goal values;
- keeps the nearest trained number of obstacle slots when there are too many;
- pads missing slots as far-away stationary obstacles when there are too few.

Only the SAC residual receives this resized vector. The heuristic prior, collision checker, obstacle renderer, and unified QP receive all scenario obstacles.

### Run mode A across all scenarios

```bash
python simulate_scenarios.py \
  --config configs/dynamic_crowd.yaml \
  --suite configs/scenario_suite.yaml \
  --mode A \
  --policy checkpoints/sac_unfiltered.pt \
  --episodes 10 \
  --seed-base 9000 \
  --gif all \
  --device auto \
  --output-dir results/scenario_suite_A
```

### Run selected stress cases

```bash
python simulate_scenarios.py \
  --mode A \
  --policy checkpoints/sac_unfiltered.pt \
  --scenarios dense_mixed,fast_crossing \
  --episodes 10 \
  --gif all \
  --output-dir results/scenario_stress_A
```

Modes C and D do not need `--policy`. Mode B uses `sac_unfiltered.pt`; mode E should use `sac_unified_filter_trained.pt`.

The output directory contains:

| Output | Contents |
|---|---|
| `episode_metrics.csv` | One row for every evaluated episode. |
| `summary.csv` | Per-scenario means, standard deviations, success, and collision rates. |
| `summary.json` | Results plus checkpoint metadata and full effective configurations. |
| `scenario_metrics.png` | Six-panel scenario comparison. |
| `scenario_trajectories.png` | Representative first-seed paths. |
| `<scenario>.gif` | Robot, safety ring, crowd motion, path, subgoals, and instantaneous margin. |
| `trajectory_<scenario>.npz` | Raw states, controls, obstacles, subgoals, margins, residuals, and slacks. |

In the included three-seed mode-A stress run, dense, fast-crossing, and noisy scenarios each produced one collision. Dense-crowd mean episode p95 QP time was about 104 ms, slightly above the 100 ms controller period. This is an important real-time scaling result, not merely a visualization detail.

## 12. Installation and verification

From the extracted project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
pytest -q
```

The archive contains 14 test functions, and its latest stored test log reports:

```text
14 passed, 3 warnings in 0.43s
```

The warnings are OSQP pending-deprecation notices. A source-only syntax compilation of the attached archive also succeeds. The present walkthrough environment did not have `pytest` installed globally, so the stored test log—not a newly installed environment—provides the full runtime test result.

## 13. How to read or modify the code safely

For controller behavior, follow this order:

1. Start at `HierarchicalNavigationEnv.step()` to see the live loop.
2. Follow `action_to_subgoal()` for the high-level action semantics.
3. Enter `UnifiedMPCQP.solve()` for warm start, rollout, condensation, QP solve, and fallback.
4. Read `_build_qp()` for every objective and constraint row.
5. Read `hocbf_terms()` for the actual barrier mathematics.
6. Return to `DynamicNavigationEnv.step()` for the true simulation, collision logic, and reward.

For learning behavior:

1. Start at `train_policy.py`.
2. Read `HeuristicSubgoalPolicy` to understand demonstrations.
3. Read `SACAgent.update()` for critic, actor, entropy, imitation, and target updates.
4. Read `ResidualSACSubgoalPolicy.act()` to understand what is actually deployed.

For evaluation behavior:

1. Read `run_episode()` to understand metric definitions.
2. Read `run_ablations.py` for matched A–E seeds.
3. Read `simulate_scenarios.py` for variable scenarios, actor adaptation, plots, and GIFs.

## 14. Code-audit notes and claim boundaries

These details should be resolved or disclosed before treating the repository as a paper artifact:

1. **Heuristic margin mismatch.** `HeuristicSubgoalPolicy` hard-codes `0.16 / 4.5`, so demonstrations and the deployment prior prefer roughly 16 cm of extra clearance even though the unified QP and evaluator use 6 cm. This does not change the QP boundary, but it means the policy layer is more conservative and is not fully configuration-driven.
2. **Residual policy attribution.** Deployment is 90% heuristic and 10% SAC under the supplied configuration. Results should not be attributed to a standalone learned actor.
3. **Inactive configuration fields.** `mpc.planning_margin`, several legacy fields in `CBFConfig`, `environment.intervention_penalty`, and `sac.online_imitation_steps` are declared but not consumed by the active Python paths. The unified QP uses `mpc.cbf_gamma1` and `mpc.cbf_gamma2`, not `cbf.gamma1` and `cbf.gamma2`.
4. **Slack weakens guarantees.** Future HOCBF rows are relaxable; nonzero slack means the optimizer intentionally violated a predicted safety inequality.
5. **One local SQP iteration.** The nonlinear solution is approximated around one shifted reference. No convergence loop verifies the nonlinear optimum.
6. **Approximate crowd model.** The controller uses constant-velocity prediction while the simulated agents can turn, reflect, oscillate, and contain uncertainty.
7. **Emergency braking is not a proof.** QP failure applies bounded braking but may still collide when stopping distance or lateral authority is insufficient.
8. **Dense adaptation is an evaluation convenience.** Dropping distant SAC slots does not replace training with the intended crowd distribution or a permutation-invariant encoder.
9. **Small supplied samples.** The five-seed ablation and three-seed scenario sweep are preliminary. They reveal both gains and failures but are not paper-grade statistical evidence.
10. **Paper runner absent from archive.** The standalone large-scale orchestrator mentioned later is not present in v3.1.0 and cannot be reproduced from this ZIP alone.

## 15. Practical command sequence

For a new user, the shortest dependable sequence is:

```bash
# 1. Install and test
python -m pip install -e '.[test]'
pytest -q

# 2. Reproduce the supplied A-E experiment
python run_ablations.py \
  --policy checkpoints/sac_unfiltered.pt \
  --filter-policy checkpoints/sac_unified_filter_trained.pt \
  --episodes 5 \
  --seed-base 7100 \
  --output-dir results/reproduced_ablation

# 3. Stress-test mode A and generate GIFs
python simulate_scenarios.py \
  --mode A \
  --policy checkpoints/sac_unfiltered.pt \
  --episodes 10 \
  --gif all \
  --output-dir results/reproduced_scenarios

# 4. Train a longer ordinary checkpoint
python train_policy.py \
  --episodes 1000 \
  --seed 101 \
  --device cuda \
  --output checkpoints/sac_seed101_1000.pt

# 5. Train a longer HOCBF-exposed checkpoint
python train_policy.py \
  --episodes 1000 \
  --seed 101 \
  --with-cbf \
  --device cuda \
  --output checkpoints/sac_safe_seed101_1000.pt
```

Use separate output directories and checkpoint names for every training seed. For research reporting, retain the JSON metadata and every episode CSV rather than only figures or successful GIFs.

## 16. Bottom line

The strongest part of v3.1.0 is its clear control decomposition: a high-level, velocity-aware residual SAC policy recommends a local waypoint, while one horizon-wide QP jointly handles tracking, nonlinear-dynamics approximation, bounds, and robust HOCBF inequalities. The scenario extension makes that same controller testable in static, dense, fast-crossing, and uncertain crowds without restructuring the project.

The implementation is a credible research prototype and an effective internal ablation baseline. Its results should be presented as empirical improvements from the complete heuristic/SAC/unified-QP stack, with explicit disclosure of local linearization, slack, short policy training, fixed observation slots, and observed stress-scenario collisions.
