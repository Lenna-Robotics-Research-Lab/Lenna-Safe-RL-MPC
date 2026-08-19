# Safe RL + Unified MPC–HOCBF QP

This project implements hierarchical navigation for a second-order
differential-drive robot:

```mermaid
flowchart LR
    O["Observation"] --> R["SAC subgoal policy"]
    R --> S["2-D body-frame subgoal"]
    S --> Q["Unified horizon QP"]
    Q --> U["Safe-mode input (a, alpha)"]
    U --> P["RK4 robot and dynamic crowd"]
    P --> O
```

The previous runtime sequence, `MPC -> independent CBF projection`, is no
longer used. Safe modes A, C, and E solve one horizon-wide QP containing the
MPC objective, linearized robot dynamics, actuator/state limits, and embedded
HOCBF inequalities. Modes B and D solve the same MPC QP with only the HOCBF
rows disabled. There is no downstream modification of the selected input.

The validated configuration uses:

- prediction horizon: **15 control intervals**;
- sampling period: **0.1 s**;
- requested clearance beyond physical radii: **0.06 m**;
- OSQP as the QP solver;
- SciPy SLSQP only when OSQP is unavailable;
- three static and three moving circular obstacles.

## Important claim boundary

This is a genuine QP at each control update, but it is a one-iteration
real-time-iteration SQP approximation of the nonlinear MPC/HOCBF problem. The
nonlinear RK4 dynamics and barriers are linearized about the shifted previous
solution and condensed into control increments. Current-step `psi2` is hard;
future HOCBF constraints use explicitly reported slack.

Consequently, the implementation demonstrated safety improvements in the
reported evaluation, but it is **not a universal or formal collision
guarantee**. QP infeasibility, poor local linearization, an initially invalid
nested HOCBF state, sensing error, or an obstacle outside the acceleration
model can still lead to collision.

## Configurations

| ID | Subgoal | Unified MPC QP | Embedded HOCBF | Training exposure |
|---|---|---:|---:|---|
| A | residual SAC | yes | yes | ordinary checkpoint |
| B | residual SAC | yes | no | ordinary checkpoint |
| C | final goal | yes | yes | no RL |
| D | final goal | yes | no | no RL |
| E | residual SAC | yes | yes | checkpoint collected with unified HOCBF active |

## Installation

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Conda alternative:

```bash
conda create -n unified-safe-rl python=3.12 -y
conda activate unified-safe-rl
python -m pip install -e .
```

No FORCESPRO license is required.

## Verify the installation

```bash
pytest -q
```

Validated output:

```text
11 passed, 3 warnings in 0.42s
```

The three warnings are an OSQP notice about a future default and do not
represent test failures.

## Run evaluation

```bash
python run_ablations.py \
  --config configs/dynamic_crowd.yaml \
  --policy checkpoints/sac_unfiltered.pt \
  --filter-policy checkpoints/sac_unified_filter_trained.pt \
  --episodes 5 \
  --seed-base 7100 \
  --output-dir results/unified_validation
```

Generated files include:

- `summary.csv` and `episode_metrics.csv`;
- `ablation_metrics.png`;
- `trajectories.png`;
- `full_method_detail.png`;
- `full_method.gif`;
- per-mode compressed trajectory arrays.

## Train the RL subgoal policy

Ordinary MPC-QP data collection:

```bash
python train_policy.py \
  --config configs/dynamic_crowd.yaml \
  --episodes 100 \
  --seed 17 \
  --device auto \
  --output checkpoints/sac_unfiltered_new.pt
```

Unified HOCBF-QP active during data collection:

```bash
python train_policy.py \
  --config configs/dynamic_crowd.yaml \
  --episodes 100 \
  --seed 29 \
  --with-cbf \
  --device auto \
  --output checkpoints/sac_unified_filter_trained_new.pt
```

The included `sac_unified_filter_trained.pt` is a five-online-episode
integration checkpoint, not a converged publication-scale model. Train across
multiple independent seeds for research conclusions.

## Unified QP formulation

The nonlinear robot state and control are

\[
x=[p_x,p_y,\theta,v,\omega]^\top,
\qquad u=[a,\alpha]^\top.
\]

Continuous dynamics are

\[
\dot p_x=v\cos\theta,\quad
\dot p_y=v\sin\theta,\quad
\dot\theta=\omega,\quad
\dot v=a,\quad
\dot\omega=\alpha.
\]

RK4 supplies the nonlinear discrete transition. At each control instant it is
linearized around the shifted warm start:

\[
\delta x_{k+1}=A_k\delta x_k+B_k\delta u_k.
\]

The state deviations are condensed as

\[
\delta x_k=S_k\Delta U,
\qquad
\Delta U=[\delta u_0^\top,\ldots,\delta u_{N-1}^\top]^\top.
\]

The single QP has the form

\[
\min_z\;\frac12z^\top Pz+q^\top z,
\qquad l\le Az\le u,
\]

where `z` contains the full horizon of control increments and, in safe modes,
HOCBF slack variables. The quadratic objective penalizes position/heading/
speed tracking, control effort, control-rate variation, terminal position, and
safety slack.

For obstacle center `c`, combined protected radius `R`, and relative position
`r=p-c`, the squared-distance barrier is

\[
h=r^\top r-R^2.
\]

The exponential HOCBF quantities are

\[
\psi_1=\dot h+\gamma_1h,
\]

\[
\psi_2=\ddot h+(\gamma_1+\gamma_2)\dot h+
\gamma_1\gamma_2h.
\]

For dynamic obstacles, the implementation subtracts the conservative term

\[
2\lVert r\rVert\bar a_o
\]

from `h_ddot`, where `a_o` is the configured obstacle acceleration bound. The
three nested quantities are linearized with respect to state and control and
inserted into the same QP. The current `psi2` row is hard because it constrains
the action applied now; future rows have penalized slack and are re-planned at
the next 0.1 s sample.

## Module guide

| Module | Responsibility |
|---|---|
| `safe_rl_mpc/config.py` | Typed robot, QP, CBF, crowd, environment, and SAC settings. |
| `safe_rl_mpc/dynamics.py` | Second-order unicycle dynamics, RK4, frame transforms, angle wrapping. |
| `safe_rl_mpc/controllers/unified_qp.py` | Linearization, condensation, QP assembly, HOCBF rows, OSQP/SciPy solve, diagnostics, emergency fallback. |
| `safe_rl_mpc/hierarchy.py` | RL action to subgoal and one-QP control loop; exact A–E switches. |
| `safe_rl_mpc/envs/dynamic_navigation.py` | Static/dynamic obstacles, noisy perception, collision checking, reward, rendering. |
| `safe_rl_mpc/rl/sac.py` | PyTorch SAC actor, twin critics, entropy temperature, target updates, checkpoint I/O. |
| `safe_rl_mpc/rl/replay_buffer.py` | Off-policy transitions. |
| `safe_rl_mpc/rl/heuristic.py` | Demonstration and residual-policy prior. |
| `safe_rl_mpc/rl/deployment.py` | Combines the SAC action with the heuristic prior. |
| `safe_rl_mpc/scenarios.py` | Loads scenario overrides and adapts fixed-size SAC observations for variable crowd sizes. |
| `train_policy.py` | Demonstrations, behavior cloning, SAC updates, optional safe-mode collection. |
| `run_ablations.py` | Matched-seed A–E evaluation and plots/animation. |
| `simulate_scenarios.py` | Runs one selected mode through configurable static/dynamic scenario suites and exports CSV, JSON, plots, GIFs, and trajectories. |
| `safe_rl_mpc/experiments.py` | Episode rollout and quantitative metric definitions. |
| `tests/` | Dynamics, environment, SAC deployment, unified-QP, and hierarchy tests. |

See `docs/UNIFIED_QP_VALIDATION.md` for detailed validation and interpretation.

## Evaluate one model across multiple scenarios

The supplied `configs/scenario_suite.yaml` defines five conditions:

- `nominal_mixed`: the original three-static/three-dynamic crowd;
- `static_slalom`: six static obstacles and no pedestrians;
- `dense_mixed`: four static obstacles plus six moving pedestrians;
- `fast_crossing`: five fast lateral crossers plus three static obstacles;
- `noisy_uncertain`: stronger motion uncertainty and sensing noise.

Run mode A on all scenarios and save one GIF per scenario:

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

Run only the dense and fast-crossing cases:

```bash
python simulate_scenarios.py \
  --mode A \
  --policy checkpoints/sac_unfiltered.pt \
  --scenarios dense_mixed,fast_crossing \
  --episodes 10 \
  --gif all \
  --output-dir results/scenario_stress_A
```

For non-RL modes C and D, omit `--policy`. Mode B uses the same ordinary SAC
checkpoint as A but disables embedded HOCBF constraints. Mode E should be
given a checkpoint trained with HOCBF active.

Each output directory contains:

| Output | Meaning |
|---|---|
| `episode_metrics.csv` | Every seed and every metric, including failures. |
| `summary.csv` / `summary.json` | Per-scenario aggregates and full effective configurations. |
| `scenario_metrics.png` | Success, collision, margin, efficiency, duration, and QP timing. |
| `scenario_trajectories.png` | First-seed trajectory for every selected scenario. |
| `<scenario>.gif` | Animated robot, moving obstacles, subgoals, safety ring, and instantaneous margin. |
| `trajectory_<scenario>.npz` | Raw trajectory, controls, obstacle histories, margins, residuals, and slacks. |

The included SAC checkpoint expects six obstacle slots. For scenarios with
more obstacles, the actor receives the nearest six slots; when fewer are
present, unused slots are padded as far-away stationary objects. This affects
only the learned residual. The heuristic prior, collision checker, and unified
MPC-HOCBF QP still use every obstacle. This adapter permits stress testing a
fixed checkpoint, but a policy intended for dense deployment should be
retrained with the intended maximum crowd size or a permutation-invariant
obstacle encoder.

## Validated five-seed output

Matched seeds were 7100–7104. Because `n=5`, these are engineering validation
results, not statistically definitive paper evidence.

| Mode | Success | Collision | Unsafe steps | Mean true margin | Efficiency | Duration | Mean QP time |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 100% | 0% | 0.0 | 0.188 m | 75.35% | 8.34 s | 30.31 ms |
| B | 80% | 20% | 0.4 | 0.087 m | 62.51% | 8.26 s | 5.27 ms |
| C | 40% | 60% | 2.0 | 0.049 m | 40.00% | 4.70 s | 36.03 ms |
| D | 20% | 80% | 1.6 | -0.046 m | 20.00% | 2.98 s | 5.39 ms |
| E | 100% | 0% | 0.0 | 0.151 m | 75.85% | 8.66 s | 29.76 ms |

For the paired A–B comparison, A increased mean minimum margin by 0.101 m and
added only 0.08 s mean duration. The exact paired margin test gave `p=0.0625`,
which is not significant at 0.05 with only five samples.

## Limitations and next steps

- The QP is a local one-linearization approximation, not the exact nonlinear
  program.
- Future HOCBF slack and emergency fallback can invalidate formal safety.
- C collided on three validation seeds, demonstrating that embedded HOCBF rows
  alone do not rescue a poor goal-directed reference in every crowd.
- Five exploratory safe-training episodes also contained three collisions.
- Constant-velocity pedestrian prediction is approximate.
- Circular geometry and simulated sensing are simpler than real crowds.
- The supplied evaluation is too small for a paper-level conclusion.

Before publication, run at least 50–100 matched evaluation seeds per condition,
train multiple independent SAC seeds, report confidence intervals, sweep the
6 cm margin and acceleration bound, analyze all QP infeasibilities/slacks, and
add hardware-in-the-loop timing and model-mismatch tests.
