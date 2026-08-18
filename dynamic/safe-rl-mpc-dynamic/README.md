# Dynamic-Crowd Safe RL–MPC–HOCBF

This repository is a self-contained Python implementation and validated
research baseline for hierarchical navigation of a differential-drive robot:

1. a demonstration-regularized **Soft Actor-Critic (SAC)** policy recommends a
   two-dimensional body-frame subgoal;
2. a horizon-10 **nonlinear MPC** tracks that subgoal while predicting static
   and moving circular obstacles;
3. an optional, modular **robust high-order control barrier function QP**
   minimally modifies the NMPC acceleration command; and
4. a second-order unicycle simulator advances the robot and a configurable
   dynamic crowd with RK4.

No FORCESPRO license or generated solver is required. CasADi/IPOPT and OSQP are
the preferred open-source solvers; tested SciPy fallbacks are included.

The repository contains trained checkpoints, raw episode-level validation
data, plots, a GIF, training logs, and the scripts that reproduced them. The
results are a research validation—not a claim that this controller is safe on
hardware.

## 1. Architecture and data flow

```mermaid
flowchart TD
    O["Observation: goal, robot, crowd"] --> R["Residual SAC subgoal policy"]
    R --> G["2-D body-frame subgoal"]
    G --> M["Horizon-10 nonlinear MPC"]
    P["Perceived obstacle position and velocity"] --> M
    M --> U["Nominal acceleration a, alpha"]
    U --> C["Robust HOCBF-QP filter"]
    P --> C
    C --> D["RK4 second-order unicycle"]
    D --> O
```

The QP is a downstream safety layer; it never changes the RL observation or
the MPC optimization. This makes the A/B and C/D ablations exact switches of
the same module rather than separately tuned controllers.

The five experiment modes are:

| ID | Subgoal source | NMPC | HOCBF-QP | Training exposure |
|---|---|---:|---:|---|
| A | SAC residual policy | yes | yes | checkpoint trained without filter |
| B | SAC residual policy | yes | no | same checkpoint as A |
| C | final goal (no RL) | yes | yes | not applicable |
| D | final goal (no RL) | yes | no | not applicable |
| E | SAC residual policy | yes | yes | checkpoint trained with filter active |

### Residual-SAC deployment assumption

Eight online SAC episodes are deliberately small for a continuous crowd
problem. Raw actor-only deployment failed held-out smoke tests. The deployed
subgoal is therefore

$$
z=(1-\rho)z_{\mathrm{prior}}+\rho z_{\mathrm{SAC}},\qquad \rho=0.10,
$$

followed by unit-ball clipping. The prior is a small velocity-aware candidate
lattice, and SAC supplies a bounded learned residual. Both checkpoints were
actually trained; this wrapper prevents a short critic run from destroying
the demonstrator's navigation structure. It does **not** provide safety—the
HOCBF-QP is still the safety mechanism. Set
`sac.deployment_residual_weight: 1.0` to study raw SAC after substantially more
training.

## 2. Mathematical model

### Robot dynamics

The robot state and control are

$$x=[p_x,p_y,\theta,v,\omega]^\top,\qquad u=[a,\alpha]^\top.$$

The continuous model is

$$
\dot p_x=v\cos\theta,\quad
\dot p_y=v\sin\theta,\quad
\dot\theta=\omega,\quad
\dot v=a,\quad
\dot\omega=\alpha.
$$

The plant and both optimizer rollouts use fourth-order Runge–Kutta integration
with $\Delta t=0.1$ s. Velocity, yaw-rate, acceleration, and angular
acceleration are bounded by `RobotConfig`.

### Observation and RL action

The observation contains goal position in the robot frame, normalized
$v,\omega$, and six features per obstacle. Obstacles are sorted by current
distance and contribute body-frame relative position, clearance, relative
velocity, and a dynamic/static flag. With three static and three moving
obstacles, the observation has 40 floats.

The policy action is clipped to the unit disk, multiplied by the 1.35 m
subgoal range, rotated into the world frame, and held for four 10 Hz control
cycles. SAC uses twin Q-networks, a squashed Gaussian actor, automatic entropy
temperature, replay, target networks, and Polyak averaging. Training begins
with six expert episodes and behavior cloning, then performs online SAC with a
decaying demonstration loss and a final deployment anchoring pass.

### Nonlinear MPC

For horizon $N=10$, the NMPC minimizes

$$
J=\sum_{k=0}^{N-1}\left(
q_p\|p_k-z\|^2+q_\theta e_{\theta,k}^2+q_v(v_k-v_k^*)^2
+u_k^\top R u_k+\|u_k-u_{k-1}\|_{R_\Delta}^2
+q_s\|s_k\|^2\right)
+q_f\|p_N-z\|^2.
$$

It enforces RK4 dynamics and state/input bounds. A moving obstacle is predicted
with $p_{o,k}=p_{o,0}+k\Delta t\,v_o$. Circular avoidance constraints are soft
inside NMPC so a poor prediction cannot make the optimization structurally
unsolvable. The independent HOCBF-QP enforces hard instantaneous inequalities
when feasible.

CasADi/IPOPT is selected by `mpc.backend: auto`; if import or solve fails,
SciPy SLSQP solves the same horizon. If both fail, a bounded heading/speed
tracking controller is returned and the failure counter is incremented.

### Robust moving-obstacle HOCBF

For obstacle center $p_o$, radius $r_o$, robot radius $r_r$, and margin $m$,

$$h(x)=\|p-p_o\|-(r_r+r_o+m).$$

Let $r=p-p_o$, $d=\|r\|$, $e=[\cos\theta,\sin\theta]^\top$, and
$v_r=ve-v_o$. Then

$$
\dot h=\frac{r^\top v_r}{d},
$$

and, under locally constant obstacle velocity,

$$
\ddot h=
\frac{v_r^\top v_r+r^\top(v\omega e_\perp)}{d}
-\frac{(r^\top v_r)^2}{d^3}
+\frac{r^\top e}{d}a.
$$

The exponential HOCBF condition is

$$
\ddot h+(\gamma_1+\gamma_2)\dot h+\gamma_1\gamma_2h
-\bar a_o\ge0,
$$

where $\bar a_o=0.16$ m/s² is the configured worst-case radial pedestrian
acceleration. It produces an affine row $A_i u\ge b_i$. A one-second
sampled-data closest-approach linearization adds steering authority for
lateral crossings; this is a companion predictive guard, not part of the
continuous-time proof.

The safety filter solves

$$
\min_u\frac12(u-u_{\mathrm{MPC}})^\top W(u-u_{\mathrm{MPC}})
\quad\text{s.t.}\quad Au\ge b,\;u_{\min}(x)\le u\le u_{\max}(x).
$$

OSQP is preferred and SciPy SLSQP is the fallback. If the hard QP is
infeasible, the filter commands maximum feasible braking and zeroes yaw rate.
That fallback is conservative but cannot guarantee safety from a pedestrian
that walks into a stationary robot.

## 3. Dynamic crowd

`DynamicNavigationEnv` supports 0–8 moving circular agents. YAML options set:

- `count`: crowd density;
- `radius`: common pedestrian radius;
- `speed`: nominal speed with ±15% episode randomization;
- `behavior`: `crossing`, `sinusoidal`, or alternating `mixed`;
- `motion_uncertainty`: unmodelled sinusoidal velocity/position perturbation;
- `sensing_noise_position` and `sensing_noise_velocity`: zero-mean Gaussian
  perception noise.

Crossing agents bounce at world boundaries; sinusoidal agents oscillate across
the route. Each reset seed reconstructs initial robot and crowd states, so A–E
see paired scenarios. Collision uses physical radii. A safety violation uses
physical radii plus the configured 0.16 m margin.

## 4. Repository map and interfaces

| Path | Purpose and interface |
|---|---|
| `safe_rl_mpc/config.py` | Typed dataclasses and strict YAML merge; unknown keys fail fast. |
| `safe_rl_mpc/dynamics.py` | Continuous second-order unicycle, RK4, angle and frame transforms. |
| `safe_rl_mpc/envs/dynamic_navigation.py` | `reset(seed) -> observation, info`; `step([a,alpha]) -> observation, reward, terminated, truncated, info`; crowd motion, collision, render history. |
| `safe_rl_mpc/controllers/mpc.py` | `NonlinearMPC.solve(state, subgoal, obstacles) -> MPCResult`; CasADi/IPOPT with SciPy fallback and CV prediction. |
| `safe_rl_mpc/controllers/cbf.py` | `CBFSafetyFilter.filter(state, nominal, obstacles) -> SafetyFilterResult`; robust HOCBF rows, sampled-data guard, OSQP/SciPy QP, emergency stop. |
| `safe_rl_mpc/hierarchy.py` | Exact A–E switches and RL→subgoal→MPC→CBF→plant loop. |
| `safe_rl_mpc/rl/sac.py` | PyTorch actor, twin critic, replay update, behavior cloning, checkpoint I/O. |
| `safe_rl_mpc/rl/replay_buffer.py` | Fixed-capacity NumPy replay buffer. |
| `safe_rl_mpc/rl/heuristic.py` | Velocity-aware candidate-lattice teacher used for demonstrations and residual deployment. |
| `safe_rl_mpc/rl/deployment.py` | Bounded residual-SAC deployment wrapper. |
| `safe_rl_mpc/experiments.py` | Paired episode runner and definitions for every metric. |
| `safe_rl_mpc/utils/io.py` | Deterministic JSON/CSV artifact writers. |
| `train_policy.py` | Demonstrations, BC warm start, online SAC, deployment anchoring, checkpoint/log/plot. |
| `run_ablations.py` | Matched-seed A–E evaluation, CSV/JSON/NPZ, plots, and GIF. |
| `analyze_results.py` | Paired A–B Wilcoxon analysis. |
| `tests/` | Dynamics, environment, CBF, MPC, hierarchy, and residual-policy tests. |
| `configs/dynamic_crowd.yaml` | Single source of experiment hyperparameters. |
| `checkpoints/` | Validated ordinary and filter-trained SAC checkpoints. |
| `results/dynamic_ablation/` | Raw episode metrics, aggregate table, trajectories, plots, GIF. |
| `artifacts/` | Exact console logs from both training runs and the ablation. |

## 5. Installation

Validated on Linux with Python 3.12.13, PyTorch 2.13.0+cpu, CasADi 3.7.2,
OSQP 1.1.3, NumPy 2.5.2, and SciPy 1.18.0. Ubuntu is recommended over
Windows for solver and robotics tooling.

```bash
cd safe-rl-mpc-dynamic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CPU-only PyTorch avoids downloading CUDA wheels on a CPU machine.
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
pip install -e .
```

Do not run `sudo pip` and do not use `--break-system-packages`; the virtual
environment avoids Ubuntu's PEP 668 protection cleanly.

## 6. Test, train, and reproduce

Run the complete unit suite:

```bash
pytest -q
# Expected: 10 passed
```

Train the standard SAC checkpoint used in A/B:

```bash
python train_policy.py \
  --config configs/dynamic_crowd.yaml \
  --episodes 8 --seed 17 \
  --output checkpoints/sac_unfiltered.pt
```

Train with the CBF active for E:

```bash
python train_policy.py \
  --config configs/dynamic_crowd.yaml \
  --episodes 8 --seed 23 --with-cbf \
  --output checkpoints/sac_filter_trained.pt
```

Run all paired ablations and generate the plots/GIF:

```bash
python run_ablations.py \
  --config configs/dynamic_crowd.yaml \
  --policy checkpoints/sac_unfiltered.pt \
  --filter-policy checkpoints/sac_filter_trained.pt \
  --episodes 10 --seed-base 4000 \
  --output-dir results/dynamic_ablation

python analyze_results.py
```

The seed interval is 4000–4009 for every controller. These commands overwrite
only the named checkpoint/result targets.

## 7. Validated results

The following are means over 10 matched dynamic-crowd episodes. “Unsafe step”
means true physical clearance was inside the additional 0.16 m safety margin;
it is stricter than collision. Path efficiency is zero for a failed episode.

| Config | Success | Collision | Unsafe steps | Min safety margin | Duration | Path length | Path efficiency | Control effort | Smoothness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 90% | 0% | 0.0 | 0.134 m | 10.35 s | 8.21 m | 63.24% | 28.35 | 1.60 |
| B | 100% | 0% | 0.0 | 0.066 m | 9.59 s | 8.76 m | 68.95% | 27.67 | 1.21 |
| C | 90% | 10% | 8.1 | -0.004 m | 8.99 s | 5.72 m | 90.00% | 14.41 | 1.03 |
| D | 100% | 0% | 0.0 | 0.060 m | 6.37 s | 6.22 m | 95.14% | 12.28 | 0.85 |
| E | 90% | 0% | 0.0 | 0.131 m | 10.37 s | 8.45 m | 63.23% | 28.59 | 1.38 |

For the paired A–B comparison, A increased minimum margin in every seed. The
mean gain was **0.0683 m** and a two-sided Wilcoxon signed-rank test gave
$p=0.00195$. Mean duration increased by 0.76 s ($p=0.0645$); mean path
efficiency fell by 5.70 percentage points, but the paired test was not
significant ($p=0.557$) because one A timeout dominates the mean. A made 30.3
filter interventions per episode. Mean solve times were 13.46 ms for NMPC and
1.71 ms for the filter in A, both below the 100 ms control period on this CPU.

E is complete. Filter-aware training produced nearly identical deployment
metrics to A and reduced mean recorded filter failures from 5.7 to 1.9, but
this small study does not show a success or efficiency advantage.

Configuration C is an important negative result: the final-goal MPC sometimes
delivered a nominal state from which acceleration-level hard HOCBF rows were
mutually infeasible. The emergency-stop fallback could then be struck by a
moving agent. Adding a filter to an arbitrary nominal controller is therefore
not automatically safe.

## 8. Answer to the research question

**Does a modular HOCBF-QP safety filter provide reliable safety improvements
to learned subgoal-guided MPC without significantly reducing navigation
efficiency in uncertain dynamic crowds?**

**Provisional yes for clearance, but not as a general reliability claim.** In
this paired simulation, A doubled mean safety margin versus B and the margin
gain was statistically significant, while duration and path-efficiency
differences were not significant at the 5% level. Both had zero collisions,
however, and A timed out once while B succeeded in all episodes. The evidence
therefore supports “the modular filter creates more clearance at modest mean
cost” but does not prove collision-rate reduction or unconditional safety.

## 9. Assumptions, limitations, and next experiments

- A CBF guarantee requires an initially safe state, feasible QP at every step,
  bounded model error, and sufficiently fast sampled-data execution. The
  experiment violates exact perception and includes unmodelled crowd motion;
  results are empirical.
- The analytic distance HOCBF has direct authority only through longitudinal
  acceleration. Steering appears through a sampled-data linearization. A
  higher-order dynamic extension or backup-controller invariant set is the
  principled next step.
- Pedestrians do not react socially to the robot. Replace the CV model with a
  social-force, ORCA, learned predictor, or distributional occupancy model.
- The sample has only 10 paired seeds and one map. Report confidence intervals
  over hundreds of randomized maps, density/speed sweeps, and adversarial
  crossings before publication.
- The SAC run is a validation-scale curriculum, not convergence training. Raw
  actor-only deployment was rejected in testing; the 10% residual prior is an
  explicit limitation. Train for at least $10^5$ high-level transitions and
  ablate the residual weight.
- Obstacle constraints inside MPC are soft, while the QP is hard. A recursive
  feasibility mechanism, terminal safe set, or safety-filter-aware MPC cost
  should replace the current emergency stop.
- No actuator lag, wheel slip, latency, occlusion, robot shape, or hardware
  timing jitter is modeled. Hardware deployment needs system identification,
  robust margins, watchdogs, emergency stop hardware, and formal verification.

Recommended publication-quality follow-ups are a density/speed grid, CV versus
learned prediction, margin/robustness sweeps, filter feasibility rate as a
primary metric, and hardware-in-the-loop evaluation.
