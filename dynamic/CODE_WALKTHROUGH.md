# Beginner-Friendly Code Walkthrough

## Safe RL → MPC → HOCBF navigation in dynamic crowds

This document explains the project as if you are opening it for the first
time. It assumes basic Python familiarity but does not assume that you already
know reinforcement learning, nonlinear optimization, or control barrier
functions.

The most important fact is that this is a **hierarchical** system. The
reinforcement-learning policy does not directly command motors. It chooses a
nearby point. MPC converts that point into a nominal control. The safety filter
may modify the control before it reaches the simulated robot.

```text
observation
    ↓
RL subgoal policy                 slow/high-level decision
    ↓  desired local point [xg, yg]
nonlinear MPC                     fast/low-level controller
    ↓  nominal [acceleration, angular acceleration]
HOCBF-QP safety filter            final safety correction
    ↓  applied [acceleration, angular acceleration]
RK4 robot and crowd simulator
    ↓
next observation and reward
```

The validated configuration has a 0.1 s control period. One RL subgoal is held
for four control periods, so RL normally chooses a new subgoal every 0.4 s
while MPC and the CBF operate every 0.1 s.

---

# 1. Vocabulary and data shapes

**Robot state:**

```text
[x position, y position, heading, forward speed, yaw rate]
```

Shape `(5,)`.

**Low-level control:**

```text
[forward acceleration, angular acceleration] = [a, alpha]
```

Shape `(2,)`.

**Observation:** the numerical information given to RL. It contains goal
direction, robot motion, and relative obstacle features. With three static and
three dynamic obstacles its shape is `(40,)`.

**RL action:** a two-dimensional direction in the robot's body frame. It is
converted to a subgoal at most 1.35 m away. Shape `(2,)`; components are
nominally in `[-1,1]`.

**Subgoal:** a world-coordinate point `[x_goal, y_goal]` passed to MPC. It is
not a velocity or motor command.

**Nominal control:** MPC's acceleration command before safety filtering.

**Applied control:** the nominal command after optional CBF filtering.

**Episode:** one start-to-goal attempt. It ends in success, collision, leaving
the map, or reaching the time limit.

**Transition:** one RL experience tuple:

```text
(observation, action, reward, next_observation, done)
```

One transition contains up to four low-level control steps because a subgoal
is held for four steps.

---

# 2. Project layout

```text
safe-rl-mpc-dynamic/
├── configs/dynamic_crowd.yaml
├── safe_rl_mpc/
│   ├── config.py
│   ├── dynamics.py
│   ├── hierarchy.py
│   ├── experiments.py
│   ├── envs/dynamic_navigation.py
│   ├── controllers/mpc.py
│   ├── controllers/cbf.py
│   ├── rl/sac.py
│   ├── rl/replay_buffer.py
│   ├── rl/heuristic.py
│   ├── rl/deployment.py
│   └── utils/io.py
├── train_policy.py
├── run_ablations.py
├── analyze_results.py
├── tests/
├── checkpoints/
├── results/
└── artifacts/
```

You normally enter through `train_policy.py`, `run_ablations.py`, or
`analyze_results.py`. Everything inside `safe_rl_mpc/` is reusable library
code called by those scripts.

---

# 3. One complete decision, step by step

1. `DynamicNavigationEnv.observation()` converts the goal and obstacles into
   the robot's body frame and normalizes them.
2. In an RL mode, the deployment policy combines a velocity-aware prior
   direction with the SAC actor's learned direction.
3. `HierarchicalNavigationEnv.action_to_subgoal()` scales the direction by at
   most 1.35 m, rotates it into world coordinates, and adds robot position.
4. `NonlinearMPC.solve()` predicts ten future robot states and obstacle
   positions and returns its first optimized acceleration command.
5. In a CBF mode, `CBFSafetyFilter.filter()` checks the safety inequalities.
   OSQP finds the closest feasible command.
6. `DynamicNavigationEnv.step()` integrates the applied command for 0.1 s with
   RK4 and advances pedestrians.
7. The simulator calculates reward, collision status, margin, and the next
   observation.
8. Steps 4–7 repeat up to four times with the same subgoal.
9. The rewards are added and returned as one RL transition.

This division lets RL make interaction decisions without learning detailed
differential-drive dynamics.

---

# 4. Configuration: `config.py` and `dynamic_crowd.yaml`

## Why there are two configuration sources

`config.py` defines typed Python defaults. The YAML overrides them for the
validated experiment:

```python
config = load_config("configs/dynamic_crowd.yaml")
```

Calling `load_config()` without a path uses only Python defaults. These are not
identical. The validated YAML uses HOCBF gains `2.0` and a 1.0 s predictive
guard even though fallback dataclass defaults are larger.

## Configuration dataclasses

`RobotConfig` stores sample time, robot radius, speed/yaw-rate limits, and
acceleration limits. The supplied experiment uses `dt=0.1 s`, radius `0.25 m`,
maximum speed `1.05 m/s`, and acceleration range `[-2.8,1.6] m/s²`.

`MPCConfig` stores horizon, solver, tolerances, objective weights, obstacle
slack penalty, and planning margin. `backend=auto` means CasADi/IPOPT first,
then SciPy SLSQP. Horizon 10 represents 1.0 s.

`CBFConfig` stores safety margin, HOCBF gains, QP solver/weights, assumed
obstacle acceleration bound, and predictive-guard settings. A barrier value of
zero means surfaces are exactly the configured 0.16 m margin apart—not that
physical circles touch.

`DynamicObstacleConfig` controls crowd count, radius, nominal speed, behavior,
motion uncertainty, and perception noise.

`EnvironmentConfig` stores start/goal, bounds, episode length, static
obstacles, subgoal timing, and reward coefficients.

`SACConfig` stores learning hyperparameters. The major values are explained in
the RL section. `deployment_residual_weight=0.10` means evaluated subgoals are
90% prior and 10% learned actor output.

`SystemConfig` collects everything. `to_dict()` creates a plain dictionary so
the full configuration can be stored with a checkpoint.

## `_merge()` and `load_config()`

`load_config()` starts from defaults and recursively applies YAML through
`_merge()`. The merge is strict: a misspelled key raises `KeyError`. Lists are
converted to tuples when the default field is a tuple.

---

# 5. Robot mathematics: `dynamics.py`

`wrap_angle(angle)` maps angles to `[-π,π)`, preventing unbounded heading
growth and making heading errors meaningful.

`continuous_dynamics(state, control)` implements:

```text
x_dot     = v cos(theta)
y_dot     = v sin(theta)
theta_dot = omega
v_dot     = a
omega_dot = alpha
```

It validates state/control shapes and returns an instantaneous derivative, not
a next state.

`rk4_step()` evaluates these dynamics four times and combines them using
fourth-order Runge–Kutta integration. If a `RobotConfig` is supplied, the next
speed and yaw rate are clipped to limits. Internal optimizer rollouts can pass
`robot=None` because their constraints are handled separately.

`body_to_world()` and `world_to_body()` are 2-D rotations. In body coordinates,
positive x is forward and positive y is left. RL uses body coordinates so
“forward-left” is independent of absolute heading; MPC uses a world-coordinate
subgoal.

---

# 6. Simulator: `envs/dynamic_navigation.py`

## `MotionObstacle`

Represents static and dynamic circles. Fields store position, velocity, radius,
dynamic flag, behavior, origin, phase, and speed. `copy()` prevents perception
noise from changing true simulator state. `predicted_position(t)` returns
`position + t*velocity`, the constant-velocity model used by MPC.

## `DynamicNavigationEnv.__init__()`

Stores configuration, creates a seeded NumPy generator and static obstacles,
and prepares histories. Dynamic agents are generated in `reset()` so they vary
by episode.

## Observation layout

The size is:

```text
4 + 6 × total_obstacle_count
```

With six obstacles it is 40. Exact indices are:

| Indices | Feature |
|---|---|
| `0:2` | Goal x/y in body frame divided by sensor range |
| `2` | Forward speed / maximum speed |
| `3` | Yaw rate / maximum absolute yaw rate |
| `4+6i : 6+6i` | Obstacle i relative x/y in body frame |
| `6+6i` | Surface clearance / sensor range |
| `7+6i : 9+6i` | Obstacle-minus-robot relative velocity |
| `9+6i` | Dynamic flag: 1 moving, 0 static |

Obstacles are sorted by distance. Slot 0 therefore means nearest obstacle, not
a fixed identity. This may create discontinuities when two obstacles exchange
order. The final observation is clipped to `[-2.5,2.5]` and stored as
`float32` for PyTorch.

## `reset(seed, randomize)`

Reset optionally reseeds randomness, restores robot state, applies small
initial y/heading perturbations, generates dynamic agents, clears histories,
and returns the first observation and info dictionary. Identical seeds
reconstruct identical crowds, enabling paired ablations.

## True versus perceived obstacles

`all_obstacles()` returns copies of true objects. `perceived_obstacles()` adds
configured position/velocity noise to copies. MPC and CBF use perceived
objects; collision metrics use true objects.

## `step(control)`

This low-level physical step clips commands, integrates the robot for 0.1 s,
advances agents, tests collision/success/map exit/timeout, calculates reward,
updates histories, and returns Gymnasium-style values:

```python
observation, reward, terminated, truncated, info
```

`terminated` means a physical event ended the episode. `truncated` means the
time limit ended it.

Reward is approximately:

```text
10 × progress toward goal
- 0.07 per step
- 0.012 × squared control magnitude
+ 120 on success
- 120 on collision or map exit
```

The hierarchy later adds an intervention penalty when CBF changes MPC.

## Clearances

`clearances(False)` subtracts physical radii; values at/below zero are
collision. `clearances(True)` also subtracts the CBF margin; negative values
are margin violations even without contact. `minimum_safety_margin()` takes
the smallest value.

## Dynamic-agent motion

`_spawn_dynamic_obstacles()` places agents at evenly spaced x positions and
randomizes phase, y, and speed. Crossing agents move primarily vertically and
bounce at boundaries, with small uncertain x motion. Sinusoidal agents
oscillate vertically with uncertain horizontal displacement. The controller
predicts constant velocity, so real motion deliberately creates model error.

## `render()`

Draws static objects red, moving agents orange, robot/path blue, final goal as
a green star, subgoal as a black x, and MPC prediction purple dashed.

---

# 7. Hierarchical integration: `hierarchy.py`

`HierarchyMode` stores a readable name plus `use_rl` and `use_cbf` switches.

| Mode | RL | CBF | Meaning |
|---|---:|---:|---|
| A | yes | yes | Residual SAC + MPC + CBF |
| B | yes | no | Same ordinary checkpoint + MPC |
| C | no | yes | Final goal directly to MPC + CBF |
| D | no | no | Final goal directly to MPC |
| E | yes | yes | Checkpoint trained with CBF active |

A/B must use the same checkpoint. E uses a separate filter-trained one.

`HierarchicalNavigationEnv.__init__()` constructs the simulator, MPC, CBF, log
arrays, and counters. `reset()` resets all of them, including MPC warm-start
memory.

`action_to_subgoal()` returns the final goal for C/D. In RL modes it clips and
unit-normalizes the action, scales it by 1.35 m, rotates from body to world,
adds robot position, and clips inside map boundaries. Action `[1,0]` means a
subgoal directly ahead; it does not mean acceleration 1.

`step(action)` creates one subgoal and runs up to four low-level cycles. Each
cycle gets perceived obstacles, solves MPC, optionally filters the command,
advances the plant, records diagnostics, and stops early on termination. It
sums low-level rewards into one RL reward.

---

# 8. RL overview

The learned mapping is:

```text
40-dimensional observation → 2-dimensional local waypoint direction
```

RL reasons about interaction choices, MPC handles dynamics and actuator
constraints, and CBF handles final safety correction.

The **actor** is the policy that proposes actions. A **critic** estimates
expected discounted future reward `Q(observation, action)`. SAC uses two
critics and trusts the smaller estimate, reducing optimistic bias.

SAC also rewards action entropy (controlled randomness) during training. The
temperature `alpha` determines the strength of that entropy term and is itself
learned.

---

# 9. Replay memory: `rl/replay_buffer.py`

The constructor preallocates observation, action, reward, next-observation,
and done arrays. With capacity 120,000 and observation size 40, shapes include
`(120000,40)` for observations and `(120000,2)` for actions.

`add()` writes at the current position and wraps around when full, overwriting
the oldest data. This is a ring buffer.

`sample(batch_size)` selects random indices uniformly. Random sampling breaks
strong correlation between consecutive simulator steps. Replay makes SAC
off-policy: it can learn from current actions, old actions, and demonstrations.

---

# 10. SAC implementation: `rl/sac.py`

## Network construction

`mlp(sizes)` builds Linear layers with ReLU between hidden layers.

The actor is approximately:

```text
40 inputs → 192 → 192 → separate 2-D mean and log-standard-deviation heads
```

Each critic receives observation plus action:

```text
42 inputs → 192 → 192 → one Q-value
```

## `Actor`

The actor outputs Gaussian `mean` and `log_std`; `log_std` is clipped to
`[-5,2]` for numerical stability.

`sample()` builds a Normal distribution, draws a differentiable `rsample()`,
applies `tanh` to bound actions, corrects log probability for the tanh
transformation, and sums log probabilities over two action dimensions. The
reparameterization lets gradients pass through sampled actions.

## `Critic`

Concatenates observations and actions and passes them through two independent
MLPs, producing `q1` and `q2`.

## `SACAgent.__init__()`

Selects CUDA when available, creates actor, online twin critic, frozen target
critic, and Adam optimizers. `log_alpha` is optimized instead of alpha so
`alpha=exp(log_alpha)` is always positive.

## `act()`

Converts `(40,)` NumPy input to `(1,40)` PyTorch input. Deterministic evaluation
uses `tanh(mean)`; training samples stochastically. `torch.no_grad()` avoids
building an unnecessary gradient graph.

## `update()` step by step

For batch size 64, replay tensors have shapes `(64,40)`, `(64,2)`, and
`(64,1)`.

1. **Target:** sample next actions and calculate

   ```text
   target_Q = min(target_Q1,target_Q2) - alpha × next_log_probability
   target = reward_scale × reward + discount × (1-done) × target_Q
   ```

   `(1-done)` prevents value beyond a terminal transition. Reward scale 0.1
   keeps ±120 terminal rewards numerically manageable.

2. **Critics:** minimize

   ```text
   MSE(Q1,target) + MSE(Q2,target)
   ```

3. **Actor:** minimize

   ```text
   mean(alpha × log_probability - min(Q1,Q2))
   ```

   This prefers high-value actions while retaining entropy.

4. **Imitation:** when demonstrations are supplied, add

   ```text
   imitation_weight × MSE(tanh(actor_mean), demonstration_action)
   ```

5. **Temperature:** update `log_alpha` toward target entropy `-2`, matching a
   two-dimensional action.

6. **Target critic:** Polyak average each parameter using `tau=0.005`:

   ```text
   target = 0.995 × target + 0.005 × online
   ```

The function returns actor, critic, alpha, and imitation losses for logging.

## `behavior_clone()`

This is supervised learning. It trains `tanh(actor_mean)` to match expert
actions using mean squared error. Only the actor changes; critics do not.

## `save()` and `load()`

Checkpoints contain actor, online/target critics, entropy temperature,
observation/action sizes, and metadata. Observation size is checked on load,
which catches attempts to use an old checkpoint after changing obstacle count.

Optimizer and replay states are not saved, so exact interrupted-training
continuation is not currently supported.

---

# 11. Demonstration policy: `rl/heuristic.py`

The heuristic is a high-level waypoint teacher, not the CBF.

`act()` builds seven candidate directions around the goal direction: 0,
±0.38, ±0.72, and ±1.02 radians. For each candidate it predicts a simple robot
path and constant-velocity obstacle paths over 3 s. Its score rewards goal
alignment and penalizes large detours, small predicted clearance, overlap, and
passing in front of lateral crossers. The best unit direction is returned.

Near the goal it returns the direct goal direction to prevent orbiting.

`synthetic_dataset()` creates randomized artificial observations and labels
them with `act()`. These expand behavior-cloning coverage without running MPC,
but are not physical trajectories, so real demonstrations are also collected.

---

# 12. Residual deployment: `rl/deployment.py`

The validation-scale raw SAC actor was not reliable enough by itself. The
evaluated `ResidualSACSubgoalPolicy` uses:

```text
action = 0.90 × heuristic_action + 0.10 × learned_action
```

and normalizes if length exceeds one.

The checkpoint is genuinely trained and influences the action, but most
current navigation structure comes from the prior. The CBF remains the final
safety mechanism. For a paper about learned subgoals, residual weight should
be ablated and raw SAC should eventually be trained to reliability.

Use weight `1.0` for actor-only evaluation and `0.0` for the pure heuristic.

---

# 13. Training script: `train_policy.py`

## Arguments and mode selection

- `--config`: YAML path;
- `--episodes`: online SAC episodes, excluding demonstrations;
- `--seed`: training seed;
- `--with-cbf`: activate safety filtering while collecting training data;
- `--output`: checkpoint filename;
- `--device`: `auto`, `cpu`, or `cuda`.

Without `--with-cbf`, training uses mode B. With it, training uses mode E.

## `collect_demonstrations()`

Runs the heuristic for complete episodes. Every transition enters replay and
also enters demonstration arrays. The function works for filtered or
unfiltered training because the hierarchical environment controls CBF usage.

## Initial behavior cloning

The script creates 3,500 synthetic teacher samples, combines them with six
real demonstration episodes, and runs 1,000 supervised actor updates. At this
point the critic has not yet learned meaningful Q values.

## Online SAC phase

For each episode the script resets with a new seed, chooses either heuristic or
stochastic actor action, runs the hierarchical step, adds the transition to
replay, and performs SAC updates after replay reaches batch size 64.

Teacher probability begins near 25%, decays over episodes, and remains at least
5%. The imitation loss also decays with total update count. Logs contain
return, success, collision, minimum margin, losses, alpha, and update count.

## Post-training anchoring

Because the supplied validation run is short, the script repeats real
demonstration observations twelve times relative to synthetic ones and runs at
least 600 final behavior-cloning steps. This restores known behavior after
noisy short-run critic updates. It is recorded in checkpoint metadata and
should not be confused with converged long-horizon RL training.

For output `checkpoints/example.pt`, the script also writes:

```text
example.csv   episode log
example.json  metadata and full configuration
example.png   reward and margin curves
```

---

# 14. Nonlinear MPC: `controllers/mpc.py`

## `MPCResult`

Contains first control `(2,)`, predicted states `(horizon+1,5)`, objective,
success flag, backend name, solve time, and diagnostic message.

## `NonlinearMPC.__init__()`

Rejects horizons below ten, allocates previous controls for warm starting, and
tries to build a cached CasADi optimizer. With `backend=auto`, failure to create
CasADi leaves SciPy available.

## `solve()` fallback chain

1. Try CasADi/IPOPT.
2. If it fails, try SciPy SLSQP.
3. If both fail, return a bounded tracking controller.

After a successful solve, the control sequence is shifted and saved as the
next initial guess. `notify_applied_control()` records the command actually
applied after CBF, so the next control-rate penalty begins from physical truth.

## Tracking fallback

`tracking_control()` calculates heading toward the subgoal, reduces desired
speed when heading error is large, and uses proportional speed/yaw feedback.
It is a usability fallback, not equivalent to nonlinear MPC.

## Rollout and objective

`_rollout()` repeatedly calls RK4. `_objective()` penalizes position error,
heading error, desired-speed error, acceleration, angular acceleration, control
change, predicted obstacle overlap, and terminal position error.

Obstacle overlap inside MPC is soft and receives a large penalty. This allows
MPC to return a command when predictions are inconsistent; safety is then
checked independently by CBF.

## SciPy implementation

`_solve_scipy()` flattens ten two-dimensional controls into 20 decision
variables. SLSQP minimizes the rollout objective subject to control bounds,
predicted speed/yaw bounds, and circular obstacle separation. The code checks
constraint feasibility after the solver reports success.

## CasADi/IPOPT implementation

`_CasadiMPC` constructs the nonlinear program once:

```text
states:           5 × 11
controls:         2 × 10
obstacle slacks:  obstacle_count × 10
parameters:       initial state, subgoal, prior control, obstacle states
```

It creates symbolic RK4 equality constraints and bounds. Obstacle j at step k
is predicted as:

```text
position_j + (k+1) × dt × velocity_j
```

Each call inserts current parameters and warm-start guesses, solves with
IPOPT, and converts results back to NumPy.

---

# 15. HOCBF-QP filter: `controllers/cbf.py`

## `SafetyFilterResult`

Stores applied/nominal controls, barrier values, constraint residuals, solver
status, intervention and fallback flags, backend, time, and message.

## Barrier meaning

For robot position `p` and obstacle position `po`:

```text
h = distance(p,po) - robot_radius - obstacle_radius - safety_margin
```

`h>0` is outside the protected region, `h=0` is its boundary, and `h<0` is a
margin violation. Physical collision only occurs after removing the extra
margin.

## Why it is high order

Control is acceleration while h depends on position. Acceleration appears in
the second distance derivative, so the code uses:

```text
h_ddot + (gamma1+gamma2) h_dot + gamma1 gamma2 h >= 0
```

`constraint_matrices()` calculates relative position/velocity, radial speed,
`h_dot`, drift part of `h_ddot`, and the coefficient multiplying forward
acceleration. Dynamic-obstacle rows include a conservative worst-case radial
acceleration allowance.

At the current instant, angular acceleration does not directly appear in this
relative-degree-two distance constraint. The analytic row is therefore like
`[coefficient_for_a, 0]`.

## Predictive steering guard

`_predictive_guard()` rolls the nominal constant control forward, predicts
constant-velocity obstacles, finds closest approach, perturbs each control to
numerically estimate future-position sensitivity, and linearizes future
clearance into another QP row. If the gradient is nearly zero in head-on
geometry, it adds early braking.

This supplies anticipatory steering but is a sampled-data local approximation,
not part of a global continuous-time proof.

## QP and solvers

The QP minimizes weighted squared deviation from MPC subject to barrier rows
and state-dependent actuator bounds.

`_solve_osqp()` converts the objective to OSQP `P,q` form and combines barrier
and box constraints. `_solve_scipy()` solves the same two-variable problem
using SLSQP. `_feasible()` independently checks finite values, bounds, and all
constraint residuals rather than trusting only the solver message.

## Emergency fallback

When no QP candidate is feasible, `emergency_stop()` requests enough
acceleration to stop speed and yaw rate in one sample, clipped to limits. It is
not guaranteed safe if an obstacle walks into a stationary robot. The C
ablation demonstrates this limitation; a stronger version needs a verified
backup invariant set or recursively feasible safety MPC.

---

# 16. Experiment utilities: `experiments.py`

`EpisodeRecord` packages scalar metrics and complete trajectory arrays.

`seed_everything()` seeds NumPy, PyTorch, and CUDA devices.

`run_episode()` resets a hierarchy and selects actions until termination. RL
modes require a policy; C/D pass `None`. It calculates:

| Metric | Definition |
|---|---|
| reward | Sum of episode rewards |
| duration | Control steps × 0.1 s |
| time to goal | Duration for successful episodes only |
| path length | Sum of distances between positions |
| path efficiency | Straight distance/path length; zero on failure |
| minimum margin | Lowest true margin in episode |
| unsafe steps | Steps with negative true margin |
| effort | `dt × sum(control²)` |
| smoothness | Mean squared consecutive-control difference |
| interventions | Commands changed by CBF |
| intervention magnitude | Mean norm of applied minus nominal control |
| failures | MPC/CBF failure counts |
| timing | Mean and 95th-percentile solve time |
| residual | Worst recorded filter-constraint residual |

`summarize()` computes mean and population standard deviation, ignores NaN for
undefined metrics, and converts success/collision means to percentages.

---

# 17. Ablations and plotting: `run_ablations.py`

`load_agent()` constructs SAC, loads a checkpoint, sets actor evaluation mode,
builds the heuristic, and returns the residual deployment policy.

The main loop evaluates A–E with the same seed sequence. A/B use the ordinary
checkpoint; E uses the filter-trained checkpoint; C/D use no policy. The first
episode is retained for representative plots.

`plot_summary()` creates aggregate bars. `plot_trajectories()` compares paths.
`plot_full_method()` shows A path, controls, and margin. `create_animation()`
writes the GIF.

Representative NPZ files can be opened as:

```python
data = np.load("results/dynamic_ablation/trajectory_A.npz")
print(data.files)
trajectory = data["trajectory"]
```

---

# 18. Paired statistics: `analyze_results.py`

Reads episode CSV, separates A/B, sorts by seed, and verifies exact pairing.
It calculates means, paired mean/median differences, and two-sided Wilcoxon
signed-rank p-values. Pairing reduces between-scenario variability because A/B
experience identical crowds. Ten pairs are still insufficient for a strong
publication claim.

---

# 19. Helpers and initializers

`utils/io.py` contains `NumpyJSONEncoder` for NumPy values, `write_json()` for
indented JSON, and `write_csv()` that uses the union of row keys. The union is
needed because demonstration rows lack some SAC loss fields.

`__init__.py` files mark directories as packages and expose convenient public
imports. The root declares version `2.0.0`.

---

# 20. Tests

| File | What it checks |
|---|---|
| `test_dynamics.py` | Derivatives, RK4, clipping, angle wrapping |
| `test_dynamic_environment.py` | Observation size, agent motion, seeded reset |
| `test_cbf.py` | Moving-agent braking, QP feasibility, nonintervention far away |
| `test_mpc.py` | CV prediction, horizon/state/control shapes and bounds |
| `test_hierarchy.py` | A–E switches, frame rotation, pure-MPC goal |
| `test_deployment_policy.py` | Residual blend and action norm |

Run `pytest -q`. Unit tests verify component contracts but do not replace large
randomized closed-loop experiments.

---

# 21. Common modifications

Increase density:

```yaml
dynamic_obstacles:
  count: 5
```

This changes observation size, so old checkpoints will not load.

Increase difficulty:

```yaml
dynamic_obstacles:
  speed: 0.70
  motion_uncertainty: 0.18
  sensing_noise_position: 0.03
  sensing_noise_velocity: 0.05
```

Raw actor versus heuristic ablation:

```yaml
sac:
  deployment_residual_weight: 1.0  # raw SAC
```

Use `0.0` for pure heuristic and intermediate values for residual RL.

Increase MPC horizon:

```yaml
mpc:
  horizon: 20
```

This enlarges the nonlinear program and may violate 10 Hz timing.

Remove the predictive guard for an analytic-HOCBF ablation:

```yaml
cbf:
  predictive_guard_horizon: 0.0
```

Longer training:

```bash
python train_policy.py --config configs/dynamic_crowd.yaml \
  --episodes 500 --seed 17 --output checkpoints/sac_long_run.pt
```

Use multiple independent training seeds for research.

---

# 22. Debugging

**CasADi/OSQP import error:** activate the correct environment and run
`python -c "import casadi, osqp"`. SciPy fallbacks work but can change timing
and trajectories.

**Checkpoint observation mismatch:** obstacle count or observation layout
changed. Retrain or restore the original configuration.

**Many CBF failures:** inspect minimum margin, residual, intervention rate,
nominal/applied controls, opposing obstacle geometry, and actuator limits. Do
not simply ignore failed constraints; investigate backup control and recursive
feasibility.

**Slow MPC:** confirm CasADi is active and inspect mean/p95 timing. GPU normally
does not accelerate IPOPT; it mainly helps PyTorch.

**Poor training return:** check demonstration success, BC loss, critic/actor
losses, replay size, and raw versus residual evaluation. Stochastic training
performance differs from deterministic evaluation.

**Colab files disappear:** copy checkpoints/results to Drive before disconnect.

---

# 23. Recommended reading order

1. `config.py` and YAML;
2. `dynamics.py` and tests;
3. `dynamic_navigation.py`, printing one observation;
4. `hierarchy.py` for timing/handoffs;
5. `mpc.py` for nominal control;
6. `cbf.py` for final filtering;
7. `replay_buffer.py`;
8. `sac.py`, following the six update steps above;
9. `heuristic.py` and `deployment.py` to see what is evaluated;
10. `train_policy.py`;
11. experiment and analysis files.

As a first exercise, reset the environment, print the indexed observation,
request one heuristic action, convert it to a subgoal, and compare MPC nominal
with CBF-applied control. That single walkthrough makes the architecture much
easier to understand than starting with a long training run.

---

# 24. What this code does and does not prove

It demonstrates a modular hierarchy and records the metrics needed to study
it. In the supplied experiment, the filter increased clearance in the learned
subgoal pathway.

It does not prove universal safety because the hard QP can be infeasible, the
predictive row is local, perception/motion models are imperfect, the emergency
stop set is not proven invariant, raw SAC is not independently reliable, and
evaluation is small. Keep these limitations visible when modifying the code or
writing a paper.
