# Safe RL + Unified MPC–HOCBF QP v3.1.0

## Detailed mathematical and module-by-module walkthrough

This document explains every source module in `safe-rl-mpc-unified-qp-v3.1.0(1).zip`, including the mathematical model, optimization problem, reinforcement-learning objectives, code-to-equation mapping, and reasoning behind the architecture.

The project is a hierarchical navigation system:

```mermaid
flowchart TD
    OBS["Goal, robot motion, obstacle observations"]
    HL["Heuristic prior + SAC residual"]
    SG["Local body-frame subgoal"]
    QP["Unified MPC-HOCBF QP"]
    CMD["Acceleration and angular acceleration"]
    ENV["RK4 robot and dynamic crowd"]
    OBS --> HL --> SG --> QP --> CMD --> ENV --> OBS
```

The separation of responsibilities is deliberate:

- The high-level policy answers: **Where should the robot aim locally?**
- MPC answers: **What dynamically feasible sequence of accelerations tracks that waypoint?**
- The HOCBF inequalities answer: **Which accelerations remain compatible with obstacle avoidance?**
- The environment answers: **What actually happens after applying the first command?**

The project does not run MPC and then pass its output through a separate CBF filter. Safe modes assemble tracking, dynamics, limits, and safety into one horizon-wide quadratic program.

---

# Part I — Mathematical foundation

## 1. State, control, frames, and time scales

The robot uses the second-order unicycle state

\[
x=\begin{bmatrix}p_x&p_y&\theta&v&\omega\end{bmatrix}^{\!\top},
\]

where \(p_x,p_y\) are world-frame position, \(\theta\) is heading, \(v\) is forward speed, and \(\omega\) is yaw rate.

The controller input is

\[
u=\begin{bmatrix}a&\alpha\end{bmatrix}^{\!\top},
\]

where \(a\) is longitudinal acceleration and \(\alpha\) is angular acceleration.

Two time scales are used:

1. The unified QP and plant update every \(\Delta t=0.1\) s.
2. One high-level subgoal is held for four low-level updates, so the policy acts every 0.4 s unless the episode ends earlier.

The prediction horizon is \(N=15\), corresponding to 1.5 s.

## 2. Continuous and discrete robot dynamics

The continuous dynamics are

\[
\dot x=f(x,u)=
\begin{bmatrix}
v\cos\theta\\
v\sin\theta\\
\omega\\
a\\
\alpha
\end{bmatrix}.
\]

The first two equations say the robot moves along its heading. The third integrates yaw rate. The final two make acceleration—not velocity—the control input. That matters for the CBF because distance has relative degree two with respect to acceleration.

The discrete transition is fourth-order Runge–Kutta:

\[
k_1=f(x_k,u_k),
\]

\[
k_2=f\!\left(x_k+\frac{\Delta t}{2}k_1,u_k\right),\qquad
k_3=f\!\left(x_k+\frac{\Delta t}{2}k_2,u_k\right),
\]

\[
k_4=f(x_k+\Delta t k_3,u_k),
\]

\[
x_{k+1}=x_k+\frac{\Delta t}{6}(k_1+2k_2+2k_3+k_4).
\]

The implementation wraps \(\theta\) into \([-\pi,\pi)\) and, in the plant, clips \(v\) and \(\omega\) to physical bounds.

## 3. Why a learned subgoal rather than learned motor control?

The SAC action is not \(a\) or \(\alpha\). It is a normalized two-dimensional displacement in the robot body frame.

Given policy action \(a^{RL}=[a_x,a_y]^\top\), the hierarchy clips it to the unit disk:

\[
\bar a=\frac{a^{RL}}{\max(1,\lVert a^{RL}\rVert)}.
\]

It scales by maximum subgoal distance \(d_{sg}=1.35\) m and rotates into the world frame:

\[
R(\theta)=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix},
\]

\[
p_{sg}=p+d_{sg}R(\theta)\bar a.
\]

The waypoint is clipped inside the map.

This division means learning does not need to rediscover actuator bounds, acceleration integration, or collision mechanics. The policy chooses a short-term navigation intention; the model-based controller turns it into feasible control.

## 4. Nonlinear MPC problem before approximation

Conceptually, at time \(t\), MPC would solve

\[
\min_{u_0,\ldots,u_{N-1}}
\sum_{k=0}^{N-1}\left(
\lVert x_k-x_k^{ref}\rVert_Q^2+
\lVert u_k\rVert_R^2+
\lVert u_k-u_{k-1}\rVert_{R_\Delta}^2
\right)
+\lVert x_N-x_N^{ref}\rVert_{Q_N}^2
\]

subject to

\[
x_{k+1}=F_{RK4}(x_k,u_k),
\]

\[
u_{min}\le u_k\le u_{max},
\]

\[
v_{min}\le v_k\le v_{max},\qquad
\omega_{min}\le\omega_k\le\omega_{max},
\]

plus HOCBF inequalities in safe modes.

This is nonlinear because RK4 contains \(v\cos\theta\) and \(v\sin\theta\), the desired heading depends on geometry, and barriers depend quadratically on relative position.

The code avoids a full nonlinear solve at every 0.1 s update. It performs one real-time-iteration sequential quadratic programming step.

## 5. RTI-SQP linearization

Let \((\bar x_k,\bar u_k)\) be the reference trajectory, produced by shifting the previous accepted control sequence. At the first update, a proportional tracker generates it.

The RK4 map is numerically linearized:

\[
\delta x_{k+1}=A_k\delta x_k+B_k\delta u_k,
\]

where

\[
A_k=\left.\frac{\partial F}{\partial x}\right|_{\bar x_k,\bar u_k},
\qquad
B_k=\left.\frac{\partial F}{\partial u}\right|_{\bar x_k,\bar u_k}.
\]

The implementation uses centered finite differences with perturbation \(10^{-5}\):

\[
\frac{\partial F}{\partial x_i}\approx
\frac{F(\bar x+\epsilon e_i,\bar u)-F(\bar x-\epsilon e_i,\bar u)}{2\epsilon}.
\]

The same formula is used for each control component.

## 6. State condensation

Define the complete control-increment vector

\[
\Delta U=
\begin{bmatrix}
\delta u_0^\top&\delta u_1^\top&\cdots&\delta u_{N-1}^\top
\end{bmatrix}^{\!\top}.
\]

Because the measured initial state is fixed, \(\delta x_0=0\). Repeated substitution gives

\[
\delta x_k=S_k\Delta U.
\]

Set \(S_0=0\). If \(E_k\) selects \(\delta u_k\) from \(\Delta U\), then

\[
S_{k+1}=A_kS_k+B_kE_k.
\]

This is condensation: future states no longer need to be decision variables because their dependence on \(\Delta U\) is inserted directly into objective and constraints.

For \(N=15\), nominal modes have only \(2N=30\) control-increment variables.

## 7. Quadratic tracking objective

At stage \(k\),

\[
x_k\approx\bar x_k+S_k\Delta U.
\]

For reference \(x_k^{ref}\), the state cost is

\[
J_{x,k}=(\bar x_k+S_k\Delta U-x_k^{ref})^\top Q
(\bar x_k+S_k\Delta U-x_k^{ref}).
\]

Expanding:

\[
J_{x,k}=\Delta U^\top S_k^\top QS_k\Delta U
+2(\bar x_k-x_k^{ref})^\top QS_k\Delta U+\text{constant}.
\]

Because the solver expects

\[
\frac12z^\top Pz+q^\top z,
\]

the code adds \(2S_k^\top QS_k\) to \(P\) and \(2S_k^\top Q(\bar x_k-x_k^{ref})\) to \(q\).

The reference position is the local subgoal. Desired heading is the angle from predicted position to the subgoal, and desired speed is the smaller of maximum speed and remaining waypoint distance.

The same expansion is used for acceleration effort, angular-acceleration effort, control-rate variation, and terminal position error. Control-rate cost prevents large alternating commands.

## 8. Control and state constraints

The horizon control is

\[
u_k=\bar u_k+E_k\Delta U.
\]

Therefore actuator bounds become

\[
u_{min}-\bar u_k\le E_k\Delta U\le u_{max}-\bar u_k.
\]

The trust region additionally bounds \(\delta u_k\), keeping the one-step linear approximation near its reference.

Predicted speed and yaw rate are

\[
x_{k+1,j}\approx\bar x_{k+1,j}+S_{k+1,j}\Delta U,
\]

so their bounds are linear inequalities too.

## 9. From a CBF to a higher-order CBF

For obstacle center \(c\), robot position \(p\), robot radius \(r_r\), obstacle radius \(r_o\), and margin \(m=0.06\) m, define

\[
R=r_r+r_o+m,\qquad r=p-c,
\]

\[
h(x)=r^\top r-R^2.
\]

The safe set is

\[
\mathcal C=\{x:h(x)\ge0\}.
\]

Squared distance is smooth and avoids a square root. \(h=0\) is the protected-circle boundary and \(h>0\) is outside it.

A relative-degree-one CBF would require

\[
\dot h+\gamma h\ge0.
\]

But input acceleration does not appear in \(h\) or \(\dot h\). It first appears in \(\ddot h\). The barrier has relative degree two and needs a higher-order construction.

## 10. HOCBF derivative derivation

Define heading and normal vectors

\[
e(\theta)=\begin{bmatrix}\cos\theta\\\sin\theta\end{bmatrix},
\qquad
n(\theta)=\begin{bmatrix}-\sin\theta\\\cos\theta\end{bmatrix}.
\]

Robot velocity is \(ve\). If obstacle velocity is \(v_o\), relative velocity is

\[
v_{rel}=ve-v_o.
\]

Then

\[
\dot h=2r^\top v_{rel}.
\]

Robot translational acceleration is

\[
\frac{d}{dt}(ve)=ae+v\dot e=ae+v\omega n.
\]

Assuming constant obstacle velocity over the horizon,

\[
\ddot h=2v_{rel}^\top v_{rel}+2r^\top(ae+v\omega n).
\]

For an unknown dynamic-obstacle acceleration bounded by \(\bar a_o\), the worst line-of-sight contribution obeys

\[
2r^\top(-a_o)\ge-2\lVert r\rVert\bar a_o.
\]

The code therefore uses the robust lower bound

\[
\ddot h_{rob}=2v_{rel}^\top v_{rel}
+2r^\top(ae+v\omega n)-2\lVert r\rVert\bar a_o.
\]

For static obstacles, the last term is omitted.

## 11. Exponential HOCBF recursion

The code defines

\[
\psi_0=h,
\]

\[
\psi_1=\dot h+\gamma_1h,
\]

\[
\psi_2=\dot\psi_1+\gamma_2\psi_1
=\ddot h+(\gamma_1+\gamma_2)\dot h+\gamma_1\gamma_2h.
\]

The intended nested conditions are

\[
h\ge0,\qquad\psi_1\ge0,\qquad\psi_2\ge0.
\]

Interpretation:

- \(h\ge0\): outside the protected circle;
- \(\psi_1\ge0\): not closing too quickly for the remaining clearance;
- \(\psi_2\ge0\): choose acceleration so \(\psi_1\) does not decay too quickly.

The gains \(\gamma_1,\gamma_2>0\) control barrier response. Larger gains change how much approach is tolerated relative to clearance and can demand stronger late braking.

## 12. Linearizing HOCBFs into the QP

At every stage and obstacle, the code evaluates

\[
\phi=\begin{bmatrix}h&\psi_1&\psi_2\end{bmatrix}^{\!\top}
\]

and obtains numerical gradients

\[
G_x=\frac{\partial\phi}{\partial x},
\qquad
G_u=\frac{\partial\phi}{\partial u}.
\]

Using \(\delta x_k=S_k\Delta U\) and \(\delta u_k=E_k\Delta U\),

\[
\phi(x_k,u_k)\approx
\bar\phi_k+(G_xS_k+G_uE_k)\Delta U.
\]

The linearized barrier row is

\[
(G_xS_k+G_uE_k)\Delta U+s_{kij}\ge-\bar\phi_{kij},
\]

where \(i\) indexes obstacles and \(j\in\{h,\psi_1,\psi_2\}\).

At \(k=0\), the \(\psi_2\) row has no slack because it constrains the input applied now. Initial \(h\)/\(\psi_1\), and all future rows, may use nonnegative slack. Slack is penalized:

\[
J_s=w_s\sum s_{kij}^2,\qquad w_s=20000.
\]

Slack avoids an unusable QP when the state already violates a nested condition or the local model is inconsistent. It also removes a formal safety guarantee.

## 13. QP size and scaling

Let \(n_o\) be total obstacle count. Nominal modes have

\[
n_z=2N=30
\]

variables. Safe modes have

\[
n_z=2N+3Nn_o.
\]

With six obstacles, \(n_z=300\). With ten, \(n_z=480\).

There are four ordinary rows per stage: two control and two state rows. Safe modes add \(3Nn_o\) barrier rows and the same number of slack-positivity rows. Six obstacles produce 600 total rows; ten produce 960. This explains why dense-scenario QP time rises sharply even though the neural network remains small.

## 14. Final unified QP and fallback

The solver receives

\[
\min_z\frac12z^\top Pz+q^\top z
\quad\text{subject to}\quad l\le Az\le u.
\]

Here \(z=[\Delta U;s]\) in safe modes and \(z=\Delta U\) otherwise. OSQP solves the sparse convex QP. A small diagonal regularization improves conditioning.

After solving, the code adds \(\Delta U\) to the reference, reruns nonlinear RK4, evaluates nonlinear HOCBF diagnostics, returns the first input, and shifts the horizon. If solving fails, bounded braking is returned. Emergency braking is pragmatic fallback behavior, not an invariance proof.

## 15. Reinforcement-learning formulation

The high-level process is a Markov decision process

\[
(\mathcal S,\mathcal A,P,r,\gamma).
\]

The observation contains goal geometry, robot motion, and obstacle slots. The action is the 2-D subgoal direction. One RL transition includes four MPC/plant updates. The discount factor is \(\gamma=0.99\).

The low-level controller is part of the RL transition dynamics: the policy learns the consequences of recommending subgoals to MPC, not raw robot dynamics alone.

## 16. Observation mathematics

Let sensor range be \(d_s=4.5\) m. Goal displacement in body coordinates is

\[
g_b=R(\theta)^\top(g-p).
\]

The first two entries are \(g_b/d_s\). Speed and yaw rate are normalized by their maxima.

For obstacle \(i\),

\[
r_{i,b}=R(\theta)^\top(c_i-p)/d_s.
\]

Physical clearance is

\[
d_i=\lVert c_i-p\rVert-r_r-r_i,
\]

and the feature is \(d_i/d_s\). Relative velocity is rotated into the body frame and normalized. A binary flag marks moving obstacles. Slots are sorted by distance.

## 17. SAC stochastic policy

The actor is a 192-by-192 ReLU MLP. Given observation \(s\), it outputs mean \(\mu_\theta(s)\) and clipped log standard deviation \(\log\sigma_\theta(s)\).

Sampling uses

\[
\epsilon\sim\mathcal N(0,I),\qquad
z=\mu_\theta(s)+\sigma_\theta(s)\odot\epsilon,
\]

\[
a=\tanh z.
\]

The `tanh` bounds action components. Reparameterization permits gradients through samples. The corrected log density is

\[
\log\pi_\theta(a|s)=
\log\mathcal N(z;\mu_\theta,\sigma_\theta)
-\sum_j\log(1-a_j^2+\epsilon).
\]

Deterministic evaluation uses \(a=\tanh\mu_\theta(s)\).

## 18. Twin critics and Bellman target

Two critics \(Q_{\phi_1},Q_{\phi_2}\) reduce overestimation. For replay transition \((s,a,r,s',d)\), sample \(a'\sim\pi_\theta(\cdot|s')\) and form

\[
y=r_{scale}r+gamma(1-d)
\left[
\min_{i=1,2}\bar Q_{\phi_i}(s',a')
-\alpha\log\pi_\theta(a'|s')
\right].
\]

The code uses \(r_{scale}=0.1\). Critic loss is

\[
J_Q=\mathbb E\left[
(Q_{\phi_1}(s,a)-y)^2+(Q_{\phi_2}(s,a)-y)^2
\right].
\]

## 19. SAC actor, imitation, and temperature objectives

The maximum-entropy actor minimizes

\[
J_\pi=\mathbb E\left[
\alpha\log\pi_\theta(a|s)-\min_iQ_{\phi_i}(s,a)
\right].
\]

During online training, the code adds

\[
J_{imit}=\left\lVert\tanh\mu_\theta(s_D)-a_D\right\rVert_2^2,
\]

\[
J_{actor}=J_\pi+\lambda_tJ_{imit}.
\]

The imitation weight starts at 3.0, decays with update count, and has a 5% floor.

The entropy coefficient is positive because \(\alpha=e^{\log\alpha}\). Its loss is

\[
J_\alpha=-\mathbb E\left[
\log\alpha\left(\log\pi_\theta(a|s)+\mathcal H_{target}\right)
\right],
\]

with target entropy \(-2\), matching the 2-D action space.

Target critics use Polyak averaging:

\[
\bar\phi\leftarrow(1-\tau)\bar\phi+\tau\phi,
\qquad\tau=0.005.
\]

## 20. Demonstration curriculum

The policy does not start from random SAC behavior:

1. Six heuristic episodes populate replay and demonstrations.
2. The heuristic labels 3,500 synthetic observations.
3. The actor receives 1,000 behavior-cloning updates.
4. Online SAC begins.
5. A decaying teacher probability chooses the heuristic directly:

\[
p_{teacher}(e)=\max\left(0.05,0.25\left(1-\frac{e}{E}\right)\right).
\]

6. SAC actor updates retain decaying imitation loss.
7. At least 600 final cloning steps re-anchor the actor.

This is demonstration-regularized SAC. Good behavior after few online episodes cannot be attributed to SAC alone.

## 21. Heuristic expert and deployed residual

The heuristic evaluates angular offsets

\[
\Delta\theta\in\{0,\pm0.38,\pm0.72,\pm1.02\}.
\]

For candidate direction \(d\) and goal direction \(d_g\), its initial score is approximately

\[
S(d)=1.8d^\top d_g-0.20\Delta\theta^2.
\]

It predicts 12 future interaction points, penalizes low clearance more strongly for dynamic obstacles, and prefers yielding behind lateral crossers.

Deployment blends heuristic and SAC:

\[
a_{deploy}=(1-\beta)a_{prior}+\beta a_{SAC},
\qquad\beta=0.10.
\]

Thus \(a_{deploy}=0.9a_{prior}+0.1a_{SAC}\), followed by unit-disk projection. This stabilizes short-trained actors but makes the evaluated policy a hybrid rather than standalone SAC.

## 22. Reward function

Let \(d_t\) be goal distance and \(\Delta d_t=d_t-d_{t+1}\). The low-level reward is

\[
r_t=10\Delta d_t-0.07-0.012u_t^\top u_t
+120\mathbf1_{success}-120\mathbf1_{collision\;or\;out}.
\]

There is no explicit safety-margin reward in the active environment. Safety behavior enters through demonstrations, controller interaction, termination penalties, and HOCBF constraints.

---

# Part II — Every module and how it works

## 23. `safe_rl_mpc/config.py`

This module defines:

- `RobotConfig`: sample time, size, velocity and acceleration limits.
- `MPCConfig`: horizon, solver, tracking weights, slack, HOCBF gains, trust regions, tolerances.
- `CBFConfig`: clearance and obstacle-acceleration uncertainty.
- `DynamicObstacleConfig`: count, radius, speed, behavior, uncertainty, sensing noise.
- `EnvironmentConfig`: map, start/goal, obstacles, timing, rewards.
- `SACConfig`: networks, replay, learning rates, entropy, imitation, deployment blend.
- `SystemConfig`: the complete nested configuration.

`load_config()` starts from defaults, reads YAML, and recursively updates only valid fields. Unknown keys fail immediately. This prevents silent experiment-configuration mistakes.

Audit detail: the unified QP uses `mpc.cbf_gamma1` and `mpc.cbf_gamma2`. Several legacy `CBFConfig` fields remain declared but are inactive.

## 24. `safe_rl_mpc/dynamics.py`

- `wrap_angle()`: maps angles to \([-\pi,\pi)\).
- `continuous_dynamics()`: evaluates \(f(x,u)\).
- `rk4_step()`: integrates one sample and optionally clips plant speed/yaw rate.
- `body_to_world()`: applies \(R(\theta)\).
- `world_to_body()`: applies \(R(\theta)^\top\).

The controller predicts with RK4 but no internal clipping, then constrains predicted \(v,\omega\) in the QP. The environment uses clipping. This avoids hiding predicted limit violations.

## 25. `safe_rl_mpc/envs/dynamic_navigation.py`

### `MotionObstacle`

Stores position, velocity, radius, dynamic flag, behavior, origin, phase, and speed. `predicted_position()` implements

\[
\hat c(t+\tau)=c(t)+\tau v_o(t).
\]

### `DynamicNavigationEnv`

`reset()` reconstructs seeded initial perturbations and moving obstacles, then clears histories. `perceived_obstacles()` adds position and velocity measurement noise to copies of true obstacles.

`observation()` constructs the normalized vector. `step()` clips control, advances robot and obstacles, checks collision/margin/success/bounds, calculates reward, appends histories, and returns the next observation.

`clearances(False)` measures physical clearance. `clearances(True)` subtracts 0.06 m. Therefore a negative safety margin does not necessarily mean physical collision.

Crossing obstacles move laterally and reflect at map boundaries. Sinusoidal obstacles oscillate in y with an uncertain x component. The controller nevertheless uses constant-velocity extrapolation.

## 26. `safe_rl_mpc/controllers/unified_qp.py`

This is the core controller.

### `MPCResult`

Returns first control, nonlinear predicted states, objective, success/backend/message, timing, feasibility, maximum slack, and current/predicted residuals.

### `hocbf_terms()`

Implements exactly \([h,\psi_1,\psi_2]\). The obstacle-acceleration bound applies only to dynamic obstacles.

### `UnifiedMPCQP`

`tracking_control()` produces the initial reference, not the final command. `solve()` performs reference shifting, nonlinear rollout, dynamics linearization, sensitivity condensation, QP assembly, solve, corrected nonlinear rollout, diagnostics, and warm-start acceptance.

`_reference_controls()` and `_accept()` shift the horizon:

\[
\bar U_{t+1}=\begin{bmatrix}u_{1|t}&\cdots&u_{N-1|t}&u_{N-1|t}\end{bmatrix}.
\]

`_linearize_dynamics()` computes 25 entries of \(A_k\) and 10 of \(B_k\) by centered differences. `_condensed_sensitivities()` constructs \(S_k\).

`_add_quadratic()` converts

\[
\lVert Mz+b\rVert_W^2
\]

by adding \(2M^\top WM\) to \(P\) and \(2M^\top Wb\) to \(q\).

`_build_qp()` creates variables, costs, bounds, HOCBF rows, and slack positivity. `_linearize_hocbf()` computes the seven required derivative columns numerically.

`_solve_qp()` uses OSQP; SciPy is only an import-availability fallback. It verifies constraint violation. `_minimum_actual_hocbf()` and `_current_hocbf_residual()` are post-solve diagnostics. `_emergency_stop()` commands clipped braking toward zero speed and yaw rate.

## 27. `safe_rl_mpc/hierarchy.py`

`HierarchyMode` carries `use_rl` and `use_cbf`. Modes are:

| Mode | RL subgoal | Embedded HOCBF |
|---|---:|---:|
| A | Yes | Yes |
| B | Yes | No |
| C | No | Yes |
| D | No | No |
| E | Yes | Yes |

A and E differ only through checkpoint choice in evaluation.

`HierarchicalNavigationEnv` constructs plant and QP. `action_to_subgoal()` handles unit-disk clipping, scaling, rotation, and world bounds. `step()` holds the subgoal for four low-level cycles. Each cycle perceives obstacles, solves the QP, logs diagnostics, applies the returned input directly, advances the plant, and updates the warm start.

There is no downstream intervention. `nominal_controls` and `applied_controls` are equal; intervention fields are backward-compatible metrics.

## 28. `safe_rl_mpc/rl/sac.py`

`mlp()` builds ReLU networks. `Actor` has a shared trunk and separate mean/log-standard-deviation heads. `Critic` concatenates state and action before two independent Q networks.

`SACAgent.__init__()` selects CUDA when available, builds actor/critic/targets, freezes target gradients, creates Adam optimizers, and initializes trainable \(\log\alpha\).

`act()` uses stochastic sampling during collection and \(\tanh\mu\) during deterministic evaluation. `update()` performs replay sampling, entropy-regularized target calculation, critic update, actor/imitation update, temperature update, and Polyak update.

`behavior_clone()` updates only the actor against heuristic labels. `save()` stores dimensions, weights, temperature, and metadata. `load()` rejects dimension mismatch.

## 29. `safe_rl_mpc/rl/replay_buffer.py`

This fixed-capacity circular buffer stores

\[
(s_t,a_t,r_t,s_{t+1},d_t).
\]

When full, it overwrites oldest entries. Uniform seeded sampling breaks temporal correlation and reuses experience. Float32 storage keeps memory bounded.

## 30. `safe_rl_mpc/rl/heuristic.py`

This is demonstration expert and deployment prior. It parses the obstacle-slot observation, estimates radius from distance and clearance, reconstructs approximate velocity, scores candidate directions, and returns the best unit vector.

`synthetic_dataset()` samples random goals, robot motion, obstacle features, and labels them with the same policy.

Audit issue: the heuristic hard-codes `4.5`, `1.05`, `1.35`, and `0.16 / 4.5`. The QP margin is 0.06 m, so the teacher/prior prefers roughly 16 cm. It should be configuration-driven in a paper release.

## 31. `safe_rl_mpc/rl/deployment.py`

`ResidualSACSubgoalPolicy` blends heuristic and SAC and bounds the norm. When checkpoint observation size differs from current environment size, only SAC input is adapted; the heuristic still sees all obstacles.

## 32. `safe_rl_mpc/scenarios.py`

`ScenarioDefinition` stores ID, description, overrides, and seed offset. `_merge_dataclass()` validates overrides. `apply_scenario()` deep-copies base config. `load_scenario_suite()` validates YAML and unique IDs.

`adapt_policy_observation()` preserves four global entries. With too many obstacles, it keeps nearest slots; with too few, it pads

```text
[2.5, 2.5, 2.5, 0, 0, 0]
```

as a far stationary object.

This is compatibility adaptation, not permutation invariance or dense-crowd training. MPC/HOCBF still receives every obstacle.

## 33. `safe_rl_mpc/experiments.py`

`EpisodeRecord` stores metrics and complete arrays. `seed_everything()` seeds NumPy, CPU PyTorch, and CUDA.

`run_episode()` performs deterministic evaluation and calculates:

\[
J_u=\Delta t\sum_t\lVert u_t\rVert_2^2,
\]

\[
J_{smooth}=\frac{1}{T-1}\sum_{t=1}^{T-1}\lVert u_t-u_{t-1}\rVert_2^2.
\]

For successful episodes, path efficiency is

\[
\eta=100\frac{d_{straight}}{\max(d_{path},d_{straight})}.
\]

Failed episodes get zero efficiency. It also reports mean/p95 QP time, failures, margins, residuals, slack, and relaxed-step counts.

`summarize()` computes finite-value population means and standard deviations. Failures remain included.

## 34. `safe_rl_mpc/utils/io.py`

`NumpyJSONEncoder` converts NumPy values into JSON-compatible values. `write_json()` and `write_csv()` create parent directories and write deterministic artifacts. CSV fields are the union of row keys in first-seen order.

## 35. Package `__init__.py` files

These expose selected public classes. The top-level module reports `__version__ = "3.0.0"`, while `pyproject.toml` reports 3.1.0. That is a metadata inconsistency; the archive and project package metadata correspond to v3.1.0.

## 36. `train_policy.py`

Without `--with-cbf`, collection uses mode B. With it, collection uses mode E.

`collect_demonstrations()` runs the heuristic, stores replay transitions, and records success/collision/margin. Main training performs synthetic plus real cloning, online SAC with teacher mixing and imitation, post-training cloning, checkpoint/metadata/log saving, and plotting.

`--episodes` counts online SAC episodes only—not demonstrations or gradient steps.

## 37. `run_ablations.py`

This performs A–E paired comparison. Every mode receives

\[
seed_j=seed_{base}+j.
\]

Reset reconstructs the same crowd for that seed. A/B load the ordinary checkpoint, E the safe-collection checkpoint, and C/D none.

Outputs include episode/summary tables, metadata, compressed trajectories, bar chart, trajectory panels, detailed A diagnostics, and an A GIF.

## 38. `simulate_scenarios.py`

This evaluates one mode over named scenarios. It reads checkpoint input size before actor construction, enabling a six-slot actor in differently sized crowds.

For each scenario it applies independent overrides, constructs the correct obstacle-count QP, adapts the policy if required, runs seeds, stores every metric, saves representative raw data, aggregates, and renders plots/GIFs.

## 39. `analyze_results.py`

This compares A and B. It sorts by seed and checks exact pairing. For metric \(m\):

\[
d_j=m_{A,j}-m_{B,j}.
\]

It reports means, mean/median paired difference, and two-sided Wilcoxon signed-rank p-value. Wilcoxon does not require normal differences. With only five nonzero pairs, the smallest possible two-sided exact p-value is 0.0625.

## 40. Configuration and packaging files

`configs/dynamic_crowd.yaml` is the active reproducibility setup: horizon 15, 0.1 s, OSQP auto-selection, 6 cm margin, three static and three dynamic obstacles, sensing noise, six demonstrations, 1,000 initial BC steps, and 10% SAC residual.

`configs/scenario_suite.yaml` defines:

| Scenario | Static | Dynamic | Stressor |
|---|---:|---:|---|
| `nominal_mixed` | 3 | 3 | Base condition |
| `static_slalom` | 6 | 0 | Geometry without motion uncertainty |
| `dense_mixed` | 4 | 6 | Ten obstacles and QP scaling |
| `fast_crossing` | 3 | 5 | 0.8 m/s cross traffic |
| `noisy_uncertain` | 3 | 4 | Larger model and sensor errors |

`pyproject.toml` defines Python 3.10+, version 3.1.0, dependencies, optional pytest, package discovery, and test paths. `requirements.txt` provides a plain dependency list.

## 41. Test modules

- `test_dynamics.py`: straight-line dynamics, RK4, speed clipping, angle wrapping.
- `test_dynamic_environment.py`: observation shape, moving agents, seed reproducibility.
- `test_deployment_policy.py`: residual blend and unit-disk bound.
- `test_hierarchy.py`: A–E switches, HOCBF enabling, body-frame rotation, final-goal modes.
- `test_mpc.py`: 15-stage OSQP output, braking for an approaching obstacle, stage-zero \(\psi_2\), no slack in nominal mode.
- `test_scenarios.py`: independent overrides, truncation/padding, supplied scenario IDs.

There are 14 test functions. The latest archived log reports 14 passed and three OSQP pending-deprecation warnings.

---

# Part III — End-to-end reasoning

## 42. One online decision, step by step

Assume mode A.

1. Environment builds observation \(s_t\).
2. Heuristic calculates \(a_{prior}\).
3. SAC calculates \(a_{SAC}=\tanh\mu(s_t)\).
4. Deployment forms \(a_t=0.9a_{prior}+0.1a_{SAC}\).
5. Hierarchy converts \(a_t\) to world waypoint \(p_{sg}\).
6. Waypoint is held for four low-level samples.
7. Each sample supplies noisy obstacle estimates.
8. Controller shifts prior horizon and rolls through RK4.
9. It computes \(A_k,B_k,S_k\).
10. It constructs tracking, effort, rate, terminal, bounds, and HOCBF rows.
11. OSQP solves for \(\Delta U\) and slack.
12. Controller forms \(U=\bar U+\Delta U\).
13. It returns \(u_0=[a_0,\alpha_0]\).
14. Plant applies \(u_0\), moves obstacles, computes reward, and checks termination.
15. After four samples, a new policy action is requested.

## 43. Why components complement one another

Goal-directed MPC can choose a poor reference in crowds. HOCBF rows restrict unsafe acceleration but cannot always create a good route when the reference points through dense interaction. That is why C can improve over D yet still fail.

The high-level layer changes reference geometry: pass left, yield behind, or temporarily move away from the goal. This can make local safety feasible. Conversely, waypoint choice alone cannot enforce actuator-consistent clearance every 0.1 s. The unified QP handles execution.

The hypothesis is:

> Interaction-aware subgoals give the optimizer a viable local intention, while embedded HOCBF constraints make execution of that intention safer.

## 44. What A–E comparisons mean

| Comparison | Question |
|---|---|
| A vs B | Effect of embedded HOCBF with the same residual policy |
| C vs D | Effect of HOCBF without learned subgoals |
| A vs C | Value of crowd-aware subgoals under the safe QP |
| B vs D | Value of subgoals without embedded safety |
| E vs A | Effect of HOCBF exposure during data collection |

E versus A is not cleanly established by the short archived training because checkpoints use different randomness and very few episodes.

## 45. Safety claim boundary

Classical continuous-time HOCBF theory can prove forward invariance under exact dynamics, continuous enforcement, initially valid nested sets, and feasible hard constraints.

This implementation instead uses:

- discrete numerical linearization;
- one SQP iteration;
- slack on future constraints;
- approximate obstacle prediction;
- noisy sensing;
- emergency braking after failure;
- possible initial nested-set violation.

Therefore the correct claim is empirical safety improvement, not universal collision avoidance.

---

# Part IV — Running and studying the implementation

## 46. Install and test

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
pytest -q
```

Latest archived result:

```text
14 passed, 3 warnings
```

## 47. Reproduce A–E validation

```bash
python run_ablations.py \
  --config configs/dynamic_crowd.yaml \
  --policy checkpoints/sac_unfiltered.pt \
  --filter-policy checkpoints/sac_unified_filter_trained.pt \
  --episodes 5 \
  --seed-base 7100 \
  --device auto \
  --output-dir results/reproduced_ablation
```

Supplied results:

| Mode | Success | Collision | Mean minimum margin | Mean QP time |
|---|---:|---:|---:|---:|
| A | 100% | 0% | 0.188 m | 30.31 ms |
| B | 80% | 20% | 0.087 m | 5.27 ms |
| C | 40% | 60% | 0.049 m | 36.03 ms |
| D | 20% | 80% | -0.046 m | 5.39 ms |
| E | 100% | 0% | 0.151 m | 29.76 ms |

Five episodes are preliminary evidence, not statistical confirmation.

## 48. Scenario stress tests and GIFs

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

Outputs include episode CSV, summary CSV/JSON, metrics plot, trajectory plot, per-scenario GIFs, and compressed raw arrays.

## 49. Train ordinary and HOCBF-exposed policies

```bash
# Ordinary MPC during collection
python train_policy.py \
  --episodes 1000 \
  --seed 101 \
  --device cuda \
  --output checkpoints/sac_seed101_1000.pt

# Embedded HOCBF active during collection
python train_policy.py \
  --episodes 1000 \
  --seed 101 \
  --with-cbf \
  --device cuda \
  --output checkpoints/sac_safe_seed101_1000.pt
```

CUDA accelerates actor/critic work. QP, finite differences, environment, and rendering remain CPU-bound.

## 50. Recommended source-reading order

Controller mathematics:

1. `safe_rl_mpc/dynamics.py`
2. `unified_qp.py::hocbf_terms`
3. `UnifiedMPCQP.solve()`
4. `_condensed_sensitivities()`
5. `_build_qp()`
6. `_solve_qp()`

RL:

1. `dynamic_navigation.py::observation()`
2. `heuristic.py`
3. `sac.py`
4. `train_policy.py`
5. `deployment.py`

End-to-end:

1. `hierarchy.py`
2. `experiments.py`
3. `run_ablations.py`
4. `scenarios.py`
5. `simulate_scenarios.py`

## 51. Code-audit findings

1. Teacher/prior hard-codes a 16 cm preference while QP/evaluator use 6 cm.
2. Deployment is 90% heuristic and 10% SAC.
3. `safe_rl_mpc.__version__` says 3.0.0 while package metadata says 3.1.0.
4. Some legacy configuration fields are inactive.
5. Future HOCBF slack invalidates hard-safety claims.
6. One local SQP iteration can be inaccurate.
7. Dense ten-obstacle QPs can exceed the 100 ms control period.
8. Scenario adaptation truncates only SAC slots; it is not dense-crowd retraining.
9. The included E checkpoint has only five online SAC episodes.
10. `run_paper_experiments.py` is not in this v3.1.0 archive.

## 52. Final interpretation

The code implements

\[
\text{heuristic/SAC subgoal}
\longrightarrow
\text{local nonlinear reference}
\longrightarrow
\text{linearized condensed MPC-HOCBF QP}
\longrightarrow
\text{first acceleration command}.
\]

RL and HOCBF solve different problems. SAC helps choose a useful local direction. MPC translates it into dynamically feasible motion. HOCBF inequalities restrict motion according to relative position, velocity, and acceleration authority. The system works best when the policy proposes a reference that does not force the local optimizer into an impossible safety/goal conflict.

That explains both the improvement over pure MPC-HOCBF in the supplied trials and the lack of a formal guarantee: better high-level intent improves local feasibility, but approximate prediction, soft future constraints, and finite control authority remain fundamental limitations.
