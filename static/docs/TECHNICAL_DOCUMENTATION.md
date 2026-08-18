# Technical documentation: hierarchical safe RL-MPC navigation

**Version:** 1.0  
**Implementation:** Python 3.10+  
**Nominal architecture:** SAC subgoal policy -> nonlinear MPC -> HOCBF-QP -> differential-drive plant

## 1. Executive summary and design position

This project implements the requested hierarchy without changing the role of
any layer. A PyTorch Soft Actor-Critic (SAC) agent recommends a two-dimensional
local waypoint. A nonlinear model-predictive controller (NMPC) turns that
waypoint into linear and angular acceleration. A control-barrier-function
quadratic program (CBF-QP) is the last authority before the plant and minimally
changes the nominal acceleration when necessary. The simulated plant uses the
same second-order unicycle model as the Subgoal Recommendation Policy paper,
including linear and angular inertia.

The division of responsibility is deliberate:

- SAC reasons at a slower rate about nonlocal direction and long-term reward.
- NMPC handles short-horizon nonlinear dynamics, actuator/state constraints,
  smoothness, and anticipatory steering around obstacles.
- The CBF-QP is a small, auditable safety filter. It does not optimize task
  reward and does not trust the learned policy.
- The plant independently checks collision and logs safety margins.

This differs from the original GO-MPC software in two practical ways. First,
the implementation is modern, dependency-isolated Python and does not require
the missing FORCESPRO-generated module. Second, collision avoidance is not
left only to finite-penalty NMPC constraints: every applied command passes
through a hard CBF admissibility check.

The word “guarantee” must be scoped. The mathematical forward-invariance
argument applies under model, state-estimation, actuation, feasibility, and
sampling assumptions listed in Section 7. The included simulations verify
those assumptions for their test map. They do not certify arbitrary hardware.

## 2. Architecture and data flow

```mermaid
flowchart TD
    S["State and obstacle observation"] --> A["SAC actor"]
    A --> G["Body displacement to world subgoal"]
    G --> M["NMPC tracking optimization"]
    M --> U["Nominal acceleration"]
    U --> Q["HOCBF quadratic program"]
    S --> Q
    Q --> P["RK4 robot plant"]
    P --> S
```

At one high-level step, the actor emits a normalized action
$a^{RL}\in[-1,1]^2$. Its norm is clipped to one, scaled by the maximum subgoal
distance, rotated from the robot body frame into the world frame, and added to
the current position:

$$
p_{sg}=p+R(\theta)\,d_{sg}\,
\frac{a^{RL}}{\max(1,\lVert a^{RL}\rVert_2)}.
$$

The subgoal is held for five low-level control periods by default. At every
period, not merely once per subgoal, NMPC is re-solved, the CBF-QP filters its
first command, and only the filtered command is integrated. The filtered
command is fed back to NMPC for the next control-rate penalty, preventing the
optimizer from pretending that an unsafe nominal command was applied.

The important software interfaces are compact:

| Component | Input | Output | Failure behavior |
|---|---|---|---|
| SAC actor | 13-D normalized observation | 2-D normalized displacement | Checkpoint validation; heuristic baseline is separate |
| Subgoal transform | displacement, pose | absolute $(x,y)$ waypoint | Norm and world-bound clipping |
| NMPC | state, waypoint, fixed obstacles | nominal $[a,\alpha]$, prediction | SciPy fallback; then bounded tracking control |
| CBF-QP | state, nominal control, obstacles | filtered $[a,\alpha]$, residuals | SciPy fallback; then emergency braking |
| Plant | filtered control | next state, reward, termination, diagnostics | Collision/out-of-bounds termination |

## 3. Robot and environment model

### 3.1 Continuous and discrete dynamics

The state and input are

$$
x=[p_x,p_y,\theta,v,\omega]^\top,\qquad
u=[a,\alpha]^\top,
$$

where $a$ is linear acceleration and $\alpha$ is angular acceleration. The
continuous dynamics are

$$
\dot p_x=v\cos\theta,\quad
\dot p_y=v\sin\theta,\quad
\dot\theta=\omega,\quad
\dot v=a,\quad
\dot\omega=\alpha.
$$

The simulator and both NMPC backends use fixed-step fourth-order Runge-Kutta
integration with $\Delta t=0.1$ s. Heading is wrapped to $[-\pi,\pi)$ after a
plant step. Speed, yaw rate, and actuator limits are configured centrally.
The default limits are $0\le v\le1.0$ m/s,
$|\omega|\le1.8$ rad/s, $-2.5\le a\le1.5$ m/s², and
$|\alpha|\le3.0$ rad/s².

### 3.2 Obstacles and collision semantics

An obstacle is a circle with center $p_o$ and physical radius $r_o$. The robot
is a circle of radius $r_r=0.25$ m. A physical collision occurs when

$$
\lVert p-p_o\rVert_2-r_r-r_o\le0.
$$

The safety set adds a configurable margin $m_s=0.18$ m. Thus a zero CBF value
still leaves 0.18 m of physical clearance. The default map contains three
obstacles and a goal at $(6,0)$ m. Reset can perturb initial lateral position
and heading for evaluation across nearby initial states.

### 3.3 RL observation and reward

The observation is intentionally small and sensor-like. It contains the goal
vector in the body frame, normalized speed and yaw rate, and three values for
each obstacle sorted by distance: body-frame relative $x$, relative $y$, and
physical clearance. Relative positions and clearances are divided by the
sensor range. With three obstacles, the observation dimension is 13.

The low-level reward combines progress, time, and effort:

$$
r_t=w_p(d_{t-1}-d_t)-w_{step}-w_u\lVert u_t\rVert_2^2
-w_f\mathbf{1}_{filter}+r_{goal}-r_{collision}.
$$

Progress shaping is potential-based in spirit: movement toward the final goal
is positive even though the low-level controller tracks an intermediate
waypoint. Goal and collision terms dominate the smaller shaping terms. Logged
reward is unscaled; the SAC target uses `reward_scale=0.1` to keep early critic
targets numerically well conditioned.

## 4. Soft Actor-Critic subgoal recommender

### 4.1 Algorithm

SAC was chosen instead of reproducing the legacy PPO implementation because it
is sample-efficient for continuous actions, naturally stochastic during
training, and has a deterministic mean action for evaluation. The policy is a
tanh-squashed diagonal Gaussian. Two independent critics reduce positive
bias. Target critics are updated by Polyak averaging.

For replay tuple $(s,a,r,s',d)$, the critic target is

$$
y=\rho r+\gamma(1-d)
\left[\min_{i\in\{1,2\}}Q_{\bar\phi_i}(s',a')
-\eta\log\pi_\theta(a'|s')\right],
$$

where $a'\sim\pi_\theta(\cdot|s')$, $\rho$ is the reward scale, and $\eta$ is
the learned entropy temperature. Each critic minimizes mean squared Bellman
error. The actor minimizes

$$
J_\pi=\mathbb{E}
\left[\eta\log\pi_\theta(a|s)-\min_i Q_{\phi_i}(s,a)\right].
$$

The target entropy is -2, matching the action dimension. Actor and critics use
two 256-unit ReLU layers. Learning rates are $3\times10^{-4}$.

### 4.2 Supervised-to-RL curriculum

Pure random subgoals are safe because of the filter but inefficient: the robot
often learns to stop rather than navigate. The original Subgoal Recommendation
Policy work also uses an optimization-informed supervised phase before policy
optimization. Here, a deterministic potential-field subgoal policy supplies a
configurable curriculum:

1. Synthetic observations provide a cheap actor initialization.
2. The first three default episodes execute the heuristic in the complete
   NMPC-CBF environment and enter those transitions into replay.
3. Actual observation/action pairs provide a short DAgger-style imitation
   refresh.
4. SAC updates begin from replay; an imitation term decays to zero over 10,000
   high-level steps so the actor can ultimately improve beyond the heuristic.

This is not a hidden controller at evaluation: `evaluate.py --policy sac`
uses only the deterministic SAC actor, NMPC, and CBF. Demonstration episodes
are identified in the metrics CSV. `--no-bc` disables the curriculum for an
ablation.

### 4.3 Training implementation

Replay storage is preallocated NumPy memory. Checkpoints contain actor, both
critics, target critics, entropy temperature, dimensions, and episode
metadata. The training loop logs reward, success, collisions, minimum barrier
margin, interventions, solver failures, timing, losses, and entropy. It writes
intermediate checkpoints every 25 episodes and always writes `final.pt`.

For publishable results, the supplied 12-episode run is only a software
verification. A scientific study should train at least several hundred
episodes over multiple seeds, reserve unseen maps, and report confidence
intervals rather than a single best checkpoint.

## 5. Nonlinear model-predictive control

### 5.1 Optimization problem

For horizon $N\in[10,20]$, NMPC solves

$$
\begin{aligned}
\min_{x_{0:N},u_{0:N-1},\epsilon}\quad
&\sum_{k=0}^{N-1}\big(
w_p\lVert p_k-p_{sg}\rVert^2
w_\theta e_{\theta,k}^2
w_v(v_k-v_{des,k})^2\\
&\qquad +w_a a_k^2+w_\alpha\alpha_k^2
w_{\Delta u}\lVert u_k-u_{k-1}\rVert^2
w_\epsilon\lVert\epsilon_k\rVert^2\big)\\
&+w_N\lVert p_N-p_{sg}\rVert^2\\
\text{s.t.}\quad
&x_0=x(t),\qquad x_{k+1}=F_{RK4}(x_k,u_k),\\
&u_{min}\le u_k\le u_{max},\\
&v_{min}\le v_k\le v_{max},\quad
\omega_{min}\le\omega_k\le\omega_{max},\\
&\lVert p_k-p_o^i\rVert^2+\epsilon_{i,k}
\ge(r_r+r_o^i+m_p)^2,\quad\epsilon_{i,k}\ge0.
\end{aligned}
$$

$e_\theta$ is the wrapped error between robot heading and the direction to the
subgoal. Desired speed decreases near the waypoint. A previous-control term
discourages chatter, including chatter caused by disagreement between NMPC
and the safety filter.

Obstacle slack is intentional. Nonconvex collision constraints can otherwise
make an NMPC call infeasible after state-estimation error or a poor warm start.
The slack penalty is large, but finite, so **NMPC alone is not the safety
certificate**. Predictive obstacle constraints induce steering; the downstream
hard CBF-QP controls safety.

### 5.2 Solvers and warm starts

CasADi constructs the multiple-shooting graph once. IPOPT receives updated
initial state, subgoal, previous command, shifted control trajectory, simulated
state guess, and obstacle slack guess at each control period. The default
horizon is 15.

If CasADi or IPOPT is unavailable under `backend: auto`, SciPy SLSQP solves the
same RK4 rollout with nonlinear state and obstacle inequalities. It is useful
for correctness and portability, not for real-time deployment. If an optimizer
returns a nonfinite or constraint-violating result, a bounded proportional
tracking command becomes the nominal command; it still passes through the
CBF-QP.

In the supplied horizon-10 evaluation, cached CasADi/IPOPT averaged 10.87 ms
per call in the validation container. A separate SciPy horizon-15 heuristic
rollout averaged about 420 ms per call, illustrating why SciPy is a fallback.
Hardware timing must be remeasured on the target CPU with the final horizon.

## 6. Control-barrier safety filter

### 6.1 Why the prompt's first-order equation is insufficient here

For a velocity-controlled single-integrator, the familiar condition
$\dot h+\gamma h\ge0$ directly constrains the control. This project controls
acceleration. For a position-only distance barrier, the input does not appear
in $\dot h$; its relative degree is two. Enforcing the literal first-order
condition would therefore produce no acceleration constraint and no claimed
guarantee. The implementation uses the corresponding exponential/high-order
CBF (HOCBF).

### 6.2 Barrier derivation

Let $r=p-p_o$, $d=\lVert r\rVert$, and
$R=r_r+r_o+m_s$. The requested distance barrier is

$$h(x)=d-R.$$

Define heading basis $e=[\cos\theta,\sin\theta]^\top$ and
$e_\perp=[-\sin\theta,\cos\theta]^\top$. Then

$$
\dot p=ve,\qquad \ddot p=ae+v\omega e_\perp,
$$

$$
\dot h=\frac{r^\top\dot p}{d},
$$

$$
\ddot h=
\frac{\dot p^\top\dot p+r^\top\ddot p}{d}
-\frac{(r^\top\dot p)^2}{d^3}.
$$

Write $\ddot h=c_a a+\beta(x)$, where
$c_a=r^\top e/d$ and $\beta$ contains the known drift terms. The exponential
barrier recursion is

$$
\psi_1=\dot h+\gamma_1h,\qquad
\dot\psi_1+\gamma_2\psi_1\ge0.
$$

Therefore every active obstacle contributes the affine constraint

$$
\underbrace{[c_a\quad0]}_{A_i}u\ge
\underbrace{-\beta-(\gamma_1+\gamma_2)\dot h
-\gamma_1\gamma_2h}_{b_i}.
$$

Angular acceleration has zero coefficient. This is not an omission: at the
current instant, $\alpha$ changes yaw rate, not Cartesian acceleration. The
filter can brake immediately; predictive NMPC changes heading over future
steps. Offset-point barriers, collision-cone barriers, or a discrete-time
predictive CBF are useful extensions when the safety layer itself must select
steering.

### 6.3 Quadratic program and fallbacks

The filter solves

$$
\begin{aligned}
u^*=\arg\min_u\;&\frac12(u-u_{nom})^\top W(u-u_{nom})\\
\text{s.t. }&A_i u\ge b_i\quad\forall i,\\
&u_{min}(x)\le u\le u_{max}(x).
\end{aligned}
$$

State-dependent input bounds prevent the next speed or yaw rate from crossing
its limits. OSQP is preferred; SciPy SLSQP is tried if OSQP is absent or fails.
Every returned point is independently checked against bounds and CBF residuals
before application. If neither backend provides a feasible point, emergency
control commands the largest allowable stop and damps yaw rate. A fallback is
logged as a CBF failure because emergency braking is a risk-reduction action,
not proof that an already nonviable state can be recovered.

## 7. Safety case, assumptions, and verification

### 7.1 Conditional forward invariance

For each obstacle, define $\mathcal C_i=\{x:h_i(x)\ge0\}$. Under continuous
feedback, locally Lipschitz dynamics, exact state/obstacle information,
initial $h_i\ge0$ and $\psi_{1,i}\ge0$, and a feasible HOCBF inequality, the
exponential-barrier construction renders the intersection of safe sets forward
invariant. The sampled controller approximates continuous feedback at 10 Hz;
the explicit margin covers the tested discretization but is not a universal
sampled-data proof.

The claim does not cover:

- unknown or moving obstacles;
- localization, radius, or latency error larger than the margin;
- actuator lag, wheel slip, saturation different from configuration, or packet
  loss;
- QP infeasibility from a state outside the viability kernel;
- a robot initialized inside the safety boundary;
- code or hardware failures outside the modeled process.

### 7.2 Verification layers

The implementation uses several independent checks:

1. Unit tests verify continuous dynamics and an analytic RK4 case.
2. A CBF unit test places an obstacle ahead and requires braking, intervention,
   and nonnegative affine residual.
3. A 45-step closed-loop test repeatedly requests unsafe acceleration and
   verifies positive collision clearance and barrier invariance.
4. Environment tests verify reset/step shape and physical collision semantics.
5. An NMPC test forces the SciPy backend and checks prediction shape and bounds.
6. Evaluation logs the minimum barrier value on every control step and exits
   nonzero if a collision is observed.

`python -m pytest` passes eight tests. The supplied evaluation contains no QP,
NMPC, or fallback failures.

### 7.3 Hardware deployment checklist

Before using a physical robot:

1. Identify acceleration, braking, yaw-rate, and angular-acceleration limits
   from data; configure conservative values.
2. Include state-estimation error, obstacle-radius uncertainty, stopping
   latency, and tracking error in `safety_margin`.
3. Verify $h\ge0$ and $\psi_1\ge0$ before enabling motion.
4. Measure worst-case, not mean, solver latency under CPU load.
5. Add a watchdog and independent emergency-stop channel.
6. Treat stale perception as a stop condition.
7. Test QP infeasibility, process termination, dropped commands, and sensor
   faults on a hardware-in-the-loop rig.
8. Add moving-obstacle relative dynamics before operating around people.

## 8. Configuration and reproducibility

Important defaults are centralized in `configs/default.yaml`:

| Group | Parameter | Default |
|---|---|---:|
| Plant | sample period | 0.1 s |
| Plant | robot radius | 0.25 m |
| NMPC | horizon | 15 |
| NMPC | terminal weight | 24 |
| NMPC | obstacle slack weight | 20,000 |
| NMPC | planning margin | 0.22 m |
| CBF | safety margin | 0.18 m |
| CBF | $\gamma_1,\gamma_2$ | 3, 3 |
| Hierarchy | subgoal hold | 5 control steps |
| Hierarchy | maximum subgoal distance | 1.4 m |
| SAC | hidden layers | 256, 256 |
| SAC | discount | 0.99 |
| SAC | target smoothing | 0.005 |
| SAC | batch size | 256 |
| SAC | replay capacity | 250,000 |

Each training directory records the resolved YAML, checkpoint, CSV metrics,
summary JSON, and training plot. Seeds are applied to Python, NumPy, PyTorch,
the environment, and replay sampling. GPU operations may still vary by device
and library version; safety evaluation should therefore be repeated after any
dependency or hardware change.

## 9. Measured results

### 9.1 Protocol

The packaged example is a short integration-verification run, not a convergence
claim. It used seed 7, horizon 10, a 0.1 s control period, two demonstration
episodes, ten subsequent stochastic SAC episodes, and a 120-step episode
limit. The final deterministic SAC actor was evaluated for five episodes with
small randomized initial lateral pose and heading. Obstacles were static and
unchanged from training.

### 9.2 Quantitative result

| Metric | Result |
|---|---:|
| Training episodes | 12 |
| Training collisions | 0 |
| Lowest training safety margin | 0.0360 m |
| Evaluation episodes | 5 |
| Evaluation successes | 5/5 |
| Evaluation collisions | 0 |
| Evaluation mean reward | 169.0469 |
| Evaluation minimum safety margin | 0.2448 m |
| Mean NMPC solve time | 10.872 ms |
| Mean CBF-QP solve time | 0.713 ms |
| NMPC failures in evaluation | 0 |
| CBF failures in evaluation | 0 |

The stochastic training success rate is intentionally not reported as policy
quality: exploratory SAC actions often time out, and two of twelve episodes are
demonstrations. The deterministic held-out rollout is the deployment policy.
For research comparison, report both learning curves and deterministic
evaluation over many random seeds and maps.

### 9.3 Qualitative outputs

![Evaluation trajectory](../artifacts/example_run/trajectory.png)

![Nominal and filtered controls](../artifacts/example_run/controls.png)

![Minimum barrier value](../artifacts/example_run/cbf_values.png)

The trajectory remains outside dashed safety boundaries. The barrier plot
stays above zero. In this particular deterministic evaluation, NMPC planned
with enough clearance that the CBF did not need to intervene; intervention is
exercised by the CBF unit and unsafe-acceleration tests. A useful ablation is to
reduce the NMPC planning margin and quantify how filter intervention increases
while collisions remain zero.

## 10. Relationship to the source literature

The two-level “learn subgoal, optimize motion” split follows Brito et al.'s
*Where to go next: Learning a Subgoal Recommendation Policy for Navigation in
Dynamic Environments*. The state and acceleration model are retained, but SAC
replaces legacy PPO/RNN code because this static fixed-obstacle baseline does
not require a variable-length recurrent agent encoder. A recurrent or
attention-based encoder is the appropriate next step for varying dynamic-agent
sets.

The minimal-modification QP and safe-set interpretation follow Ames et al.'s
CBF theory and CBF-QP work. Their higher-relative-degree discussion motivates
the exponential barrier used here. The disturbance-observer safe SAC paper
motivates placing a model-based filter after a learned action and treating
model uncertainty explicitly; this baseline does not yet implement its
disturbance observer.

Zeng, Zhang, and Sreenath integrate discrete-time CBFs directly over an MPC
horizon. This implementation instead uses softened obstacle constraints in
NMPC and a hard terminal command filter. The separation makes failure modes
clear and the QP small, but it is more myopic. Integrating discrete-time HOCBF
constraints throughout the NMPC is a strong extension.

Airaldi et al. use probabilistic CBFs inside sample-based MPC for stochastic
safety. Dzhumageldyev et al. learn MPC and class-$\mathcal K$ CBF parameters.
Those formulations are valuable future directions for uncertain obstacles and
automatic tuning; they solve a broader problem than this deterministic static
baseline.

## 11. Limitations and recommended extensions

1. **Static obstacles only.** Add obstacle velocity and acceleration to the
   observation, NMPC prediction, and relative HOCBF derivatives.
2. **Braking-only instantaneous barrier authority.** Use an offset body point,
   collision-cone CBF, or discrete-time predictive HOCBF to make steering enter
   the safety constraint directly.
3. **No uncertainty model.** Add a disturbance observer, bounded-error robust
   term, Gaussian process, or chance-constrained/probabilistic CBF.
4. **Soft NMPC obstacle constraints.** The filter is hard, but longer-horizon
   discrete-time barrier constraints would reduce conflict and interventions.
5. **No recursive-feasibility terminal set.** Add an invariant terminal set or
   backup-controller viability constraint.
6. **Small, fixed observation.** Replace sorted obstacle slots with attention,
   a graph network, or recurrent encoder for variable agent counts.
7. **No domain randomization beyond the start pose.** Randomize obstacle maps,
   friction, delay, radii, sensing error, and dynamics during training.
8. **Solver speed is platform-dependent.** For demanding hardware, translate
   the same NMPC to acados/HPIPM and retain the Python orchestration and tests.
9. **Short packaged training.** Run multi-seed experiments with train/test map
   separation, confidence intervals, ablations, and a collision-rate upper
   confidence bound before making comparative claims.

## 12. References

1. M. Brito et al., “Where to go next: Learning a Subgoal Recommendation Policy
   for Navigation in Dynamic Environments,” supplied project paper and
   [GO-MPC repository](https://github.com/tud-amr/go-mpc).
2. A. D. Ames et al., “Control Barrier Function Based Quadratic Programs for
   Safety Critical Systems,” *IEEE Transactions on Automatic Control*, 2017.
3. A. D. Ames et al., “Control Barrier Functions: Theory and Applications,”
   *European Control Conference*, 2019.
4. J. Zeng, B. Zhang, and K. Sreenath, “Safety-Critical Model Predictive Control
   with Discrete-Time Control Barrier Function,”
   [arXiv:2007.11718](https://arxiv.org/abs/2007.11718), 2020/2021.
5. Z. Hou et al., “Safe Reinforcement Learning for Autonomous Driving by Using
   Disturbance-Observer-Based Control Barrier Functions,” *IEEE Transactions on
   Intelligent Vehicles*, DOI 10.1109/TIV.2024.3463468.
6. F. Airaldi, B. De Schutter, and A. Dabiri, “Probabilistically safe and
   efficient model-based reinforcement learning,”
   [arXiv:2504.00626](https://arxiv.org/abs/2504.00626), CDC 2025.
7. K. Dzhumageldyev, F. Airaldi, and A. Dabiri, “Safe model-based Reinforcement
   Learning via Model Predictive Control and Control Barrier Functions,”
   [arXiv:2512.04856](https://arxiv.org/abs/2512.04856), 2025.

---

The executable configuration, logs, plots, and policy checkpoint accompanying
this document are the provenance record for the numerical values above.
