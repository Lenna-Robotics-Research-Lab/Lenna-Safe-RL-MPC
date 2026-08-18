# Safe RL-MPC hierarchical navigation

A self-contained Python implementation of the required hierarchy:

```mermaid
flowchart LR
    O["Robot + obstacle observation"] --> R["PyTorch SAC\n2-D subgoal"]
    R --> M["Nonlinear MPC\nnominal a, alpha"]
    M --> C["HOCBF-QP\nfiltered a, alpha"]
    C --> P["Differential-drive robot\nRK4 simulation"]
    P --> O
```

The code is original and does not require MATLAB, FORCESPRO, ROS, Gym, or the
legacy TensorFlow/Stable-Baselines stack used by GO-MPC. CasADi/IPOPT is the
preferred NMPC backend; SciPy/SLSQP is an automatic fallback. OSQP is the
preferred safety-QP backend; SciPy/SLSQP is its fallback.

## What is included

- PyTorch Soft Actor-Critic (SAC) with twin critics, entropy tuning, replay
  memory, checkpointing, and a complete online training loop.
- A 2-D body-frame SAC action converted into an absolute Cartesian subgoal.
- A second-order differential-drive model with state
  `[x, y, theta, v, omega]`, input `[a, angular_acceleration]`, and RK4.
- Nonlinear MPC with a configurable 10-20 step horizon, tracking, heading,
  speed, effort, rate, terminal, state, input, and obstacle terms.
- A hard QP safety filter using an exponential/high-order CBF, plus an
  emergency braking fallback.
- Three static circular obstacles, collision checking, rewards, randomized
  resets, real-time rendering, CSV/JSON logs, and publication-ready plots.
- Eight unit tests and a saved, reproducible example checkpoint.
- Detailed design, equations, safety conditions, results, and limitations in
  [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md).

## Quick start on Ubuntu

Use a new environment. Do not install this into Ubuntu's system Python and do
not use `sudo pip`; that would trigger or bypass PEP 668 protections.

```bash
conda env create -f environment.yml
conda activate safe-rl-mpc
python -m pip install -e .
python -m pytest
```

For a CPU-only PyTorch installation, an alternative is:

```bash
conda create -n safe-rl-mpc python=3.11 -y
conda activate safe-rl-mpc
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e .
```

This modern environment should remain separate from the Python 3.6
`gompc-legacy` environment used to inspect the original repository.

## Reproduce the supplied safe evaluation

The included checkpoint was produced by the checked-in code and seed. It uses
a horizon of 10 for a short verification run (the default configuration uses
15).

```bash
python evaluate.py \
  --policy sac \
  --checkpoint artifacts/example_run/checkpoints/final.pt \
  --config artifacts/example_run/resolved_config.yaml \
  --episodes 5 \
  --randomize \
  --output runs/reproduction
```

Expected aggregate result (small numerical timing differences are normal):

| Metric | Measured value |
|---|---:|
| Evaluation episodes | 5 |
| Success rate | 100% |
| Collision/safety violations | 0 |
| Minimum CBF margin | 0.2448 m |
| Mean reward | 169.05 |
| Mean CasADi/IPOPT solve time | 10.87 ms |
| Mean OSQP CBF-QP time | 0.71 ms |

The command creates `trajectory.png`, `controls.png`, `cbf_values.png`,
`evaluation_metrics.csv`, and `evaluation_summary.json`. Add `--render` for a
live Matplotlib GUI.

## Train SAC

For a quick dependency and pipeline check:

```bash
python train.py --episodes 3 --smoke --output runs/smoke
```

For an actual study, use many seeds and enough episodes for convergence:

```bash
python train.py \
  --config configs/default.yaml \
  --episodes 300 \
  --randomize \
  --output runs/seed_7
```

Training begins with a short imitation warm start from the deterministic
subgoal heuristic, matching the supervised-to-RL curriculum used in spirit by
the Subgoal Recommendation Policy work. SAC then learns inside the real
MPC-CBF loop. The first `sac.demonstration_episodes` are explicitly marked in
the CSV. This curriculum is configurable and can be disabled with `--no-bc`.

Evaluate the new actor:

```bash
python evaluate.py \
  --checkpoint runs/seed_7/checkpoints/final.pt \
  --episodes 20 \
  --randomize \
  --output runs/seed_7_eval
```

Evaluation returns a nonzero exit status if any collision occurs.

## Force a solver backend

```bash
# Preferred nonlinear solver
python evaluate.py --policy heuristic --mpc-backend casadi --episodes 1

# Dependency-light fallback (correct but substantially slower)
python evaluate.py --policy heuristic --mpc-backend scipy --episodes 1
```

Set `cbf.backend` in YAML to `osqp`, `scipy`, or `auto`. If CasADi is not
installed, `mpc.backend: auto` transparently uses SciPy. If OSQP is not
installed, the safety filter transparently uses SciPy.

## Project layout

```text
safe-rl-mpc/
├── configs/default.yaml
├── safe_rl_mpc/
│   ├── config.py
│   ├── dynamics.py
│   ├── hierarchy.py
│   ├── controllers/{mpc.py,cbf.py}
│   ├── envs/navigation.py
│   ├── rl/{sac.py,replay_buffer.py,heuristic.py}
│   └── utils/{plotting.py,reproducibility.py}
├── train.py
├── evaluate.py
├── tests/
├── artifacts/example_run/
├── docs/TECHNICAL_DOCUMENTATION.md
├── requirements.txt
├── environment.yml
└── pyproject.toml
```

## Safety statement

“Safe” has a precise, conditional meaning here. Forward invariance follows
from the high-order CBF only when the initial condition is in the viable safe
set, obstacle geometry and state feedback are accurate, the QP is feasible,
the command is applied at the configured sample time, and unmodeled delays and
disturbances are negligible. The program verifies these assumptions in its
simulator and uses emergency braking if the QP fails, but a simulation result
is not a certification for hardware. Read the safety case and deployment
checklist in the technical documentation before connecting a physical robot.

## License

MIT; see [LICENSE](LICENSE).
