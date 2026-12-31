# Leanna Robotics' Optimization-Aware Subgoal Inference with Safety Constraints
[![arXiv](https://img.shields.io/badge/arXiv-2611.11996-b31b1b.svg)](https://arxiv.org/abs/2611.11996)

OASIS uses an SAC policy to select local subgoals for a mobile robot. An NMPC controller tracks each subgoal and reports whether it found an acceptable control sequence. The policy uses this feedback when choosing the next subgoal.

The [OASIS directory](OASIS/) includes trained policies and matched scenes for nine methods. You can [evaluate the supplied checkpoints](#evaluation) without training, [train a general OASIS policy](#training), or [view the manuscript tables](#manuscript-results).

## Repository structure

```text
Lenna-Safe-RL-MPC/
├── README.md
└── OASIS/
    ├── checkpoints/
    │   └── predictive_best/          # Trained policy weights
    ├── configs/
    │   ├── predictive_best/          # Benchmark scenarios and manifest
    │   ├── predictive_oasis.yaml     # Controller and RL parameters
    │   └── predictive_scenarios.yaml # Simulation scenarios
    ├── safe_rl_mpc/
    │   ├── controllers/              # MPC, predictive CBF and SQP solver
    │   ├── envs/                     # Navigation environment
    │   ├── rl/                       # SAC, PPO networks and replay buffer
    │   ├── utils/                    # Utility functions
    │   ├── config.py                 # Configuration management
    │   ├── dynamics.py               # Robot dynamics and integration
    │   ├── episode_generation.py     # Randomized scene generation
    │   ├── experiments.py            # Episode execution
    │   ├── hierarchy.py              # RL–MPC interaction
    │   ├── scenarios.py              # Scenario configuration
    │   └── training_checkpoint.py    # Training state management
    ├── reproduce.py                  # Reproduce benchmark results
    ├── simulate.py                   # Interactive simulation and GIFs
    ├── train_policy.py               # SAC policy training
    ├── requirements-predictive-best.txt
    └── requirements.txt
```

## Demonstrations

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Nominal Mixed</strong><br>
      <img src="img/nominal_mixed_ep00.gif" width="100%">
    </td>
    <td align="center" width="50%">
      <strong>Dense Environment</strong><br>
      <img src="img/dense8_ep00.gif" width="100%">
    </td>
  </tr>
</table>

## Setup

Use Linux and Python 3.12. The replay script uses the Unix `fcntl` module for file locking. From the repository root, run the following commands and stay in `OASIS/` for the examples below.

```bash
cd OASIS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-predictive-best.txt
python reproduce.py --verify-only
```

Verification checks the source files, checkpoint weights and scene files against the [benchmark manifest](OASIS/configs/predictive_best/manifest.json). 

🔴 **Important:**  a comment change can invalidate a source checksum. Use a clean checkout for benchmark replay.

## Evaluation

For a quick check, run one episode in each of the four scenarios.

```bash
python reproduce.py --method OASIS --episodes-per-scenario 1 --output results/oasis_smoke
```

For the full OASIS benchmark, run `python reproduce.py --method OASIS`. To evaluate all nine methods sequentially, use this Bash loop.

```bash
for method in OASIS A1 A2 A3 Bplus B0 GO_MPC MPC MPC_CBF; do
    python reproduce.py --method "$method" || break
done
```

To evaluate one scenario, use a separate output directory.

```bash
python reproduce.py --method MPC_CBF --scenarios dense8 --output results/mpc_cbf_dense8
```

- Scenario IDs are `nominal_mixed`, `static_slalom`, `dense8` and `noisy_uncertain`.
- `--episodes-per-scenario` accepts 1–250 and defaults to 250.
- The default output is `results/predictive_best/<method>/`. Read `summary.json` for aggregate metrics and `results.json` for episode records. The `episodes/` directory contains individual records and trajectories.
- Repeat an interrupted command to reuse completed episodes. Change `--output` when changing the protocol or requesting a fresh run.

### Method names

| Paper | Command argument | Policy and controller |
|---|---|---|
| OASIS | `OASIS` | SAC with optimization feedback, failure penalties and predictive CBF |
| A1 | `A1` | Feedback only, predictive CBF |
| A2 | `A2` | Failure penalties only, predictive CBF |
| A3 | `A3` | Neither feedback nor failure penalties, predictive CBF |
| B1 | `Bplus` | Optimization-aware SAC with geometric avoidance |
| B2 | `B0` | SAC without optimization awareness, geometric avoidance |
| GO-MPC | `GO_MPC` | Recurrent PPO adaptation with geometric avoidance |
| MPC | `MPC` | Direct goal tracking with geometric avoidance |
| MPC-CBF | `MPC_CBF` | Direct goal tracking with additional predictive CBF constraints |

All methods use geometric obstacle avoidance. The predictive controller uses 19 transitions of 0.1 s, hard workspace bounds and up to three SQP refinements. OASIS and A1–A3 select a dense specialist for Dense-8. B1, B2 and GO-MPC each reuse one policy across scenarios.

## Training

This example trains a general SAC policy using the [predictive OASIS configuration](OASIS/configs/predictive_oasis.yaml). It collects 50 demonstrations, then pauses after 1,600 online episodes. The 5,000-episode setting controls the teacher-guidance schedule.

```bash
python train_policy.py --config configs/predictive_oasis.yaml \
    --with-cbf --optimization-feedback --random-scenes \
    --seed 123 --scene-seed 10123 --demo-episodes 50 \
    --episodes 5000 --stop-after 1600 --checkpoint-every 25 \
    --output results/general_seed123/policy.pt
```

At the pause, look for `results/general_seed123/policy_training.pt`. To resume an interruption before episode 1,600, repeat the command with `--resume` and keep the stop limit. Removing the limit continues toward 5,000 episodes.

The replay script loads the [packaged checkpoints](OASIS/checkpoints/predictive_best/) independently of new training outputs. This general training example does not recreate the separate dense-specialist or GO-MPC PPO training pipelines.
## Manuscript results

The OASIS manuscript for *Robotics and Autonomous Systems* reports **96.4% goal success** over 1,000 episodes per method. Each scenario has 250 episodes with a 30 s limit. Dense-8 uses four static and eight moving obstacles. Timeouts count separately from goals.

### Overall navigation results

| Method | Goal (%) | Timeout (%) | Collision (%) | QP failure (%) | Path (m) | Travel (s) | Mean (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OASIS | 96.40 | 1.00 | 2.60 | 1.78 | 6.51 | 12.90 | 78.37 |
| A1 | 94.40 | 2.50 | 3.10 | 2.87 | 7.08 | 14.56 | 74.28 |
| A2 | 93.30 | 2.30 | 4.40 | 2.45 | 7.18 | 14.35 | 73.23 |
| A3 | 91.30 | 3.20 | 5.50 | 2.52 | 6.73 | 13.89 | 71.38 |
| B1 | 91.70 | 0.80 | 7.50 | 1.93 | 6.33 | 12.08 | 39.92 |
| B2 | 89.40 | 2.90 | 7.70 | 3.35 | 6.50 | 10.63 | 52.24 |
| GO-MPC | 92.90 | 1.60 | 5.50 | 2.64 | 5.93 | 10.06 | 41.27 |
| MPC | 95.00 | 0.50 | 4.50 | 3.46 | 5.74 | 6.70 | 65.59 |
| MPC-CBF | 96.10 | 0.70 | 3.20 | 1.73 | 6.25 | 9.83 | 94.32 |

Collision includes boundary violations. QP failure uses controller calls as the denominator. Path and travel time average successful episodes only. Mean controller time includes failed calls. Runs used different concurrent workloads, so timing comparisons are descriptive.

### Goal success by scenario (%)

| Method | Nominal mixed | Static slalom | Dense-8 | Noisy/uncertain | Overall |
|---|---:|---:|---:|---:|---:|
| OASIS | 100.0 | 100.0 | 91.2 | 94.4 | 96.40 |
| A1 | 99.2 | 100.0 | 86.4 | 92.0 | 94.40 |
| A2 | 99.6 | 97.6 | 90.4 | 85.6 | 93.30 |
| A3 | 93.2 | 100.0 | 89.6 | 82.4 | 91.30 |
| B1 | 100.0 | 100.0 | 87.6 | 79.2 | 91.70 |
| B2 | 99.2 | 100.0 | 79.2 | 79.2 | 89.40 |
| GO-MPC | 99.2 | 100.0 | 81.2 | 91.2 | 92.90 |
| MPC | 100.0 | 100.0 | 87.6 | 92.4 | 95.00 |
| MPC-CBF | 100.0 | 100.0 | 89.2 | 95.2 | 96.10 |

## Citation

If you find OASIS useful in your research, please consider
citing our [paper](https://arxiv.org/abs/2611.11996).

```bibtex
@misc{hajizadeh2026oasis,
  title         = {{OASIS}: Optimization-Aware Subgoal Inference with Safety Constraints for Autonomous Mobile Robot Navigation},
  author        = {Arian Hajizadeh and Javad Pourrafi Arabani and Negar Shenavar and Sana Bashiri and Seyed Majid Esmailzadeh},
  year          = {2026},
  eprint        = {2611.11996},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.11996}
}
```
