#!/usr/bin/env bash
set -euo pipefail
cd /home/arian/Github/Lenna-Safe-RL-MPC/dynamic
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/arian/miniforge3/envs/safe-rl-mpc/bin/python
OUT=paper_results/three_seed_study/B1600
exec 9>"$OUT/job.lock"
flock -n 9 || exit 1
trap 'echo FAILED > "$OUT/status.txt"' ERR
echo TRAINING > "$OUT/status.txt"
resume=()
if [[ -f checkpoints/rl_mpc_baseline1600/rl_mpc_seed42_training.pt ]]; then
    resume=(--resume)
fi
"$PY" -u train_policy.py --config checkpoints/matched_replication/training_config.yaml --random-scenes --scene-seed 10042 --seed 42 --demo-episodes 50 --episodes 5000 --stop-after 1600 --no-optimization-feedback --device cpu --checkpoint-every 25 "${resume[@]}" --output checkpoints/rl_mpc_baseline1600/rl_mpc_seed42.pt >> logs/B1600_training.log 2>&1
echo EVALUATING > "$OUT/status.txt"
"$PY" -u paper_evaluation/evaluate.py --project . --manifest "$OUT/manifest.json" --output "$OUT/evaluation" --methods B --episodes 100 --seed-base 7300000 --scenarios nominal_mixed static_slalom dense_mixed dense_mixed_8 noisy_uncertain >> logs/B1600_evaluation.log 2>&1
"$PY" paper_evaluation/report.py "$OUT/evaluation" >> logs/B1600_evaluation.log 2>&1
"$PY" paper_evaluation/export_metrics.py "$OUT/evaluation" >> logs/B1600_evaluation.log 2>&1
echo COMPLETE > "$OUT/status.txt"
