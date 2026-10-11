#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/lenna-training-matplotlib
run_dir=newcheckpoints/optimization_ablation_local
mkdir -p "$run_dir/logs"
exec 9>"$run_dir/launcher.lock"
flock -n 9 || { echo 'Local training is already running.'; exit 1; }
output="$run_dir/feedback_penalty_seed42.pt"
if [[ -f "$output" ]]; then echo "Already completed: $output"; exit 0; fi
resume=()
if [[ -f "${output%.pt}_training.pt" ]]; then resume=(--resume); fi
exec /home/arian/miniforge3/envs/safe-rl-mpc/bin/python -u train_policy.py \
  --config configs/ablation_feedback_penalty.yaml --random-scenes \
  --scene-seed 10042 --seed 42 --demo-episodes 50 --episodes 5000 \
  --with-cbf --optimization-feedback --device cpu --checkpoint-every 25 \
  "${resume[@]}" --output "$output" >> "$run_dir/logs/feedback_penalty_seed42.log" 2>&1
