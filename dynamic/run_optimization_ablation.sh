#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=${PYTHON:-python}
EPISODES=${EPISODES:-5000}
DEVICE=${DEVICE:-cuda}
RUN_DIR=${RUN_DIR:-newcheckpoints/optimization_ablation}
mkdir -p "$RUN_DIR/logs"
exec 9>"$RUN_DIR/launcher.lock"
flock -n 9 || { echo "This experiment launcher is already running."; exit 1; }
# Pass additional training seeds as arguments. Default is a single pilot seed.
if (( $# == 0 )); then set -- 42; fi
for seed in "$@"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed"; exit 1; }
    for variant in no_feedback_no_penalty feedback_no_penalty no_feedback_penalty feedback_penalty; do
        output="$RUN_DIR/${variant}_seed${seed}.pt"
        if [[ -f "$output" ]]; then
            echo "Skipping completed run: $output"
            continue
        fi
        resume=()
        if [[ -f "${output%.pt}_training.pt" ]]; then resume=(--resume); fi
        echo "Starting $variant seed=$seed at $(date)"
        "$PYTHON" -u train_policy.py --config "configs/ablation_${variant}.yaml" \
            --random-scenes --scene-seed "$((10000 + 10#$seed))" --seed "$seed" \
            --demo-episodes 50 --episodes "$EPISODES" --with-cbf --device "$DEVICE" \
            --checkpoint-every 25 "${resume[@]}" --output "$output" \
            >> "$RUN_DIR/logs/${variant}_seed${seed}.log" 2>&1
    done
done
