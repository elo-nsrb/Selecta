#!/usr/bin/env bash
set -euo pipefail

# Launches the A1 "clustering, no ranking" ablation arm (selecta_random_pick)
# across all 10 diagnosis diseases x 5 folds, load-balanced round-robin across
# N_GPUS GPUs (one job per GPU slot at a time), instead of job_runner_loop.sh's
# per-disease loop (which is also hardcoded to fold range [1,2) only -- see
# job_runner_loop.sh -- and wouldn't produce all 5 folds).
#
# Usage: ./src/run_selecta_random_pick_parallel.sh [N_GPUS] [CASE_BUDGET]
# Safe to re-run: skips any (disease, fold) whose final-round al_metrics.csv
# already exists.

N_GPUS="${1:-4}"
CASE_BUDGET="${2:-250}"
LAST_ROUND=$((CASE_BUDGET - 1))
STRATEGY="selecta_random_pick"
EXPERIMENTS_ROOT="experiments/diagnosis"
LOGDIR="logs/${STRATEGY}"
mkdir -p "$LOGDIR"

DISEASES=(all_heart_disease cancer cerebrovascular_disease chronic_kidney_disease
          COPD depressive_episode diabetes osteoarthritis osteoporosis rheumatoid_arthritis)

seed_for() { [ "$1" == "osteoporosis" ] && echo 2 || echo 1; }

# Build the job queue (disease, fold) pairs, skipping already-complete ones.
JOBS=()
for disease in "${DISEASES[@]}"; do
  cfg="${EXPERIMENTS_ROOT}/${disease}/config.yml"
  [ -f "$cfg" ] || { echo "skip $disease: no config.yml"; continue; }
  dataset_name=$(grep -m1 "dataset_name:" "$cfg" | sed -E 's/.*dataset_name:[[:space:]]*"?([^"[:space:]]+)"?.*/\1/')
  seed=$(seed_for "$disease")
  for fold in 0 1 2 3 4; do
    marker="${EXPERIMENTS_ROOT}/${disease}/save_dir/${dataset_name}-${STRATEGY}-${STRATEGY}-${fold}-${seed}/version_${LAST_ROUND}/al_metrics.csv"
    if [ -f "$marker" ]; then
      echo "  [$disease/fold$fold] already complete - skipping"
    else
      JOBS+=("${disease}|${fold}|${seed}|${dataset_name}")
    fi
  done
done

echo "Queued ${#JOBS[@]} (disease,fold) jobs across ${N_GPUS} GPUs."

run_job() {
  local disease=$1 fold=$2 seed=$3 gpu=$4
  local logf="${LOGDIR}/${disease}_fold${fold}.log"
  echo "  -> $disease fold=$fold seed=$seed on GPU $gpu (log: $logf)"
  # Mask to the target physical GPU and always address it as device 0 from
  # inside the process, instead of passing the raw index via --devices. Fixes
  # "You requested gpu: [N] But your machine only has: [0]" -- some shells here
  # only ever see one GPU (CUDA_VISIBLE_DEVICES already scoped upstream), so
  # --devices N for N>0 crashes immediately; masking works either way.
  CUDA_VISIBLE_DEVICES="$gpu" python3 -u src/runner_loop.py \
      -m "${EXPERIMENTS_ROOT}/${disease}" \
      --strategy_case "$STRATEGY" \
      --strategy_control "$STRATEGY" \
      --seed "$seed" \
      --devices 0 \
      --start_round 0 --end_round "$CASE_BUDGET" \
      --start_fold "$fold" --end_fold $((fold + 1)) \
      > "$logf" 2>&1
}

# N_GPUS persistent worker loops, each draining the shared queue via a fifo dir.
QUEUE_DIR=$(mktemp -d)
i=0
for job in "${JOBS[@]}"; do
  echo "$job" > "${QUEUE_DIR}/$(printf '%05d' "$i")"
  i=$((i + 1))
done

worker() {
  local gpu=$1
  for f in "${QUEUE_DIR}"/*; do
    # Atomically claim this job (mv fails if another worker already took it).
    local claimed="${f}.gpu${gpu}"
    mv "$f" "$claimed" 2>/dev/null || continue
    IFS='|' read -r disease fold seed dataset_name < "$claimed"
    run_job "$disease" "$fold" "$seed" "$gpu"
    rm -f "$claimed"
  done
}

for ((g = 0; g < N_GPUS; g++)); do
  worker "$g" &
done
wait
rmdir "$QUEUE_DIR" 2>/dev/null || true
echo "All selecta_random_pick jobs finished (or were already complete)."
