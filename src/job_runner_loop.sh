#!/usr/bin/env bash
set -euo pipefail

# Usage:
# ./src/job_runner_loop.bash -c CONFIG_DIR [-d DEVICES] [-b CASE_BUDGET] [-s STRATEGIES] [-r SEED]

CONFIG_DIR=""
DEVICES="0"
STRATEGIES="SELECTA"
SEED="2"
CASE_BUDGET="250"

while getopts "c:d:b:s:r:" opt; do
  case ${opt} in
    c ) CONFIG_DIR=$OPTARG ;;
    d ) DEVICES=$OPTARG ;;
    s ) STRATEGIES=$OPTARG ;;
    b ) CASE_BUDGET=$OPTARG ;;
    r ) SEED=$OPTARG ;;
    \? )
      echo "Usage: $0 -c CONFIG_DIR [-d DEVICES] [-s STRATEGIES] [-b CASE_BUDGET] [-r SEED]"
      exit 1
      ;;
  esac
done

if [ -z "$CONFIG_DIR" ]; then
  echo "Error: CONFIG_DIR is required."
  echo "Usage: $0 -c CONFIG_DIR [-d DEVICES] [-s STRATEGIES] [-b CASE_BUDGET] [-r SEED]"
  exit 1
fi

if [ ! -d "$CONFIG_DIR" ]; then
  echo "Config directory not found: $CONFIG_DIR"
  exit 1
fi

STRATEGIES=$(echo "$STRATEGIES" | tr "," "\n")

for strategy_case in $STRATEGIES; do
    strategy_control=$strategy_case
    echo "Running strategy=$strategy_case case_budget=$CASE_BUDGET seed=$SEED devices=$DEVICES on config=$CONFIG_DIR"

    python3 -u src/runner_loop.py \
        -m "$CONFIG_DIR" \
        --strategy_case "$strategy_case" \
        --strategy_control "$strategy_control" \
        --seed "$SEED" \
        --devices "$DEVICES" \
        --start_round "0" \
        --end_round "$CASE_BUDGET" \
        --start_fold "1" \
        --end_fold "2"
done
