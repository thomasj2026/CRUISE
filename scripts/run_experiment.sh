#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
SEEDS=${SEEDS:-"1 2 3 4 5 6 7 8 9 10"}
CONDITIONS=${CONDITIONS:-"clear fog"}
AGENTS=${AGENTS:-"lidar_tracking lidar_active"}
OUT=${OUT:-runs/experiment}
EXTRA=${EXTRA:-}          # extra overrides, word-split: "--set a.b=1 --set c=2" (no spaces inside a value)
for cond in $CONDITIONS; do
  for seed in $SEEDS; do
    for agent in $AGENTS; do
      echo "=== $cond seed $seed $agent"
      timeout 1200 .venv/bin/python run.py --config configs/active_compare.yaml \
          --set weather=$cond --set seed=$seed --set agent.params.seed=$seed \
          --set agent.type=$agent --set agent.params.log_dir=$OUT/$cond/$agent $EXTRA 2>&1 \
        | grep -E "logging to|red-light|finished after|Error|error|Traceback"
      sleep 3
    done
  done
done
echo DONE
