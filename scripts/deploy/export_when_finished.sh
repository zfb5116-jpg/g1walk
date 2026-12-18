#!/usr/bin/env bash
# Wait for a training process to exit and export its newest checkpoint.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "usage: $0 TRAIN_PID RUN_DIR OUTPUT_DIR" >&2
  exit 2
fi

train_pid="$1"
run_dir="$2"
output_dir="$3"
project_root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$project_root"

while kill -0 "$train_pid" 2>/dev/null; do
  sleep 60
done

checkpoint="$(
  find "$run_dir" -maxdepth 1 -type f -name 'model_*.pt' -printf '%T@ %p\n' \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
)"
if [ -z "$checkpoint" ] || [ ! -f "$checkpoint" ]; then
  echo "No saved checkpoint found in $run_dir" >&2
  exit 1
fi

rm -rf -- "$output_dir"
export LD_LIBRARY_PATH="/opt/conda/envs/isaaclab/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="source/CtrlLab/CtrlLab/tasks/manager_based:vendor${PYTHONPATH:+:$PYTHONPATH}"
/opt/conda/envs/isaaclab/bin/python scripts/deploy/export_g1_mid360s.py \
  --checkpoint "$checkpoint" \
  --output-dir "$output_dir"
echo "Exported deployment bundle: $output_dir"

