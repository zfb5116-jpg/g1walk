#!/usr/bin/env bash
# Train the G1 V3 large-stride flat walk from scratch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
TASK_NAME="${TASK:-Unitree-G1-Velocity-Flat-MID360S-V3}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERATIONS="${MAX_ITERATIONS:-5000}"
RUN_NAME="${RUN_NAME:-g1_flat_large_stride_v3}"

TORCH_LIB="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export G1_FLAT_MAX_SPEED=0.5
export G1_V3_FINAL_MAX_SPEED=1.0
export G1_JOINT_VISION_TRAIN=1
export G1_VISION_LR=5e-5
export G1_VISION_WEIGHT_DECAY=1e-4
export G1_VISION_BATCH_SIZE=64
export G1_VISION_INNER_STEPS=1
export G1_UPPER_BODY_STEP_OFFSET=0

echo "[v3] fresh run, no resume"
echo "[v3] task=$TASK_NAME envs=$NUM_ENVS iterations=$MAX_ITERATIONS"

"$PYTHON_BIN" scripts/rsl_rl/train.py \
  --task="$TASK_NAME" \
  --num_envs="$NUM_ENVS" \
  --seed="${SEED:-2025}" \
  --headless \
  --max_iterations="$MAX_ITERATIONS" \
  --logger=tensorboard \
  --run_name="$RUN_NAME"

