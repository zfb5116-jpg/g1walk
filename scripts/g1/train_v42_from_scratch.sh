#!/usr/bin/env bash
# V4.2-B: train the fixed low-cadence rewards from scratch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERATIONS="${MAX_ITERATIONS:-5000}"
RUN_NAME="${RUN_NAME:-g1_v42_from_scratch}"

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
export G1_V4_LOCAL_STEP_OFFSET=0
export G1_V42_USE_FINAL_WEIGHTS="${G1_V42_USE_FINAL_WEIGHTS:-0}"

echo "[v4.2-B] fresh run from random policy"
echo "[v4.2-B] envs=$NUM_ENVS iterations=$MAX_ITERATIONS"

"$PYTHON_BIN" scripts/rsl_rl/train.py \
  --task=Unitree-G1-Velocity-Flat-MID360S-V42 \
  --num_envs="$NUM_ENVS" \
  --seed="${SEED:-2025}" \
  --headless \
  --max_iterations="$MAX_ITERATIONS" \
  --logger=tensorboard \
  --run_name="$RUN_NAME"

