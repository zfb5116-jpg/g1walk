#!/usr/bin/env bash
# Stage 1: Train Unitree G1 Balanced-Flat walking with live MID-360S vision.
# Once clean omnidirectional walking emerges, resume into Stage 2 via
# scripts/g1/train_universal_arm_mid360s.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERATIONS="${MAX_ITERATIONS:-5000}"
RUN_NAME="${RUN_NAME:-g1_stage1_balanced_flat_mid360s}"
SEED="${SEED:-2025}"

TORCH_LIB="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"

export G1_JOINT_VISION_TRAIN="${G1_JOINT_VISION_TRAIN:-1}"
export G1_VISION_LR="${G1_VISION_LR:-5e-5}"
export G1_VISION_WEIGHT_DECAY="${G1_VISION_WEIGHT_DECAY:-1e-4}"
export G1_VISION_BATCH_SIZE="${G1_VISION_BATCH_SIZE:-64}"
export G1_VISION_INNER_STEPS="${G1_VISION_INNER_STEPS:-1}"
export G1_UPPER_BODY_STEP_OFFSET="${G1_UPPER_BODY_STEP_OFFSET:-0}"
export G1_UPPER_BODY_OPEN="${G1_UPPER_BODY_OPEN:-0}"
export G1_START_FULL_CMD="${G1_START_FULL_CMD:-0}"

EXTRA_ARGS=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  EXTRA_ARGS+=(--resume --checkpoint="$RESUME_CHECKPOINT")
fi

echo "[g1-stage1-balanced-flat-mid360s] envs=$NUM_ENVS iterations=$MAX_ITERATIONS joint_vision=$G1_JOINT_VISION_TRAIN"

"$PYTHON_BIN" scripts/rsl_rl/train.py \
  --task=Unitree-G1-Velocity-Balanced-Flat-MID360S \
  --num_envs="$NUM_ENVS" \
  --seed="$SEED" \
  --headless \
  --max_iterations="$MAX_ITERATIONS" \
  --logger=tensorboard \
  --run_name="$RUN_NAME" \
  "${EXTRA_ARGS[@]}"
