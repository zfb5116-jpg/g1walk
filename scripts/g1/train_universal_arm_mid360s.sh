#!/usr/bin/env bash
# Train Unitree G1 Universal-Arm locomotion with live MID-360S visual perception.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERATIONS="${MAX_ITERATIONS:-10000}"
RUN_NAME="${RUN_NAME:-g1_universal_arm_mid360s}"
SEED="${SEED:-2025}"

TORCH_LIB="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"

# Enable joint Actor-Critic + MID-360S LidarTerrainReconstructor training by default.
export G1_JOINT_VISION_TRAIN="${G1_JOINT_VISION_TRAIN:-1}"
export G1_VISION_LR="${G1_VISION_LR:-5e-5}"
export G1_VISION_WEIGHT_DECAY="${G1_VISION_WEIGHT_DECAY:-1e-4}"
export G1_VISION_BATCH_SIZE="${G1_VISION_BATCH_SIZE:-64}"
export G1_VISION_INNER_STEPS="${G1_VISION_INNER_STEPS:-1}"
export G1_UPPER_BODY_STEP_OFFSET="${G1_UPPER_BODY_STEP_OFFSET:-0}"

EXTRA_ARGS=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  EXTRA_ARGS+=(--resume --checkpoint="$RESUME_CHECKPOINT")
  export G1_UPPER_BODY_OPEN="${G1_UPPER_BODY_OPEN:-1}"
  export G1_START_FULL_CMD="${G1_START_FULL_CMD:-1}"
else
  export G1_UPPER_BODY_OPEN="${G1_UPPER_BODY_OPEN:-0}"
  export G1_START_FULL_CMD="${G1_START_FULL_CMD:-0}"
fi

echo "[g1-universal-arm-mid360s] envs=$NUM_ENVS iterations=$MAX_ITERATIONS joint_vision=$G1_JOINT_VISION_TRAIN"

"$PYTHON_BIN" scripts/rsl_rl/train.py \
  --task=Unitree-G1-Velocity-Universal-Arm-MID360S \
  --num_envs="$NUM_ENVS" \
  --seed="$SEED" \
  --headless \
  --max_iterations="$MAX_ITERATIONS" \
  --logger=tensorboard \
  --run_name="$RUN_NAME" \
  "${EXTRA_ARGS[@]}"
