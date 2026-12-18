#!/usr/bin/env bash
# V4 staged long-cycle / long-stride continuation from V3 Strong model_1600.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_ENVS="${NUM_ENVS:-2048}"
V3_BASELINE_ITERATION=1600
START_ITERATION="${START_ITERATION:-1600}"
TOTAL_ITERATIONS="${TOTAL_ITERATIONS:-5000}"
REMAINING_ITERATIONS="$((TOTAL_ITERATIONS - START_ITERATION))"
CHECKPOINT="${CHECKPOINT:-logs/rsl_rl/g1_mid360s_reconstruction/2026-12-17_13-20-55_g1_flat_large_stride_v3_strong_std012_from_scratch/model_1600.pt}"
RUN_NAME="${RUN_NAME:-g1_v4_long_cycle_from_v3_1600}"

if [ ! -f "$CHECKPOINT" ]; then
  echo "V3 Strong checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi

TORCH_LIB="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export G1_FLAT_MAX_SPEED=0.5
export G1_V3_FINAL_MAX_SPEED=1.0
export G1_JOINT_VISION_TRAIN=1
export G1_VISION_LR=5e-5
export G1_VISION_WEIGHT_DECAY=1e-4
export G1_VISION_BATCH_SIZE=64
export G1_VISION_INNER_STEPS=1
export G1_UPPER_BODY_STEP_OFFSET="${G1_UPPER_BODY_STEP_OFFSET:-$((START_ITERATION * 24))}"
export G1_V4_LOCAL_STEP_OFFSET="${G1_V4_LOCAL_STEP_OFFSET:-$(((START_ITERATION - V3_BASELINE_ITERATION) * 24))}"

echo "[v4] resume from V3 Strong checkpoint: $CHECKPOINT"
echo "[v4] iterations: $START_ITERATION -> $TOTAL_ITERATIONS"
echo "[v4] stage one=0..400, stage two=400..1400, final=1400..3400 local iterations"

"$PYTHON_BIN" scripts/rsl_rl/train.py \
  --task=Unitree-G1-Velocity-Flat-MID360S-V4 \
  --num_envs="$NUM_ENVS" \
  --seed="${SEED:-2025}" \
  --headless \
  --max_iterations="$REMAINING_ITERATIONS" \
  --logger=tensorboard \
  --run_name="$RUN_NAME" \
  --resume \
  --checkpoint="$CHECKPOINT"

