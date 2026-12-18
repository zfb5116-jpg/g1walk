#!/usr/bin/env bash
# Continue the G1 + MID-360S joint walking/vision run from model_1300.pt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/isaaclab/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python not found: $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN to the Python executable in the Isaac Lab environment." >&2
  exit 2
fi

START_ITERATION=1300
TOTAL_ITERATIONS="${TOTAL_ITERATIONS:-5000}"
NUM_ENVS="${NUM_ENVS:-2048}"
RUN_NAME="${RUN_NAME:-g1_flat_joint_resume1300}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/training_run/model_1300.pt}"

if [ "$TOTAL_ITERATIONS" -le "$START_ITERATION" ]; then
  echo "TOTAL_ITERATIONS must be greater than $START_ITERATION" >&2
  exit 2
fi
if [ ! -f "$CHECKPOINT" ]; then
  echo "Resume checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi

REMAINING_ITERATIONS="$((TOTAL_ITERATIONS - START_ITERATION))"
TORCH_LIB="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"

export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export G1_FLAT_MAX_SPEED=0.5
export G1_JOINT_VISION_TRAIN=1
export G1_VISION_LR=5e-5
export G1_VISION_WEIGHT_DECAY=1e-4
export G1_VISION_BATCH_SIZE=64
export G1_VISION_INNER_STEPS=1

# At checkpoint 1300 the process-local counter was 1300 * 24 = 31200.
# The offset keeps the upper-body action scale at its checkpoint value
# (about 0.65) instead of locking the arms again after resume.
export G1_UPPER_BODY_STEP_OFFSET=31200

echo "[resume] checkpoint: $CHECKPOINT"
echo "[resume] iterations: $START_ITERATION -> $TOTAL_ITERATIONS (remaining $REMAINING_ITERATIONS)"
echo "[resume] parallel environments: $NUM_ENVS"

"$PYTHON_BIN" scripts/rsl_rl/train.py \
  --task=Unitree-G1-Velocity-Flat-MID360S \
  --num_envs="$NUM_ENVS" \
  --seed=2025 \
  --headless \
  --max_iterations="$REMAINING_ITERATIONS" \
  --logger=tensorboard \
  --run_name="$RUN_NAME" \
  --resume \
  --checkpoint="$CHECKPOINT"

