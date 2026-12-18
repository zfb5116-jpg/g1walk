#!/bin/bash
# Train a G1 stair policy from reconstructed MID360 terrain.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH="/opt/conda/envs/isaaclab/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"

python scripts/rsl_rl/train.py \
  --task="${TASK:-Unitree-G1-Velocity-Stairs-MID360}" \
  --num_envs="${NUM_ENVS:-4096}" \
  --seed="${SEED:-2025}" \
  --headless \
  --max_iterations="${MAX_ITERATIONS:-20000}" \
  --logger=tensorboard \
  --run_name="${RUN_NAME:-g1_mid360_stairs}" \
  "$@"
