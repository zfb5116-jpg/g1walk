#!/bin/bash
# Stair curriculum. A new run starts at iteration 0.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH=/opt/conda/envs/isaaclab/lib/python3.11/site-packages/torch/lib
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi

python scripts/rsl_rl/train.py \
  --task=Unitree-G1-Velocity-Flat-CloseEye \
  --num_envs="${NUM_ENVS:-4096}" \
  --seed=2025 \
  --headless \
  --max_iterations="${MAX_ITERATIONS:-20000}" \
  --logger=tensorboard \
  --log_project_name=g1_stair_closeeye "$@"
