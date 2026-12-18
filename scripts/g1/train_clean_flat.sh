#!/bin/bash
# Train flat walking in clean 100-iteration blocks with independent validation.
set -euo pipefail
cd "$(dirname "$0")/../.."

export LD_LIBRARY_PATH="/opt/conda/envs/isaaclab/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
conda_python=/opt/conda/bin/conda
train_envs="${NUM_ENVS:-512}"
block_iterations="${BLOCK_ITERATIONS:-100}"
max_blocks="${MAX_BLOCKS:-100}"
validation_envs="${VALIDATION_ENVS:-32}"
validation_steps="${VALIDATION_STEPS:-1000}"
min_pass_rate="${MIN_PASS_RATE:-0.95}"
log_root=logs/rsl_rl/g1_stair_closeeye
results=outputs/clean_flat_validation
checkpoint="${START_CHECKPOINT:-}"
speed_max="${START_SPEED_MAX:-0.3}"
stage="${START_STAGE:-1}"
first_block="${START_BLOCK:-1}"

mkdir -p "$results"

for block in $(seq "$first_block" "$max_blocks"); do
  export G1_FLAT_MAX_SPEED="$speed_max"
  if [[ -n "$checkpoint" ]]; then
    resume_args=(
      --resume
      --checkpoint "$checkpoint"
    )
  else
    resume_args=()
  fi

  "$conda_python" run --no-capture-output -n isaaclab \
    env ACCEPT_EULA=Y PYTHONUNBUFFERED=1 \
    python scripts/rsl_rl/train.py \
      --task=Unitree-G1-Velocity-Flat-CloseEye \
      --num_envs="$train_envs" \
      --seed=2025 \
      --headless \
      --max_iterations="$block_iterations" \
      --logger=tensorboard \
      --log_project_name=g1_stair_closeeye \
      --run_name="clean_flat_stage${stage}" \
      "${resume_args[@]}"

  checkpoint=$(find "$log_root" -name 'model_*.pt' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
  "$conda_python" run --no-capture-output -n isaaclab \
    env ACCEPT_EULA=Y PYTHONUNBUFFERED=1 G1_FLAT_MAX_SPEED="$speed_max" \
    python scripts/rsl_rl/validate_policy.py \
      --checkpoint "$checkpoint" \
      --output "$results/stage${stage}_block_${block}.json" \
      --num_envs "$validation_envs" \
      --steps "$validation_steps" \
      --min-pass-rate "$min_pass_rate" \
      --headless | tee "$results/stage${stage}_block_${block}.log"

  if grep -q 'VALIDATION_PASS' "$results/stage${stage}_block_${block}.log"; then
    if [[ "$stage" == "1" ]]; then
      speed_max=0.5
      stage=2
      echo "Stage 1 passed; expanding flat speed range to 0.2-0.5 m/s."
    else
      echo "Stage 2 passed; clean flat training complete."
      exit 0
    fi
  fi
done

echo "Maximum training blocks reached without passing validation."
exit 1
