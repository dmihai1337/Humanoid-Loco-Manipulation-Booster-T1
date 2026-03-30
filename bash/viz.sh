#!/usr/bin/env bash
set -euo pipefail

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${CONDA_PREFIX}/lib"

# Usage: bash viz.sh [visual|test]
ENV_TYPE="${1:-visual}"

python legged_gym/legged_gym/scripts/viz.py \
  --num_envs 1 \
  --env_id 0 \
  --env_type "${ENV_TYPE}" \
  --eye_body head_eye \
  --cam_width 320 \
  --cam_height 240 \
  --cam_fov 90 \
  --cam_near 0.05 \
  --cam_far 5.0 \
  --cam_offset 0,0,0 \
  --cam_rpy 0,0,0
