"""
bash bash/play.sh high_level/t1_11kp/box/student/0308_hlv1_student cuda:0 --record_video --record_camera --proj_name my_test --exptid 001
"""

export CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib
export WANDB_ENTITY=SMLR-2025

# 1. Get the directory where THIS script is (project_root/bash)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 2. Go up to the project_root, then into the first legged_gym folder
TARGET_PATH="$(cd "$SCRIPT_DIR/../legged_gym" && pwd)"
export PYTHONPATH="$TARGET_PATH:$PYTHONPATH"
echo "PYTHONPATH updated with: $TARGET_PATH"

LOG_PATH=${1:-"t1"}
DEVICE=${2:-"cuda:0"}

shift 2 # This "consumes" the first 2 positional args so they don't repeat in $@
python legged_gym/legged_gym/scripts/play.py \
    --log_path "${LOG_PATH}" \
    --device "${DEVICE}" \
    "$@"  # This passes everything else you type