
"""
# Train Teacher
bash bash/train.sh t1_11kp teacher hl box cuda:0 0308_hl_teacher

# Train Student
bash bash/train.sh t1_11kp student hl box cuda:0 0308_hlv1_student --teacher_exptid 0202_hlv1_teacher --teacher_proj_name t1_priv_mimic_box_visual
"""

export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib
export WANDB_ENTITY=SMLR-2025

# 1. Get the directory where THIS script is (project_root/bash)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 2. Go up to the project_root, then into the first legged_gym folder
TARGET_PATH="$(cd "$SCRIPT_DIR/../legged_gym" && pwd)"
export PYTHONPATH="$TARGET_PATH:$PYTHONPATH"
echo "PYTHONPATH updated with: $TARGET_PATH"

ROBOT=${1:-"t1"}
ROLE=${2:-"teacher"}
LEVEL=${3:-"hl"}
SCENARIO=${4:-"box"}
DEVICE=${5:-"cuda:0"}
EXPTID=${6:-"default_exp"}

shift 6 # This "consumes" the first 6 positional args so they don't repeat in $@

python legged_gym/legged_gym/scripts/train.py \
    --robot "${ROBOT}" \
    --role "${ROLE}" \
    --level "${LEVEL}" \
    --scenario "${SCENARIO}" \
    --device "${DEVICE}" \
    --exptid "${EXPTID}" \
    "$@"  # This passes everything else you type