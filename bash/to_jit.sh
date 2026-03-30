# bash to_jit.sh run_ll_stu
# Optional:
# bash to_jit.sh run_ll_stu /abs/path/to/checkpoint.pt /abs/path/to/env_cfg.yaml

cd legged_gym/legged_gym/scripts

exptid=${1}
model_path=${2}
env_cfg_path=${3}
proj_name="low_level/t1/base/student"

if [ -n "${model_path}" ]; then
python save_jit_stu_rlbc.py --robot "t1" \
                --proj_name "${proj_name}" \
                --exptid "${exptid}" \
                --model_path "${model_path}" \
                --env_cfg_path "${env_cfg_path}"
else
python save_jit_stu_rlbc.py --robot "t1" \
                --proj_name "${proj_name}" \
                --exptid "${exptid}" \
                --checkpoint -1
fi
