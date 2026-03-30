from typing import List, Dict, Any, Union
from legged_gym.envs.configs.env.humanoid_mimic_config import HumanoidMimicCfg
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.configs.base_config import BaseConfig
from termcolor import cprint

class VisualMimicPrivCfg(HumanoidMimicCfg):
    seed = 1

    class env(HumanoidMimicCfg.env):
        num_key_bodies: int = 0
        
        history_encoding: bool = True
        contact_buf_len: int = 10
        root_state_observation_size = 3

        # --- Placeholders (Calculated in post_init) ---
        delta_mimic_dim: int = 0
        n_priv_mimic_obs: int = 0
        n_priv_info: int = 0
        n_priv_obs_single: int = 0
        n_obs_single: int = 0
        num_motion_steps: int = 0
        
    class asset(HumanoidMimicCfg.asset):
        file: str = ''
        
        # Template: link_name = str|list #  Requirments based on usage in legged_robot.py and t1_mimic_distill.py
        torso_name: str = '' # require full link names，single string
        chest_name: str = ''
        thigh_name: str = ''
        shank_name: str = ''
        foot_name: str = ''

        waist_name: List[str] = []
        upper_arm_names: List[str] = []
        lower_arm_name: str = ''
        hand_name: List[str] = []
        feet_bodies: List[str] = []
        
        n_lower_body_dofs: int = 0
        lower_body_dofs_at_end: bool = True
        
        penalize_contacts_on: List[str] = []# require partial link names, list of strings
        terminate_after_contacts_on: List[str] = [] # require partial link names, list of strings

        # Placeholder
        dof_armature: List[float] = []
        
        collapse_fixed_joints: bool = False
        waist_dof_idx = []
        ankle_dof_idx = []

        augment_body_pos_function = None

    class rewards(HumanoidMimicCfg.rewards):
        feet_slip = {"scale": -0.1}
        feet_contact_forces = {"scale": -5e-4}
        feet_stumble = {"scale": -1.25}
        
        dof_pos_limits = {"scale": -5.0}
        dof_torque_limits = {"scale": -1.0}
        dof_vel = {"scale": -1e-4}
        dof_acc = {"scale": -5e-8}
        action_rate = {"scale": -0.01}
        
        ang_vel_xy = {"scale": -0.01}
        
        ankle_dof_acc = {"scale": -1e-7}
        ankle_dof_vel = {"scale": -2e-4}
        
    class motion(HumanoidMimicCfg.motion):
        motion_curriculum: bool = True
        motion_curriculum_gamma: float = 0.01
        
        key_bodies: List[str] = []
        upper_key_bodies: List[str] = []
        
        motion_file = f"{LEGGED_GYM_ROOT_DIR}/motion_data_configs/twist_dataset_t1_walking.yaml"
        reset_consec_frames: int = 30