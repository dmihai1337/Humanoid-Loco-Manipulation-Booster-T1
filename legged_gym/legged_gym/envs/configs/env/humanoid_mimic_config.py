from .humanoid_char_config import HumanoidCharCfg
from typing import List, Dict, Any, Union

class HumanoidMimicCfg(HumanoidCharCfg):
    class env(HumanoidCharCfg.env):
        enable_mimic = True
        enable_early_termination: bool = True
        pose_termination: bool = True
        pose_termination_dist: float = 0.7
        root_tracking_termination_dist = 0.7

        enable_tar_obs = False
        tar_obs_steps: List[int] = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
        
        rand_reset: bool = True
        ref_char_offset = 0.0

        global_obs: bool = False
        track_root: bool = False

        dof_err_w = [
            0.3, 0.3, 
            0.8, 0.8, 1.0, 0.6, 
            0.8, 0.8, 1.0, 0.6, 
            0.6, 
            1.0, 0.8, 0.8, 1.0, 0.5, 0.5, 
            1.0, 0.8, 0.8, 1.0, 0.5, 0.5
        ]