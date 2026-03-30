from typing import List, Dict, Any, Union
from .base_config import VisualMimicPrivCfg
from legged_gym import LEGGED_GYM_ROOT_DIR
from termcolor import cprint

from typing_extensions import override

class VisualMimicHighLevelCfg(VisualMimicPrivCfg):
    seed = 1

    class env(VisualMimicPrivCfg.env):
        low_level_num_actions = 23
        low_level_history_len = 10
        low_level_num_observations = 0 # calculated later
        low_level_num_mimic_obs = 0 # calcualted later
        low_level_num_obs_single = 0 # calculated later
        low_level_n_proprio = 0 # calculated later
        low_level_num_privileged_observations = 0 # calculated later

        use_visual_obs = False
        n_box_obs = 0

        # Camera visualization for debugging (will be enabled in debug mode)
        enable_camera_viz = False

    def get_proprio_components(self):
        proprio_components = {
        "base_ang_vel": 3,
        "imu_obs": 2,
        "dof_pos": self.env.low_level_num_actions, # self.low_level_num_actions
        "dof_vel": self.env.low_level_num_actions,
        "action_history": self.env.low_level_num_actions,
        }
        return proprio_components

    def get_low_level_proprio_components(self):
        proprio_components = {
        "base_ang_vel": 3,
        "imu_obs": 2,
        "dof_pos": self.env.low_level_num_actions, # self.low_level_num_actions
        "dof_vel": self.env.low_level_num_actions,
        "action_history": self.env.low_level_num_actions,
        }
        return proprio_components
    
    def get_low_level_delta_mimic_dim(self):
        delta_mimic_dim = {
            "root_pos": 3,
            "keybody_positions": self.env.num_key_bodies * 3
        }
        return delta_mimic_dim

    def get_priv_info_components(self):
        return {
            "lin_vel": 3,
            "root_height": 1,
            "key_body_pos": 3 * self.env.num_key_bodies,
            "contact": 2,
            "mass_params": 4,
            "friction": 1,
            "motor_strengths": 2 * self.env.low_level_num_actions
        }
    
    def get_total_proprio_obs(self):
        proprio_dict = self.get_proprio_components()
        self.env.n_proprio = sum(proprio_dict.values())
        return self.env.n_proprio
        

    class rewards(VisualMimicPrivCfg.rewards):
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

    def post_init(self):
        """Calculates dependent variables."""
        super().post_init()
        e = self.env

        cprint(f"[{self.__class__.__name__}] Observation Configuration:", "cyan", attrs=["bold"])
        cprint(f"  > number of key bodies:           {e.num_key_bodies}", "cyan")
        # --- HIGH LEVEL (STUDENT/TEACHER) CALCULATION ---
        e.delta_mimic_dim = 3 + 3*e.num_key_bodies
        e.num_motion_steps = len(e.tar_obs_steps)
        e.n_priv_mimic_obs = 0
        self.asset.dof_armature = [0.005] * e.num_actions

        if e.obs_type == "student":
            e.n_obs_single = self.get_total_proprio_obs()
            proprio_dict = self.get_proprio_components()
            priv_dict = self.get_priv_info_components()
            e.n_priv_info = sum(priv_dict.values())
            e.n_proprio = sum(proprio_dict.values())
            e.n_priv_obs_single = self.env.n_proprio + self.env.n_priv_info + self.env.n_box_obs # TODO: Dirty fix observations sizes for box obs should be loaded differently
            e.num_observations = e.n_obs_single * (e.history_len + 1)
            e.num_privileged_obs = e.n_priv_obs_single

        elif e.obs_type == "priv":
            # Aggregate High-Level Single Step
            priv_dict = self.get_priv_info_components()
            self.env.n_priv_info = sum(priv_dict.values())
            e.n_obs_single = self.get_total_proprio_obs() + self.env.n_priv_info
            e.n_priv_obs_single = e.n_obs_single
            
            # Apply History and Visuals
            e.num_observations = e.n_obs_single * (e.history_len + 1)
            e.num_privileged_obs = e.n_obs_single

        else:
            raise ValueError("Observation type not known. Should be either <student> or <teacher>")
        
        # 3. List Expansions (Asset & Control)

        # Cyan Debug Output
        cprint(f"[{self.__class__.__name__}] Observation Dimensions:", "cyan", attrs=["bold"])
        cprint(f"  > n_proprio:           {e.n_proprio}", "cyan")
        cprint(f"  > n_priv_info:         {e.n_priv_info}", "cyan")
        cprint(f"  > delta_mimic_dim:     {e.delta_mimic_dim}", "cyan")
        cprint(f"  > n_priv_mimic_obs:    {e.n_priv_mimic_obs}", "cyan")
        cprint(f"  > n_obs_single:        {e.n_obs_single}", "cyan")
        cprint(f"  > num_observations:    {e.num_observations}", "cyan")
        cprint(f"  > num_privileged_obs:  {e.num_privileged_obs}", "cyan")

        # --- LOW LEVEL (SKILL/MOTOR) CALCULATION ---
        # These dimensions are critical for the Modular Skill Library's real-time performance[cite: 36, 48].
        low_level_proprio_dict = self.get_low_level_proprio_components()
        delta_mimic_dim = sum(self.get_low_level_delta_mimic_dim().values())

        e.low_level_n_proprio = sum(low_level_proprio_dict.values())
        e.low_level_num_mimic_obs = delta_mimic_dim # Often mirrors single step in skill policies [cite: 146]
        low_level_n_priv_mimic_obs = 20 * e.low_level_num_mimic_obs
        low_level_n_priv_info = (
            3 + 1 + 3 * e.num_key_bodies + 2 + 4 + 1 + 2 * e.low_level_num_actions
        )

        # Aggregate Low-Level Single Step
        e.low_level_num_obs_single = e.low_level_n_proprio + delta_mimic_dim
        # Apply History (Low-level skills often use 50Hz control frequency) [cite: 139]
        e.low_level_num_observations = e.low_level_num_obs_single * (e.low_level_history_len + 1)
        e.low_level_num_privileged_observations = low_level_n_priv_mimic_obs + e.low_level_n_proprio + low_level_n_priv_info

        # Cyan Debug Output for Low Level
        cprint(f"[{self.__class__.__name__}] Low-Level Skill Dimensions:", "cyan", attrs=["bold"])
        cprint(f"  > delta_mimic_dim:          {delta_mimic_dim}", "cyan")
        cprint(f"  > low_level_n_proprio:      {e.low_level_n_proprio}", "cyan")
        cprint(f"  > low_level_num_obs_single: {e.low_level_num_obs_single}", "cyan")
        cprint(f"  > low_level_num_obs:        {e.low_level_num_observations}", "cyan")
        cprint(f"  > low_level_num_priv_obs:   {e.low_level_num_privileged_observations}", "cyan")

class BoxMixin:
    """
    Mixin to add box configuration and update observations without 
    re-implementing the entire component function.
    """
    class env:
        n_box_obs = 6  # box pos (3) + box lin vel (3)
        use_box_in_proprio = True

    def get_proprio_components(self):
        components = super().get_proprio_components()
        if self.env.use_box_in_proprio:
            components["box_obs"] = self.env.n_box_obs
            print(f"[{self.__class__.__name__}] BoxMixin: Dimensions expanded for box tracking.")
        return components

    class box:
        size = [1.0, 1.0, 1.0]
        offset = [2.0, 0.0, 0.0]
        density = 5.0
        friction = 0.2
        restitution = 0.0
        fixed_base = False
        obs_local = True
        obs_vel = True

    class rewards:
        force_des = 50.0
        base_move_mode = "towards"  # "towards" | "any"

        approach = {"scale": 20.0}
        base_move = {"scale": 5.0}
        forward_progress = {"scale": 20.0}
        force = {"scale": 10.0}
        look_at_object = {"scale": 2.0}
        drift = {"scale": 1.0}
        tracking_feet_height = {"scale": 5.0}
        tilt_penalty = {"scale": 1.0}
        gait_enforcement = {"scale": 5.0}
        upright_pitch = {"scale": -2.0}
        
        target_feet_height = 0.1
        minimal_root_displacement = 1e-3


class VisualMixin:
    """Mixin for camera hardware and sensor configurations."""
    class env:
        use_visual_obs = False
        enable_camera_viz = False

    def get_total_proprio_obs(self):
        num_obs_single = super().get_total_proprio_obs()
        if self.env.use_visual_obs:
            num_obs_single += self.visual.embed_dim
        return num_obs_single
    
    class terrain:
        mesh_type = 'plane'  # Fix rendering order with box

    class visual:
        enabled = False  # Teacher does not use camera; students override to True.
        use_depth = True
        use_rgb = True
        encoder_type = "dinov2"  # cnn | vit | dinov2
        embed_dim = 384  # DINOv2 ViT-S/14 native output is 384-dim
        width = 84
        height = 84
        horizontal_fov = 87
        near_clip = 0.01  # Increased from 0.0 to fix rendering order issues
        far_clip = 2.0
        update_interval = 1
        normalize_depth = True
        normalize_rgb = True
        freeze_encoder = True
        use_gpu_tensors = True

class FrozenStudentMixin:
    """
    Mixin for frozen student policy configuration and 
    related dimension tracking.
    """
    class frozen_student:
        # visual mimic student policy (t1_stu_rl) by default
        variant = "visual"  # visual | test 
        proj_name = "t1_stu_rl"
        experiment_name = "1223_walk_rlbcstu"
        checkpoint = 10000
        model_path = ""  # optional absolute/relative path override
        normalize_obs = True
        delta_clip = 0.05
        apply_noise = False

    class env:
        low_level_num_actions = 23
        history_len = 5

        # These dimensions are often used to bridge high-level plans 
        # and low-level skill commands[cite: 47, 80].
        delta_student_dim = 3 + 3 * 11 
        num_actions = 3 + 3 * 11 # Explicitly set to match delta_student_dim

    
### WITH BOX & VISUAL & FROZEN STUDENT
class VisualMimicHighLevelBoxCameraCfg(BoxMixin, VisualMixin, FrozenStudentMixin, VisualMimicHighLevelCfg):
    # Explicitly merge the nested 'env' classes from all parents
    class env(BoxMixin.env,VisualMixin.env,FrozenStudentMixin.env, VisualMimicHighLevelCfg.env):
        pass

    class rewards(BoxMixin.rewards, VisualMimicHighLevelCfg.rewards):
        pass

    class terrain(VisualMixin.terrain,VisualMimicHighLevelCfg.terrain):
        pass

    # Include 'box' (only from BoxMixin)
    class box(BoxMixin.box):
        pass