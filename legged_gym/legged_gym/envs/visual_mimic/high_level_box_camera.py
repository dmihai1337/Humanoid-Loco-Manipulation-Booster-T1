from termcolor import cprint
import os
from typing import Optional, Tuple
from typing_extensions import override

import numpy as np
import torch
import torch.nn as nn

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_from_euler_xyz
from rsl_rl.modules import ActorCriticMimic
from rsl_rl.utils.normalizer import Normalizer
from isaacgym.torch_utils import quat_rotate

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.humanoid_char import convert_to_local_root_body_pos
from legged_gym.gym_utils.helpers import class_to_dict
from legged_gym.envs.configs.visual_mimic.high_level_config import VisualMimicHighLevelBoxCameraCfg
from legged_gym.envs.visual_mimic.high_level_box import VisualMimicHighLevelBox

from .modules.frozen_policy_loader import FrozenPolicyManager

class VisualMimicHighLevelBoxCamera(VisualMimicHighLevelBox):
    """Visual box distill env using visual-mimic delta obs."""

    def __init__(self, cfg: VisualMimicHighLevelBoxCameraCfg, sim_params, physics_engine, sim_device, headless,frozen_policy_model):
        """
        T1MimicDistillBoxVisual environemnt class init.
        
        Args:
        """
        # 1. Initialize the base environment and Mixin hardware
        # This sets up Isaac Gym, the robot actors, and the camera sensors

        # IMPORTANT: Separate camera system from visualization
        # - enable_camera: Controls whether to use camera system (depth/rgb + encoders)
        #   This should be True for visual env, regardless of headless mode
        #   Can be disabled via cfg.visual.enabled = False if needed
        # - enable_camera_viz: Controls whether to display OpenCV visualization windows
        #   This should only be True in debug/non-headless mode

        # Enable camera system by default (this is a visual env!)
        # Check cfg.visual.enabled if it exists, otherwise default to True
        visual_cfg_enabled = getattr(cfg.visual, "enabled", True) if hasattr(cfg, "visual") else True
        self.enable_camera = visual_cfg_enabled

        self.enable_camera_viz = getattr(cfg.env, "enable_camera_viz", False) or (not headless)
        self._headless = headless  # Store for later use

        from .modules.depth_camera_module import VisualModule
        # Always create visual module if camera is enabled (regardless of viz)
        self.visual_module = VisualModule(env=self, cfg=cfg) if self.enable_camera else None
        self.camera_viz = None  # Will be initialized after super().__init__()

        from termcolor import cprint
        cprint(f"\n[Camera System] enabled={self.enable_camera}, viz={self.enable_camera_viz}, headless={headless}", "cyan", attrs=["bold"])

        self.frozen_policy_model = frozen_policy_model
        self.frozen_policy_manager = FrozenPolicyManager(env=self, cfg=cfg,frozen_policy_model=self.frozen_policy_model)
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.first_obs_run = True

        # Initialize camera visualizer ONLY if visualization is enabled
        if self.enable_camera_viz and self.visual_module:
            from .modules.camera_visualizer import CameraVisualizer
            self.camera_viz = CameraVisualizer(enable=True)
            cprint(f"[Camera Viz] OpenCV window enabled", "green")

    def _create_envs(self):
        # Prepare camera properties before creating envs
        if self.enable_camera and self.visual_module:
            self.visual_module.configure()
            self.visual_module.prepare_properties()

        # Call parent to create environments and actors
        super()._create_envs()

        # IMPORTANT: Create vision cameras BEFORE rendering cameras
        # This ensures vision cameras can use GPU tensors
        if self.enable_camera and self.visual_module:
            for i in range(self.num_envs):
                self.visual_module.add_camera_to_env(self.envs[i], self.actor_handles[i])
            cprint(f"✓ Attached {len(self.visual_module._vision_cam_handles)} vision cameras (GPU tensors)", "green")
        
        # Now create rendering cameras (they can use CPU)
        self._create_rendering_cameras_if_needed()

    def _create_rendering_cameras_if_needed(self):
        """Create rendering cameras for video recording. Called after vision cameras."""
        if not self.cfg.env.record_video:
            return
            
        import numpy as np
        camera_props = gymapi.CameraProperties()
        camera_props.width = 720*2
        camera_props.height = 480*2
        camera_props.enable_tensors = False  # Use CPU path for rendering
        
        self._rendering_camera_handles = []
        for i in range(self.num_envs):
            cam_pos = np.array([2, 0, 0.3])
            camera_handle = self.gym.create_camera_sensor(self.envs[i], camera_props)
            self._rendering_camera_handles.append(camera_handle)
            self.gym.set_camera_location(camera_handle, self.envs[i], gymapi.Vec3(*cam_pos), gymapi.Vec3(*0*cam_pos))
        cprint(f"✓ Attached {len(self._rendering_camera_handles)} rendering cameras (CPU)", "green")

    # NOTE: This _init_buffers is overridden by another one later in the class (line ~365)
    # Keeping this for _create_envs flow, but the actual buffer init happens in the override

    def visualize_cameras(self, env_id: int = 0):
        """Visualize camera images for debugging. Call this in step()."""
        if self.camera_viz and self.visual_module:
            # Print config info on first call
            if self.common_step_counter == 0:
                from termcolor import cprint
                cprint("\n=== Camera Visualization Config ===", "cyan", attrs=["bold"])
                cprint(f"  use_depth: {self.visual_module._use_depth}", "yellow")
                cprint(f"  use_rgb: {self.visual_module._use_rgb}", "yellow")
                cprint(f"  normalize_depth: {self.visual_module._visual_cfg.normalize_depth}", "yellow")
                cprint(f"  normalize_rgb: {self.visual_module._visual_cfg.normalize_rgb}", "yellow")
                cprint(f"  depth encoder: {self.visual_module.depth_encoder is not None}", "yellow")
                cprint(f"  rgb encoder: {self.visual_module.rgb_encoder is not None}", "yellow")

                # Debug: Print head_eye and box positions
                head_eye_idx = self.gym.find_actor_rigid_body_handle(self.envs[env_id], self.actor_handles[env_id], "head_eye")
                if head_eye_idx != -1:
                    head_eye_pos = self.rigid_body_states[env_id, head_eye_idx, :3]
                    head_eye_quat = self.rigid_body_states[env_id, head_eye_idx, 3:7]
                    cprint(f"\n  head_eye position (world): {head_eye_pos.cpu().numpy()}", "magenta")
                    cprint(f"  head_eye quaternion: {head_eye_quat.cpu().numpy()}", "magenta")

                box_pos = self.box_root_states[env_id, :3]
                root_pos = self.root_states[env_id, :3]
                cprint(f"  box position (world): {box_pos.cpu().numpy()}", "magenta")
                cprint(f"  robot root position: {root_pos.cpu().numpy()}", "magenta")
                cprint(f"  box relative to robot: {(box_pos - root_pos).cpu().numpy()}\n", "magenta")

            # Get camera images every N steps to avoid slowdown
            if self.common_step_counter % 10 == 0:  # Update every 10 steps
                depth, rgb = self.visual_module._get_camera_images()

                # Get encoder features for visualization (if using DINOv2 or other encoders)
                depth_features, rgb_features = None, None
                if hasattr(self.visual_module, 'get_encoder_features_for_viz'):
                    depth_features, rgb_features = self.visual_module.get_encoder_features_for_viz()

                    # Debug output on first call
                    if self.common_step_counter == 10:
                        from termcolor import cprint
                        cprint("\n[Encoder Features Debug]", "yellow", attrs=["bold"])
                        cprint(f"  depth_features: {depth_features.shape if depth_features is not None else 'None'}", "yellow")
                        cprint(f"  rgb_features: {rgb_features.shape if rgb_features is not None else 'None'}\n", "yellow")

                # Debug on first few frames
                debug = self.common_step_counter < 50
                self.camera_viz.visualize(
                    rgb=rgb,
                    depth=depth,
                    rgb_features=rgb_features,
                    depth_features=depth_features,
                    env_id=env_id,
                    debug=debug
                )

    def post_physics_step(self):
        """Override to add camera visualization."""
        super().post_physics_step()
        # Visualize cameras in debug mode
        if self.camera_viz:
            self.visualize_cameras(env_id=0)

    def _compute_proprio_obs(self, include_box: bool, apply_noise: bool = True) -> torch.Tensor:
        # Compute roll and pitch from current quaternion (instead of using self.roll/pitch which may not be initialized yet)
        from legged_gym.envs.base.legged_robot import euler_from_quaternion
        roll, pitch, _ = euler_from_quaternion(self.base_quat)
        imu_obs = torch.stack((roll, pitch), dim=1)

        proprio_components = [
                ("Base Ang Vel", self.base_ang_vel * self.obs_scales.ang_vel),
                ("IMU Obs", imu_obs),
                ("Reindexed DOF Pos", self.reindex((self.dof_pos - self.default_dof_pos_all) * self.obs_scales.dof_pos)),
                ("Reindexed DOF Vel", self.reindex(self.dof_vel * self.obs_scales.dof_vel)),
                ("Action History", self.reindex(self.action_history_buf[:, -1])),
            ]

        # Print dimensions only on the first pass
        if getattr(self, "first_proprio_run", True):
            print("\n" + "="*50)
            cprint("PROPRIO OBSERVATION DIMENSIONS:", "cyan", attrs=["bold"])
            print("-" * 50)
            total_dim = 0
            
            for name, tensor in proprio_components:
                dim_size = tensor.shape[-1]
                total_dim += dim_size
                cprint(f"{name:20} | Shape: {list(tensor.shape)} | Dim: {dim_size}", "cyan")
            
            print("-" * 50)
            cprint(f"{'TOTAL PROPRIO DIM':20} | {total_dim}", "cyan", attrs=["underline"])
            print("="*50 + "\n")
            
            expected_dim = self.cfg.env.n_proprio
            if getattr(self.cfg.env, "use_box_in_proprio", False):
                expected_dim = self.cfg.env.n_proprio - self.cfg.env.n_box_obs
            assert total_dim == expected_dim, \
                f"Proprio mismatch! Calculated {total_dim}, expected {expected_dim}"
            
            self.first_proprio_run = False

        # Concatenate the tensors (extracting the second element of each tuple)
        proprio_obs_buf = torch.cat([c[1] for c in proprio_components], dim=-1)

        if include_box:
            proprio_obs_buf = torch.cat((proprio_obs_buf, self._get_box_obs()), dim=-1)
        if apply_noise and self.cfg.noise.add_noise:
            noise_scale_vec = self.noise_scale_vec[:, : proprio_obs_buf.shape[1]]
            if self.headless:
                scale = min(self.total_env_steps_counter / (self.cfg.noise.noise_increasing_steps * 24), 1.0)
                proprio_obs_buf += (2 * torch.rand_like(proprio_obs_buf) - 1) * noise_scale_vec * scale
            else:
                proprio_obs_buf += (2 * torch.rand_like(proprio_obs_buf) - 1) * noise_scale_vec
        dof_vel_start_dim = 5 + self.dof_pos.shape[1] # 5 should be a parameter
        ankle_idx = [15, 16, 21, 22] # should be a parameter as well
        proprio_obs_buf[:, [dof_vel_start_dim + i for i in ankle_idx]] = 0.0
        return proprio_obs_buf

    #     # List comprehension is very efficient in Python
    #     obs_list = [getattr(self, name) for name in self.cfg.env.privileged_attribute_names]
    #     return torch.cat(obs_list, dim=-1)

    def _get_key_body_pos(self):
        """Encapsulated logic for body positions."""
        key_body_pos_world = self.rigid_body_states[:, self._key_body_ids, :3]
        key_body_pos_rel = key_body_pos_world - self.root_states[:, None, :3]
        
        if not self.global_obs:
            key_body_pos = convert_to_local_root_body_pos(self.root_states[:, 3:7], key_body_pos_rel)
        else:
            key_body_pos = key_body_pos_rel
            
        return key_body_pos.reshape(self.num_envs, -1)

    def compute_privileged_observation(self,key_body_pos):
        if self.cfg.domain_rand.domain_rand_general:
            # Define the components in a list for both printing and concatenation
            # This ensures the order of printing matches the order of concatenation
            priv_components = [
                ("Base Lin Vel", self.base_lin_vel),
                ("Root Height", self.root_states[:, 2:3]),
                ("Key Body Pos", key_body_pos),
                ("Contact States", (self.contact_forces[:, self.feet_indices, 2] > 5.0).float()),
                ("Mass Params", self.mass_params_tensor),
                ("Friction Coeffs", self.friction_coeffs_tensor),
                ("Motor Strength 0", (self.motor_strength[0] - 1).unsqueeze(-1) if self.motor_strength[0].dim()==0 else self.motor_strength[0]-1),
                ("Motor Strength 1", (self.motor_strength[1] - 1).unsqueeze(-1) if self.motor_strength[1].dim()==0 else self.motor_strength[1]-1),
            ]

            # Check if we have printed dimensions yet (initialize self.first_obs_run = True in __init__)
            if getattr(self, "first_obs_run", True):
                print("\n" + "="*50)
                print("PRIVILEGED INFORMATION DIMENSIONS:")
                print("-"*50)
                total_dim = 0
                for name, tensor in priv_components:
                    # Get the last dimension (the feature size)
                    dim_size = tensor.shape[-1]
                    total_dim += dim_size
                    print(f"{name:20} | Shape: {list(tensor.shape)} | Dim: {dim_size}")
                
                print("-"*50)
                print(f"{'TOTAL PRIV DIM':20} | {total_dim}")
                print("="*50 + "\n")
                self.first_obs_run = False # Ensure this only runs once

            # Concatenate using the values from our list
            priv_info = torch.cat([c[1] for c in priv_components], dim=-1)
            return priv_info

    @override
    def compute_observations(self):
        # 1. Basic Setup
        self.base_yaw_quat = quat_from_euler_xyz(0 * self.yaw, 0 * self.yaw, self.yaw)

        # 2. Proprioceptive Observation (Shared by Student and Teacher)
        # Includes: Ang Vel, IMU, DOF pos/vel, last actions, and optionally the box pos
        proprio_obs = self._compute_proprio_obs(
            include_box=getattr(self.cfg.env, "use_box_in_proprio", False),
            apply_noise=True,
        )

        key_body_pos = self._get_key_body_pos()

        # Student Observation: Proprioception [+ Vision]
        visual_emb = None
        if getattr(self.cfg.env, "use_visual_obs", False):
            if self.visual_module is not None:
                visual_emb = self.visual_module._get_visual_embedding()
            else:
                visual_emb = torch.zeros(
                    self.num_envs,
                    self.cfg.visual.embed_dim,
                    device=self.device,
                )
        student_components = [proprio_obs]
        if visual_emb is not None and visual_emb.numel() > 0:
            student_components.append(visual_emb)
        student_obs = torch.cat(student_components, dim=-1)

        # Assemble Teacher Observation (Proprio + Privileged)
        privileged_obs = self.compute_privileged_observation(key_body_pos)
        if self.obs_type == "priv":
            self.privileged_obs_buf = torch.cat((proprio_obs, privileged_obs), dim=-1) # TODO: self._get_box_obs() should be optional here
        else:
            self.privileged_obs_buf = torch.cat((proprio_obs, privileged_obs,self._get_box_obs()), dim=-1) # TODO: self._get_box_obs() should be optional here
        
        current_obs = self.privileged_obs_buf if self.obs_type == "priv" else student_obs

        # Apply History and Finalize Buffer
        self.obs_buf = self._update_history_buffer(current_obs)

        # --- YELLOW LOGGING FOR FINAL BUFFERS ---
        if getattr(self, "first_main_obs_run", True):
            print("\n" + "!"*50)
            cprint("FINAL CONSOLIDATED OBSERVATION BUFFERS:", "cyan", attrs=["bold"])
            print("-" * 50)
            cprint(f"{'Student Obs Shape':25} | {list(student_obs.shape)}", "cyan")
            cprint(f"{'Privileged Obs Buf Shape':25} | {list(self.privileged_obs_buf.shape)}", "cyan")
            cprint(f"{'Selected Obs Type':25} | {self.obs_type}", "cyan")
            cprint(f"{'Current Obs Shape':25} | {list(current_obs.shape)}", "cyan")
            cprint(f"{'Final obs_buf':25} | {list(self.obs_buf.shape)}", "cyan")
            print("-" * 50)
            
            # Verify the dimensions match the configuration
            if self.obs_type == "priv":
                assert self.privileged_obs_buf.shape[-1] == self.cfg.env.num_privileged_obs, \
                    f"Teacher dim mismatch! Got {self.privileged_obs_buf.shape[-1]}, expected {self.cfg.env.num_privileged_obs}"
            
            print("!"*50 + "\n")
            self.first_main_obs_run = False
        # ----------------------------------------


    def _update_history_buffer(self, current_obs):
        """Encapsulates the history logic to keep compute_observations clean."""
        if self.cfg.env.history_len <= 0:
            return current_obs

        # Identify recently reset environments to initialize their history
        reset_env_mask = (self.episode_length_buf <= 1)[:, None, None]
        
        # Update history: If reset, fill with current; else shift and append
        new_history_step = current_obs.unsqueeze(1)
        self.obs_history_buf = torch.where(
            reset_env_mask,
            new_history_step.repeat(1, self.cfg.env.history_len, 1),
            torch.cat([self.obs_history_buf[:, 1:], new_history_step], dim=1)
        )

        # Flatten history and concatenate with the current state
        history_flattened = self.obs_history_buf.view(self.num_envs, -1)
        return torch.cat([current_obs, history_flattened], dim=-1)

    @override # Defined in HumanoidChar
    def reindex_action(self,actions):
        """
        Incorporating low level actor to receive low level actions with scaling.
        """
        actions = actions.to(self.device)
        self.last_high_level_actions = actions.clone()

        # 1. Extract scaling parameters from the normalizer
        mean = self.frozen_policy_manager._frozen_normalizer.get_mean()
        std = self.frozen_policy_manager._frozen_normalizer.get_std()
        
        # Identify the 'mimic' slice (the high-level command part)
        mimic_dim = self.frozen_policy_manager._frozen_n_mimic_obs

        # 2. Scale the high-level actions (Unnormalization)
        # actions [-1, 1] * std + mean -> Physical Target Units
        scaled_actions = actions * (2.0 * std[:mimic_dim]) + mean[:mimic_dim]

        # 3. Pass the SCALED actions to the low-level policy manager
        # Usage of scaled_actions for observation building and policy execution
        self._last_frozen_single_obs = self.frozen_policy_manager._build_frozen_single_obs(scaled_actions)
        low_level_action = self.frozen_policy_manager._get_frozen_policy_action(scaled_actions)
        
        action_tensor = self.reindex(low_level_action)
        
        # Return the original tanh actions (for logging/RL) and the final joint tensor
        return actions, action_tensor
    
    @override # Defined in HumanoidChar
    def update_additional_buffers(self):
        if self._last_frozen_single_obs is not None:
            self.frozen_policy_manager._update_frozen_obs_history(self._last_frozen_single_obs)


    def _init_buffers(self):
        super()._init_buffers()
        self.frozen_policy_manager.init_low_level_action_buffers()
        self.frozen_policy_manager.init_frozen_obs_history()

        # Logging buffers for approach distance (hand <-> box)
        self._approach_dist_sum = torch.zeros(self.num_envs, device=self.device)
        self._approach_dist_l_sum = torch.zeros(self.num_envs, device=self.device)
        self._approach_dist_r_sum = torch.zeros(self.num_envs, device=self.device)
        # Logging buffers for box movement (relative to episode init pos)
        self._box_episode_init_pos = self.box_root_states[:, :3].clone()
        self._box_move_dist_max = torch.zeros(self.num_envs, device=self.device)
        # Logging buffers for base movement (relative to episode init pos, XY only)
        self._base_episode_init_pos = self.root_states[:, :2].clone()
        self._base_move_dist_max = torch.zeros(self.num_envs, device=self.device)
        # Logging buffers for force reward diagnostics
        self._force_obj_sum = torch.zeros(self.num_envs, device=self.device)
        self._force_diff_sum = torch.zeros(self.num_envs, device=self.device)
        self._force_obj_last = torch.zeros(self.num_envs, device=self.device)
        self._force_diff_last = torch.zeros(self.num_envs, device=self.device)

        # Initialize visual modules if camera system is enabled
        from termcolor import cprint
        cprint(f"\n[_init_buffers] enable_camera={self.enable_camera}, visual_module={self.visual_module is not None}", "magenta", attrs=["bold"])
        if self.enable_camera and self.visual_module:
            cprint("[_init_buffers] Calling _init_visual_modules()...", "magenta")
            self.visual_module._init_visual_modules()
        else:
            cprint(f"[_init_buffers] NOT calling _init_visual_modules() - enable_camera={self.enable_camera}, visual_module exists={self.visual_module is not None}", "red", attrs=["bold"])

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return

        # compute average approach distance before super() resets episode_length_buf
        if hasattr(self, "_approach_dist_sum"):
            denom = torch.clamp(self.episode_length_buf[env_ids].float(), min=1.0)
            mean_dist = torch.mean(self._approach_dist_sum[env_ids] / denom)
            mean_dist_l = torch.mean(self._approach_dist_l_sum[env_ids] / denom)
            mean_dist_r = torch.mean(self._approach_dist_r_sum[env_ids] / denom)
        else:
            mean_dist = None
            mean_dist_l = None
            mean_dist_r = None
        if hasattr(self, "_box_move_dist_max"):
            mean_box_move_dist = torch.mean(self._box_move_dist_max[env_ids])
        else:
            mean_box_move_dist = None
        if hasattr(self, "_base_move_dist_max"):
            mean_base_move_dist = torch.mean(self._base_move_dist_max[env_ids])
        else:
            mean_base_move_dist = None
        if hasattr(self, "_force_obj_sum"):
            denom = torch.clamp(self.episode_length_buf[env_ids].float(), min=1.0)
            mean_force_obj = torch.mean(self._force_obj_sum[env_ids] / denom)
            mean_force_diff = torch.mean(self._force_diff_sum[env_ids] / denom)
        else:
            mean_force_obj = None
            mean_force_diff = None

        super().reset_idx(env_ids)

        if mean_dist is not None:
            self.extras["episode"]["metric_approach_dist"] = mean_dist
            self.extras["episode"]["metric_approach_dist_l"] = mean_dist_l
            self.extras["episode"]["metric_approach_dist_r"] = mean_dist_r
            self._approach_dist_sum[env_ids] = 0.0
            self._approach_dist_l_sum[env_ids] = 0.0
            self._approach_dist_r_sum[env_ids] = 0.0
        if mean_box_move_dist is not None:
            self.extras["episode"]["metric_box_move_dist"] = mean_box_move_dist
            self._box_move_dist_max[env_ids] = 0.0
        if hasattr(self, "_box_episode_init_pos"):
            self._box_episode_init_pos[env_ids] = self.box_root_states[env_ids, :3]
        if mean_base_move_dist is not None:
            self.extras["episode"]["metric_base_move_dist"] = mean_base_move_dist
            self._base_move_dist_max[env_ids] = 0.0
        if hasattr(self, "_base_episode_init_pos"):
            self._base_episode_init_pos[env_ids] = self.root_states[env_ids, :2]
        if mean_force_obj is not None:
            self.extras["episode"]["metric_force_obj_xy"] = mean_force_obj
            self.extras["episode"]["metric_force_diff_xy"] = mean_force_diff
            self._force_obj_sum[env_ids] = 0.0
            self._force_diff_sum[env_ids] = 0.0
        if hasattr(self, "_max_box_x"):
            self._max_box_x[env_ids] = self.box_root_states[env_ids, 0]

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        if hasattr(self, "_box_episode_init_pos"):
            move_dist = torch.norm(self.box_root_states[:, :3] - self._box_episode_init_pos, dim=-1)
            self._box_move_dist_max = torch.maximum(self._box_move_dist_max, move_dist)
        if hasattr(self, "_base_episode_init_pos"):
            base_move_dist = torch.norm(self.root_states[:, :2] - self._base_episode_init_pos, dim=-1)
            self._base_move_dist_max = torch.maximum(self._base_move_dist_max, base_move_dist)

    ### REWARD SECTION ###

    def _reward_approach(self):
        # encourages contact with target point(s) on target objects
        # Assume end-effector indices are in self.hand_indices (left, right hand)

        # use the last two hand links (e.g., tips)
        hand_pos = self.rigid_body_states[:, self.hand_indices[-2:], :3] # (N, 2, 3), self.hand_indices is 4 dim
        box_pos = self.box_root_states[:, :3]  # (N, 3)
        dists = torch.norm(hand_pos - box_pos.unsqueeze(1), dim=-1)  # (N, 2)
        # Treat box as having size; reward uses distance to surface (center dist - 0.5m).
        dists = torch.clamp(dists - 0.5, min=0.0)

        # Debug: Print positions and distances

        # print("Hand Positions:", hand_pos[0])
        # print("Box Positions:", box_pos[0])
        # print("Hand-Box Distances:", dists[0])
        
        if dists.shape[1] == 2:
            if hasattr(self, "_approach_dist_sum"):
                self._approach_dist_sum += 0.5 * (dists[:, 0] + dists[:, 1])
                self._approach_dist_l_sum += dists[:, 0]
                self._approach_dist_r_sum += dists[:, 1]
            exp1 = torch.exp((-1) * dists[:, 0])
            exp2 = torch.exp((-1) * dists[:, 1])
            reward = 2 * exp1 * exp2 / (exp1 + exp2 + 1e-8)
        else:
            if hasattr(self, "_approach_dist_sum"):
                self._approach_dist_sum += dists[:, 0]
            reward = torch.exp((-1) * dists[:, 0])
        # print("Approach Reward:", reward[0])
        return reward

    def _reward_base_move(self):
        # rewards movement TOWARDS the object (not just any movement)
        # Calculate direction from robot to object
        robot_pos = self.root_states[:, :2]  # (N, 2)
        box_pos = self.box_root_states[:, :2]  # (N, 2)
        direction_to_box = box_pos - robot_pos  # (N, 2)
        distance = torch.norm(direction_to_box, dim=-1, keepdim=True)  # (N, 1)
        
        # Avoid division by zero
        direction_to_box = direction_to_box / (distance + 1e-8)
        
        # Robot velocity in horizontal plane
        base_vel = self.base_lin_vel[:, :2]  # (N, 2)

        mode = getattr(self.cfg.rewards, "base_move_mode", "towards")
        if mode == "any":
            speed = torch.norm(base_vel, dim=-1)
            reward = torch.clamp(speed, min=0.0, max=1.0)
            return reward
        
        # Dot product: positive when moving towards object, negative when away
        dot_product = (base_vel * direction_to_box).sum(dim=-1)  # (N,)
        
        # Reward positive velocity towards object, penalize moving away
        reward = torch.clamp(dot_product, min=-1.0, max=1.0)
        
        return reward

    def _reward_forward_progress(self):
        # rewards new forward motion of the object

        x = self.box_root_states[:, 0]
        if not hasattr(self, '_max_box_x'):
            self._max_box_x = x.clone()
        delta = x - self._max_box_x
        delta_clipped = torch.clamp(delta, min=0.0)
        reward = torch.tanh(10 * delta_clipped)
        self._max_box_x = torch.max(self._max_box_x, x)
        return reward


    def _reward_force(self):
        # rewarding sufficient force exerted on the object

        # F_obj(t): force exerted on the object (sum of contact forces on box)
        # F_des: desired force threshold (set in config or as a constant)

        F_des = self.cfg.rewards.force_des
        box_body_start = self.num_bodies
        box_body_end = self.contact_forces_all.shape[1]
        box_forces = self.contact_forces_all[:, box_body_start:box_body_end, :]
        # Use horizontal components to avoid counting ground normal force.
        box_forces_xy = box_forces[..., :2]
        F_obj = torch.norm(box_forces_xy, dim=-1).sum(dim=-1)
        diff = torch.clamp(F_des - F_obj, min=0.0)
        reward = torch.exp(-0.01 * diff)
        if hasattr(self, "_force_obj_sum"):
            self._force_obj_sum += F_obj
            self._force_diff_sum += diff
            self._force_obj_last = F_obj
            self._force_diff_last = diff
        # print("Desired force:", F_des)
        # print("Force on object (XY):", F_obj[0])
        # print("Force reward diff:", diff[0])
        # print("Force reward:", reward[0])
        return reward


    def _reward_look_at_object(self):
        # encourages the robot to face the object
        # f_body: unit vector of humanoid facing direction (e.g., root +x in world)
        # d_obj: unit vector from humanoid to object
        root_pos = self.root_states[:, :3]
        box_pos = self.box_root_states[:, :3]
        root_rot = self.root_states[:, 3:7]
        # 1. Get the direction vector and flatten it to the floor (ignore Z)
        d_obj = box_pos - root_pos
        d_obj[:, 2] = 0.0  
        d_obj = d_obj / (torch.norm(d_obj, dim=-1, keepdim=True) + 1e-8)

        # 2. Get the body forward vector and flatten it to the floor
        f_body_local = torch.zeros_like(d_obj)
        f_body_local[:, 0] = 1.0
        f_body = quat_rotate(root_rot, f_body_local)
        f_body[:, 2] = 0.0  
        f_body = f_body / (torch.norm(f_body, dim=-1, keepdim=True) + 1e-8)

        # 3. Calculate reward using your original arccos logic
        dot = (f_body * d_obj).sum(dim=-1).clamp(-1.0, 1.0)
        angle = torch.arccos(dot)
        reward = -angle ** 2
        return reward


    def _reward_drift(self):
        # penalizes lateral deviation from the forward direction,
        # where y denotes the object’s position components along the lateral direction.
        
        y = self.box_root_states[:, 1].abs()
        if not hasattr(self, '_max_box_y_abs'):
            self._max_box_y_abs = y.clone()
        delta = y - self._max_box_y_abs
        delta_clipped = torch.clamp(delta, min=0.0)
        reward = -torch.tanh(10 * delta_clipped)
        self._max_box_y_abs = torch.max(self._max_box_y_abs, y)
        return reward
        
    def _reward_tracking_feet_height(self):
        # 1. Define target height
        target_height = self.cfg.rewards.target_feet_height
        
        # 2. Detect ground contact (Vertical force > 5N)
        contact = self.contact_forces[:, self.feet_indices, 2] > 5.
        
        # 3. Get current world-space Z position of feet
        feet_z = self.rigid_body_states[:, self.feet_indices, 2]
        
        # 4. Integrate height change since last step
        delta_z = feet_z - self.last_feet_z
        self.feet_height += delta_z
        self.last_feet_z = feet_z
        
        # 5. Reward if the accumulated height is within 5cm of our fixed target
        rew_pos = torch.abs(self.feet_height - target_height) < 0.05
        
        # 6. Check root velocity from the first two values (x, y) of high-level actions
        # If the commanded velocity is < 0.1 m/s, zero out the reward
        root_vel_xy = self.last_high_level_actions[:, :2]
        in_place_flag = torch.norm(root_vel_xy, dim=1) < self.cfg.rewards.minimal_root_displacement
        
        rew_pos &= ~in_place_flag.unsqueeze(1)
        
        # 7. Reset tracked height to zero when foot is in contact with ground
        self.feet_height *= ~contact
        
        # Return sum of rewards across all feet
        return torch.sum(rew_pos.float(), dim=1)

    def _reward_tilt_penalty(self):
        # Penalizes deviation from the vertical 'up' axis
        box_quat = self.box_root_states[:, 3:7]
        qx, qy, qz, qw = box_quat[:, 0], box_quat[:, 1], box_quat[:, 2], box_quat[:, 3]
        
        # The vertical component of the box's local Z-axis in world coordinates
        up_v_z = 1.0 - 2.0 * (qx**2 + qy**2)
        
        # Penalty is 0 when upright (up_v_z = 1), increases as it tilts
        # We use a squared error for a sharper penalty on large tilts
        tilt_error = torch.square(1.0 - up_v_z)
        
        return -tilt_error

    def _reward_gait_enforcement(self):
        """
        Combined reward to enforce proper walking gait and prevent bunny hopping.
        
        This reward combines:
        1. Penalizing flying phase (both feet off ground)
        2. Rewarding proper alternating foot contacts (single support)
        3. Penalizing steps that are too rapid (bunny hop pattern)
        
        """
        contact = self.contact_forces[:, self.feet_indices, 2] > 5.0  # (N, num_feet)
        num_contacts = contact.sum(dim=-1).float()  # (N,)
        
        # Initialize tracking buffers if not present
        if not hasattr(self, '_last_contact_state'):
            self._last_contact_state = contact.clone()
            self._steps_since_switch = torch.zeros(self.num_envs, device=self.device)
        
        # === Part 1: Phase reward (penalize flying, reward single support) ===
        phase_reward = torch.where(
            num_contacts == 0,
            torch.tensor(-1.0, device=self.device),  # Strong penalty for flying
            torch.where(
                num_contacts == 1,
                torch.tensor(0.3, device=self.device),  # Reward single support (walking)
                torch.tensor(0.1, device=self.device),  # Small reward for double support
            )
        )
        
        # === Part 2: Step timing reward (penalize rapid stepping) ===
        contact_changed = contact != self._last_contact_state
        any_change = contact_changed.any(dim=-1)
        self._steps_since_switch += 1
        
        # Minimum steps between foot switches (~0.3s at 50Hz)
        # Steps faster than this indicate bunny hopping
        min_steps = 15
        
        timing_penalty = torch.zeros(self.num_envs, device=self.device)
        if any_change.any():
            steps = self._steps_since_switch[any_change]
            # Penalize rapid stepping (bunny hop signature)
            too_fast = (steps < min_steps).float() * (min_steps - steps) / min_steps
            timing_penalty[any_change] = -too_fast
            self._steps_since_switch[any_change] = 0
        
        self._last_contact_state = contact.clone()
        
        # Combine: phase structure + timing
        return phase_reward + timing_penalty

    def _reward_upright_pitch(self):
        # Penalize forward/backward torso pitch (keep body upright).
        return torch.square(self.pitch)

    def _reward_velocity_penalty(self):
        # Penalize high base linear velocity to prevent the robot from walking too fast.
        max_vel = getattr(self.cfg.rewards, "max_base_vel", 1.0)
        speed = torch.norm(self.base_lin_vel[:, :2], dim=-1)
        excess = torch.clamp(speed - max_vel, min=0.0)
        return -torch.square(excess)

    # No override needed: base class _prepare_reward_function handles reward registration by config and naming convention.
