# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from posixpath import relpath
from legged_gym.envs.configs.base_config import BaseConfig
from typing import List, Dict, Any, Union
from legged_gym import LEGGED_GYM_ROOT_DIR

class LeggedRobotCfg(BaseConfig):
    
    class play:
        load_student_config = False
        mask_priv_obs = False

    class env:
        num_envs: int = 4096
        n_scan = 132
        num_actions: int = 23

        # --- Dependent Variables (Calculated in post_init) ---
        n_priv: int = 0
        n_priv_latent: int = 0      
        n_proprio: int = 0   
        history_len: int = 10
        num_observations: int = 0   # Calculated
        num_privileged_obs: int = 0

        env_spacing: float = 3.     # not used with heightfields/trimeshes 
        send_timeouts: bool = True  # send time out information to the algorithm
        episode_length_s: int = 10
        obs_type: str = "priv"

        randomize_start_pos: bool = True
        randomize_start_yaw: bool = False
        rand_yaw_range: float = 1.2

    class normalization:
        class obs_scales:
            ang_vel: float = 0.25
            dof_pos: float = 1.0
            dof_vel: float = 0.05
            imu: float = 0.5
        clip_observations: float = 100.
        clip_actions: float = 5.0

    class noise:
        add_noise: bool = True
        noise_level: float = 1.0
        class noise_scales:
            dof_pos: float = 0.01
            dof_vel: float = 0.1
            lin_vel: float = 0.1
            ang_vel: float = 0.1
            gravity: float = 0.05

    class terrain:
        mesh_type: str = 'trimesh' # none, plane, heightfield or trimesh
        hf2mesh_method: str = "grid"  # grid or fast
        max_error: float = 0.1 # for fast
        max_error_camera: float = 2

        y_range: List[float] = [-0.4, 0.4]
        
        edge_width_thresh: float = 0.05
        horizontal_scale: float = 0.1 # [m] influence computation time by a lot
        horizontal_scale_camera: float = 0.1
        vertical_scale: float = 0.005 # [m]
        border_size: float = 5 # [m]
        height: List[float] = [0, 0.0]
        simplify_grid: bool = False
        gap_size: List[float] = [0.02, 0.1]
        stepping_stone_distance: List[float] = [0.02, 0.08]
        downsampled_scale: float = 0.075
        curriculum: bool = False

        all_vertical: bool = False
        no_flat: bool = True
        
        static_friction: float = 1.0
        dynamic_friction: float = 1.0
        restitution: float = 0.
        measure_heights: bool = False
        measured_points_x: List[float] = [-0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2]
        measured_points_y: List[float] = [-0.75, -0.6, -0.45, -0.3, -0.15, 0., 0.15, 0.3, 0.45, 0.6, 0.75]
        measure_horizontal_noise: float = 0.0

        selected: bool = False # select a unique terrain type and pass all arguments
        terrain_kwargs: Union[Dict, None] = None # Dict of arguments for selected terrain
        max_init_terrain_level: int = 5 # starting curriculum state
        terrain_length: float = 18.
        terrain_width: float = 4
        num_rows: int = 10 
        num_cols: int = 40 
        
        terrain_dict: Dict[str, float] = {
            "smooth slope": 0., 
            "rough slope up": 0.0,
            "rough slope down": 0.0,
            "rough stairs up": 0., 
            "rough stairs down": 0., 
            "discrete": 0., 
            "stepping stones": 0.0,
            "gaps": 0., 
            "smooth flat": 0,
            "pit": 0.0,
            "wall": 0.0,
            "platform": 0.,
            "large stairs up": 0.,
            "large stairs down": 0.,
            "parkour": 0.,
            "parkour_hurdle": 0.,
            "parkour_flat": 0.05,
            "parkour_step": 0.0,
            "parkour_gap": 0.0,
            "demo": 0.0,
        }
        # Calculated in post_init
        # terrain_proportions: List[float] = []
        terrain_proportions = list(terrain_dict.values()) # not working in post_init
        
        # trimesh only:
        slope_treshold: float = 1.5
        origin_zero_z: bool = True
        num_goals: int = 8

    class commands:
        curriculum: bool = False
        num_commands: int = 3
        resampling_time: float = 3.
        max_curriculum = 1.
        heading_command = True # if true: compute ang vel command from heading error

        ang_vel_clip: float = 0.1
        lin_vel_clip: float = 0.1

        # Easy ranges
        class ranges:
            lin_vel_x: List[float] = [-0.3, 1.5]
            lin_vel_y: List[float] = [-0.3, 0.3]
            ang_vel_yaw: List[float] = [-0.6, 0.6]

        # Easy ranges
        class max_ranges:
            lin_vel_x = [0.3, 0.8] # min max [m/s]
            lin_vel_y = [-0.3, 0.3]#[0.15, 0.6]   # min max [m/s]
            ang_vel_yaw = [-0, 0]    # min max [rad/s]
            heading = [-1.6, 1.6]

        class crclm_incremnt:
            lin_vel_x = 0.1 # min max [m/s]
            lin_vel_y = 0.1  # min max [m/s]
            ang_vel_yaw = 0.1    # min max [rad/s]
            heading = 0.5

        waypoint_delta = 0.7

    class init_state:
        pos: List[float] = [0, 0, 1.0] # x,y,z [m]
        rot: List[float] = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat]
        lin_vel: List[float] = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel: List[float] = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles: Dict[str, float] = {}

    class control:
        control_type: str = 'P' # P: position, V: velocity, T: torques
        stiffness: Dict[str, float] = {}
        damping: Dict[str, float] = {}
        action_scale: float = 0.5
        decimation: int = 10

    class asset:
        file: str = f'{LEGGED_GYM_ROOT_DIR}/../assets/T1/T1_serial.urdf'
        xml_file: str = ""
        foot_name: str = "None"
        penalize_contacts_on: List[str] = []
        terminate_after_contacts_on: List[str] = []
        disable_gravity: bool = False
        collapse_fixed_joints: bool = True
        fix_base_link: bool = False
        default_dof_drive_mode: int = 3
        self_collisions: int = 0
        replace_cylinder_with_capsule: bool = True
        flip_visual_attachments: bool = False

        density: float = 0.001
        angular_damping: float = 0.
        linear_damping: float = 0.
        max_angular_velocity: float = 1000.
        max_linear_velocity: float = 1000.
        armature: float = 0.
        thickness: float = 0.01

    class domain_rand:
        randomize_friction: bool = True
        friction_range: List[float] = [0.1, 2.]

        randomize_base_mass: bool = True
        added_mass_range: List[float] = [-3., 3]
        
        randomize_base_com: bool = True
        added_com_range: List[float] = [-0.05, 0.05]
        
        push_robots: bool = True
        push_interval_s: float = 4
        max_push_vel_xy: float = 1.0

        push_end_effector: bool = True
        push_end_effector_interval_s: float = 2
        max_push_force_end_effector: float = 20.0

        randomize_motor: bool = True
        motor_strength_range: List[float] = [0.8, 1.2]

        action_delay: bool = True

        action_buf_len: int = 8
        
    class rewards:
        only_positive_rewards: bool = False
        tracking_sigma: float = 0.2
        soft_dof_pos_limit: float = 0.95
        soft_dof_vel_limit: float = 0.95
        soft_torque_limit: float = 0.95
        torque_safety_limit: float = 0.9

    # viewer camera:
    class viewer:
        ref_env: int = 0
        pos: List[float] = [10, 0, 6]
        lookat: List[float] = [11., 5, 3.]

    class sim:
        dt: float = 0.002
        substeps: int = 1
        gravity: List[float] = [0., 0. ,-9.81]
        up_axis: int = 1

        class physx:
            num_threads: int = 10
            solver_type: int = 1
            num_position_iterations: int = 4
            num_velocity_iterations: int = 0
            contact_offset: float = 0.01
            rest_offset: float = 0.0
            bounce_threshold_velocity: float = 0.5
            max_depenetration_velocity: float = 1.0
            max_gpu_contact_pairs: int = 2**24
            default_buffer_size_multiplier: int = 5
            contact_collection: int = 2