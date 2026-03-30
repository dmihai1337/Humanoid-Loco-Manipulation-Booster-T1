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

from typing import List, Dict, Any, Union
from termcolor import cprint
from .legged_robot_config import LeggedRobotCfg

class HumanoidCharCfg(LeggedRobotCfg):
    
    class env(LeggedRobotCfg.env):
        # --- Dependent Variables (Calculated in post_init) ---
        n_mimic_obs: int = 0      # 8 + 23
        extra_critic_obs: int = 0
        
        record_video: bool = False
        teleop_mode: bool = False
        normalize_obs: bool = True

    class asset(LeggedRobotCfg.asset):
        n_lower_body_dofs: int = 12
        lower_body_dofs_at_end: bool = False

    class domain_rand(LeggedRobotCfg.domain_rand):
        domain_rand_general: bool = True
        
        # We set defaults here, but logic can be re-run in post_init if needed
        randomize_gravity: bool = True 
        gravity_rand_interval_s: float = 4
        gravity_range: tuple = (-0.1, 0.1)

    class rewards(LeggedRobotCfg.rewards):
        regularization_names: List[str] = []
        regularization_scale: float = 2.0
        regularization_scale_range: List[float] = [0.8, 2.0]
        regularization_scale_curriculum: bool = False
        regularization_scale_gamma: float = 0.0001
        
        alive = {"scale": 1.0}

        clip_rewards: bool = False
        tracking_sigma_ang: float = 0.125
        max_contact_force: float = 100.
        feet_height_target: float = 0.2
        feet_air_time_target: float = 0.5
        cycle_time: float = 0.64
        termination_height: float = 0.5
        termination_roll: float = 1.0
        termination_pitch: float = 1.0
        num_lower_body: int = 0
        target_feet_height: float = 0.1
        min_dist: float = 0.1
        max_dist: float = 0.4
        max_knee_dist: float = 0.4
        torque_safety_limit: float = 1.0
        root_height_diff_threshold: float = 0.2

    class noise(LeggedRobotCfg.noise):
        noise_increasing_steps: int = 3000
        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            imu: float = 0.1
            
    class motion: # Not existing in legged robot config
        motion_curriculum: bool = False
        motion_curriculum_gamma: float = 0.001
        key_bodies: List[str] = []
        upper_key_bodies: List[str] = []
        motion_file: str = ""
        height_offset: float = 0.0
        reset_consec_frames: int = 50

    def post_init(self):
        """
        Calculates dependent variables AFTER the dictionary update.
        This ensures that if 'num_actions' changes in the dict, 
        'num_observations' updates automatically.
        """
        # 1. Environment Dimensions
        self.env.n_proprio = 3 + 2 + 3 * self.env.num_actions
        self.env.n_priv_latent = 4 + 1 + 2 * self.env.num_actions
        
        # Calculate Total Observations
        self.env.num_observations = (
            self.env.n_proprio + 
            self.env.n_priv_latent + 
            (self.env.history_len * self.env.n_proprio) + 
            self.env.extra_critic_obs
        )

        # 2. Terrain Proportions
        self.terrain.terrain_proportions = list(self.terrain.terrain_dict.values())
        
        # 3. Domain Randomization Logic (AND-ing with domain_rand_general)
        gen = self.domain_rand.domain_rand_general
        self.domain_rand.randomize_gravity = (self.domain_rand.randomize_gravity and gen)
        self.domain_rand.randomize_friction = (self.domain_rand.randomize_friction and gen)
        self.domain_rand.randomize_base_mass = (self.domain_rand.randomize_base_mass and gen)
        self.domain_rand.randomize_base_com = (self.domain_rand.randomize_base_com and gen)
        self.domain_rand.push_robots = (self.domain_rand.push_robots and gen)
        self.domain_rand.push_end_effector = (self.domain_rand.push_end_effector and gen)
        self.domain_rand.randomize_motor = (self.domain_rand.randomize_motor and gen)
        self.domain_rand.action_delay = (self.domain_rand.action_delay and gen)