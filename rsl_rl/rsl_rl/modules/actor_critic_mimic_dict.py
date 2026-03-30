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

import numpy as np

import code
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.nn.modules import rnn
from torch.nn.modules.activation import ReLU


class MotionEncoder(nn.Module):
    """
    Encodes a sequence of motion observations (e.g., a trajectory of future reference poses)
    into a compact latent representation.
    
    This is critical for 'Mimic' tasks where the robot needs to know the 
    future desired path to plan its movements.
    """
    def __init__(self, activation_fn, input_size, tsteps, output_size, tanh_encoder_output=False):
        super().__init__()
        self.activation_fn = activation_fn
        self.tsteps = tsteps

        channel_size = 20

        self.encoder = nn.Sequential(
                nn.Linear(input_size, 3 * channel_size), self.activation_fn,
                )

        # Temporal convolution layers to process the sequence of motions.
        # Different architectures are defined based on the length of the window (tsteps).
        if tsteps == 50:
            self.conv_layers = nn.Sequential(
                    nn.Conv1d(in_channels = 3 * channel_size, out_channels = 2 * channel_size, kernel_size = 8, stride = 4), self.activation_fn,
                    nn.Conv1d(in_channels = 2 * channel_size, out_channels = channel_size, kernel_size = 5, stride = 1), self.activation_fn,
                    nn.Conv1d(in_channels = channel_size, out_channels = channel_size, kernel_size = 5, stride = 1), self.activation_fn, nn.Flatten())
        elif tsteps == 10:
            self.conv_layers = nn.Sequential(
                nn.Conv1d(in_channels = 3 * channel_size, out_channels = 2 * channel_size, kernel_size = 4, stride = 2), self.activation_fn,
                nn.Conv1d(in_channels = 2 * channel_size, out_channels = channel_size, kernel_size = 2, stride = 1), self.activation_fn,
                nn.Flatten())
        elif tsteps == 20:
            self.conv_layers = nn.Sequential(
                nn.Conv1d(in_channels = 3 * channel_size, out_channels = 2 * channel_size, kernel_size = 6, stride = 2), self.activation_fn,
                nn.Conv1d(in_channels = 2 * channel_size, out_channels = channel_size, kernel_size = 4, stride = 2), self.activation_fn,
                nn.Flatten())
        elif tsteps == 1:
            self.conv_layers = nn.Flatten()
        else:
            raise(ValueError("tsteps must be 1, 10, 20 or 50"))
        self.linear_output = nn.Linear(channel_size * 3, output_size)

    def forward(self, obs):
        """
        Input: Flat observation tensor containing concatenated motion steps.
        Shape: (Batch_Size, input_size * tsteps)
        Output: Latent vector (Batch_Size, output_size)
        """
        nd = obs.shape[0]
        T = self.tsteps
        projection = self.encoder(obs.reshape([nd * T, -1])) # do projection for n_proprio -> 32
        output = self.conv_layers(projection.reshape([nd, T, -1]).permute((0, 2, 1)))
        output = self.linear_output(output)
        return output

class Actor(nn.Module):
    """
    The Policy Network. 
    It takes the raw observations, splits them into 'motion info' and 'proprioception info',
    encodes the motion info, and then predicts the best action.
    """
    def __init__(self, num_observations,
                 num_motion_observations,
                 num_motion_steps,
                 motion_latent_dim,
                 num_actions,
                 actor_hidden_dims, 
                 activation, 
                 layer_norm=False,
                 tanh_encoder_output=False, **kwargs) -> None:
        super().__init__()
        self.num_observations = num_observations
        self.num_actions = num_actions
        self.num_motion_observations = num_motion_observations
        self.num_motion_steps = num_motion_steps
        self.num_single_motion_observations = int(num_motion_observations / num_motion_steps)
        
        self.motion_encoder = MotionEncoder(activation, self.num_single_motion_observations, self.num_motion_steps, motion_latent_dim)

        actor_layers = []
        actor_layers.append(nn.Linear(self.num_observations - self.num_motion_observations + motion_latent_dim + self.num_single_motion_observations, 
                                      actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                if layer_norm and l == len(actor_hidden_dims) - 2:
                    actor_layers.append(nn.LayerNorm(actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        if tanh_encoder_output:
            actor_layers.append(nn.Tanh())
        self.actor_backbone = nn.Sequential(*actor_layers)

    def forward(self, obs, hist_encoding: bool = False):
        """
        The main forward pass.
        1. Slices the observation into 'Motion History/Future' and 'Current State'.
        2. Encodes the Motion part.
        3. Concatenates everything and feeds it to the MLP.
        """
        motion_obs = obs[:, :self.num_motion_observations]
        motion_latent = self.motion_encoder(motion_obs)
        backbone_input = torch.cat([obs[:, self.num_motion_observations:], obs[:, :self.num_single_motion_observations], motion_latent], dim=1)
        backbone_output = self.actor_backbone(backbone_input)
        return backbone_output

class HierarchicalActor(nn.Module):

    def __init__(self, 
                 low_level_actor: nn.Module,
                 num_high_level_obs,
                 obs_slices,
                 high_level_hidden_dims=[256, 256, 256],
                 activation="elu",
                 **kwargs):
        super().__init__()

        # --- 1. Setup the Frozen Low-Level Worker ---
        self.low_level = low_level_actor
        self.obs_slices = obs_slices
        
        # FREEZE WEIGHTS: We do not want PPO to change the low-level skills
        for param in self.low_level.parameters():
            param.requires_grad = False
        self.low_level.eval() # Important for BatchNorm/Dropout consistency

        # Inspect Low-Level to know what it expects
        # Recall: LLC expects input [Motion_Obs (N dims) | Proprioception (M dims)]
        self.keypoint_dim = self.low_level.num_motion_observations

        # --- 2. Setup the Trainable High-Level Manager ---
        # Input: High-Level Observation (e.g., Goal location, Obstacle map)
        # Output: Keypoints (which become the 'Motion Obs' for the LLC)
        self.activation = get_activation(activation)
        hl_layers = []
        in_dim = num_high_level_obs
        
        for h_dim in high_level_hidden_dims:
            hl_layers.append(nn.Linear(in_dim, h_dim))
            hl_layers.append(self.activation)
            in_dim = h_dim
            
        # Output layer generates the 'Motion Observations' for the LLC
        hl_layers.append(nn.Linear(in_dim, self.keypoint_dim))
        
        # Optional: Tanh if your LLC expects normalized motion data in [-1, 1]
        hl_layers.append(nn.Tanh()) 
        
        self.high_level_net = nn.Sequential(*hl_layers)

    def forward(self, flat_obs, hist_encoding=False):
        """
        obs_dict: A dictionary containing at least:
                  - "high_level_obs": For the Manager
                  - "proprioception": For the Worker (Low-Level)
        """
        # Instantly convert flat tensor to dict using trusted indices
        obs_dict = {
            name: flat_obs[:, sl] 
            for name, sl in self.obs_slices.items()
        }
        # 1. Access by Name (Safe & Clear)
        hl_input = obs_dict["high_level_obs"] 
        proprio = obs_dict["proprioception"] 

        # 2. Manager Generates Keypoints
        keypoints = self.hl_net(hl_input)

        # 3. Stitch Input for Low-Level
        # The LLC still expects a concatenated tensor: [Keypoints, Proprio]
        ll_input = torch.cat([keypoints, proprio], dim=-1)

        # 4. Worker Executes
        return self.low_level(ll_input, hist_encoding=hist_encoding)


class ActorCriticMimic(nn.Module):
    """
    The main PPO container.
    Holds two distinct networks:
    1. Actor: Decides which action to take (the Policy).
    2. Critic: Estimates how good the current state is (Value Function).
    
    It also manages the 'Action Distribution' (Gaussian noise) used for exploration.
    """
    is_recurrent = False
    def __init__(self,  
                num_observations,
                num_critic_observations,
                num_motion_observations,
                num_motion_steps,
                num_actions,
                actor_hidden_dims=[256, 256, 256],
                critic_hidden_dims=[256, 256, 256],
                motion_latent_dim=64,
                activation='elu',
                init_noise_std=1.0,
                fix_action_std=False,
                action_std=None,
                layer_norm=False,
                **kwargs):
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super().__init__()

        self.fix_action_std = fix_action_std
        
        self.kwargs = kwargs
        activation = get_activation(activation)
        
        # --- SWITCH START ---
        # Check if we provided a path to a pre-trained low-level controller
        low_level_path = kwargs.get('low_level_checkpoint', None)

        if low_level_path is not None:
            # === HIERARCHICAL MODE ===
            # Capture the slices passed from the Environment
            self.obs_slices = kwargs.get('obs_slices', None)

            print(f"Loading Low-Level Policy from: {low_level_path}")
            
            # A. Instantiate the Low-Level Structure (Standard Actor)
            # Note: We use kwargs to pass original low-level dims if they differ from current config
            low_level_actor = Actor(num_observations=num_observations, # all priv info
                            num_actions=num_actions, 
                            num_motion_observations=num_motion_observations,
                            num_motion_steps=num_motion_steps,
                            motion_latent_dim=motion_latent_dim,
                            actor_hidden_dims=actor_hidden_dims, 
                            activation=activation, layer_norm=layer_norm, tanh_encoder_output=kwargs['tanh_encoder_output'])

            # B. Load Weights
            loaded_dict = torch.load(low_level_path)
            # Handle potential prefix mismatches ('actor.' vs '')
            state_dict = {k.replace('actor.', ''): v for k, v in loaded_dict['model_state_dict'].items() if 'actor' in k}
            low_level_actor.load_state_dict(state_dict)
            
            # C. Wrap it
            self.actor = HierarchicalActor(
                low_level_actor=low_level_actor,
                obs_slices=self.obs_slices,
                num_hl_obs=num_observations, # Current env observations
                hl_hidden_dims=kwargs.get('high_level_dims', [256, 256, 256]),
                activation_fn=activation
            )
            
        else:

            # --- 1. Initialize Actor ---
            self.actor = Actor(num_observations=num_observations, # all priv info
                            num_actions=num_actions, 
                            num_motion_observations=num_motion_observations,
                            num_motion_steps=num_motion_steps,
                            motion_latent_dim=motion_latent_dim,
                            actor_hidden_dims=actor_hidden_dims, 
                            activation=activation, layer_norm=layer_norm, tanh_encoder_output=kwargs['tanh_encoder_output'])
            
        self.num_motion_observations = num_motion_observations
        self.num_single_motion_obs = int(num_motion_observations / num_motion_steps)
        # --- 2. Initialize Critic ---
        # The critic learns V(s). It often receives 'privileged' observations 
        # (info the robot doesn't know in reality, but the simulator knows).
        # Critic also gets its own MotionEncoder to understand the task difficulty
        # Value function
        self.critic_motion_encoder = MotionEncoder(activation, self.num_single_motion_obs, num_motion_steps, motion_latent_dim)
        critic_layers = []
        critic_layers.append(nn.Linear(num_critic_observations - num_motion_observations + motion_latent_dim + self.num_single_motion_obs, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                if layer_norm and l == len(critic_hidden_dims) - 2:
                    critic_layers.append(nn.LayerNorm(critic_hidden_dims[l + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        # Action noise
        # --- 3. Initialize Exploration Noise ---
        # This parameter controls how random the robot's actions are.
        # It usually decreases over time or is learned.
        if self.fix_action_std:
            self.init_action_std_tensor = torch.tensor(action_std)
            self.std = nn.Parameter(self.init_action_std_tensor, requires_grad=False)
        else:
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    def _get_depth_image(self):
        """
        Simulates or retrieves the depth image from the camera sensor.
        Returns a flattened tensor.
        """
        # Placeholder: Retrieve depth from Isaac Gym camera handles
        # shape: (num_envs, height, width) -> flattened
        # In a real scenario, you usually encode this via a CNN *before* PPO, 
        # or flattened if the resolution is very low (e.g. 32x32).
        depth_image = self.depth_buffer.clone() 
        return depth_image.reshape(self.num_envs, -1)

    def _compute_hlc_privileged_info(self):
        """
        Gathers 'Cheat' data for the High-Level Critic.
        Since the HLC is likely doing navigation/path planning:
        1. Exact Goal Position relative to robot.
        2. Terrain Heightmap around robot (scan).
        3. Dynamics randomization info (mass, friction).
        """
        # Example: Goal Vector (Target - Current)
        target_vec = self.target_pos - self.root_states[:, :3]
        
        # Example: Terrain Height Scan (if available)
        # scan = self.height_points - self.base_height
        
        priv_info = torch.cat((
            target_vec,               # 3 dims
            self.base_lin_vel,        # 3 dims
            self.mass_params_tensor,  # Dynamics info
            self.friction_coeffs_tensor
        ), dim=-1)
        return priv_info

    def compute_observations_high_level(self):
        """
        New Observation Function for HLC Training.
        
        HLC Input: [Depth Image (Flattened), Proprioception]
        HLC Critic Input: [Privileged Info, Depth, Proprioception]
        """
        # 1. Get Core Data
        proprio_obs = self._compute_proprioception() # Reuse your modular helper
        depth_obs = self._get_depth_image()
        priv_info = self._compute_hlc_privileged_info()

        # 2. Construct HLC Observation (The 'State')
        # This is what the HLC Policy Network sees.
        # Order matters! Let's put Depth first, Proprio second.
        hlc_obs = torch.cat((
            depth_obs,
            proprio_obs
        ), dim=-1)

        # 3. Construct HLC Critic Observation (Privileged)
        # The Critic sees everything the Actor sees + 'Cheat' info.
        hlc_critic_obs = torch.cat((
            priv_info,
            depth_obs,
            proprio_obs
        ), dim=-1)

        # 4. Assign to Buffers
        self.obs_buf = hlc_obs
        self.privileged_obs_buf = hlc_critic_obs

        # 5. [CRITICAL] Define Slices for the Actor Wrapper
        # We must tell the HierarchicalActor where to find 'proprioception' 
        # so it can stitch it with the generated keypoints for the LLC.
        
        depth_dim = depth_obs.shape[1]
        proprio_dim = proprio_obs.shape[1]
        
        self.obs_slices = {
            "high_level_input": slice(0, depth_dim + proprio_dim), # HLC sees everything
            "proprioception": slice(depth_dim, depth_dim + proprio_dim) # LLC needs this specific chunk
        }

        # 6. Update History (If HLC uses history, usually it does NOT use stacking for images due to memory)
        # If you need history for proprio only, you'd need custom logic here.
        # For now, we assume HLC is stateless or uses an RNN, not frame stacking.      
    
    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        """
        Runs the Actor network to get the mean action, then constructs 
        a Normal distribution around it using the current noise (std).
        """
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, **kwargs):
        """
        CALLED DURING ROLLOUT (Data Collection).
        1. Calculates distribution based on observations.
        2. Samples an action from that distribution (Mean + Noise).
        """
        self.update_distribution(observations)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        """
        CALLED DURING UPDATE (Training).
        Calculates how likely the taken 'actions' were under the current policy.
        Needed for the 'ratio' in PPO loss.
        """
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, eval=False, **kwargs):
        """
        CALLED DURING DEPLOYMENT/TESTING.
        Usually returns the deterministic mean (no noise) for best performance.
        """
        if not eval:
            actions_mean = self.actor(observations, eval)
            return actions_mean
        else:
            actions_mean = self.actor(observations, eval=True)
            return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        """
        CALLED DURING UPDATE (Training).
        Runs the Critic network to estimate the Value V(s) of the current state.
        Used to calculate 'Advantages' and 'Value Loss'.
        """
        motion_obs = critic_observations[:, :self.num_motion_observations]
        motion_single_obs = critic_observations[:, :self.num_single_motion_obs]
        motion_latent = self.critic_motion_encoder(motion_obs)
        backbone_input = torch.cat([critic_observations[:, self.num_motion_observations:], motion_single_obs, motion_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def reset_std(self, std, num_actions, device):
        new_std = std * torch.ones(num_actions, device=device)
        self.std.data = new_std.data
        
    def if_fix_std(self):
        return self.fix_action_std

def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    elif act_name == "silu":
        return nn.SiLU()
    else:
        print("invalid activation function!")
        return None
