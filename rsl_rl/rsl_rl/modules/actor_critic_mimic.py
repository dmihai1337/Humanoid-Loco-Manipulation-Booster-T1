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
from .base_config import BaseSchematicConfig,Field
from termcolor import cprint

class MotionEncoder(nn.Module):
    def __init__(self, activation_fn, input_size, tsteps, output_size, tanh_encoder_output=False,name=None):
        super().__init__()
        self.first_forward = True
        self.name = name
        
        # --- Debug Printout ---
        cprint("="*50, "magenta")
        if name is not None:
            cprint(f" INITIALIZING MOTION ENCODER FOR: {name}", "magenta", attrs=["bold"])
        else:
            cprint(f" INITIALIZING MOTION ENCODER", "magenta", attrs=["bold"])
        cprint(f" * Input Size:  {input_size}", "magenta")
        cprint(f" * Time Steps:  {tsteps}", "magenta")
        cprint(f" * Output Size: {output_size}", "magenta")
        cprint("="*50, "magenta")
        
        self.activation_fn = activation_fn
        self.tsteps = tsteps
        channel_size = 20

        self.encoder = nn.Sequential(
                nn.Linear(input_size, 3 * channel_size), self.activation_fn,
                )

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
            cprint(f"CRITICAL ERROR: Invalid tsteps ({tsteps})", "red", attrs=["bold"])
            raise(ValueError("tsteps must be 1, 10, 20 or 50"))

        # channel_size * 3 is 60. 
        # Note: If your Flatten() doesn't result in 60, this line will cause a 
        # size mismatch error during the first forward pass.
        self.linear_output = nn.Linear(channel_size * 3, output_size)
        
        cprint(" Motion Encoder successfully built.", "magenta")
        cprint("="*50, "magenta")

    def forward(self, obs):
        nd = obs.shape[0]
        T = self.tsteps
        
        if self.first_forward:
            cprint("-" * 50, "magenta")
            cprint(f" MOTION ENCODER: FIRST FORWARD PASS SHAPES FOR NAME: {self.name}", "magenta", attrs=["bold"])
            cprint(f" * Input (obs) shape:          {list(obs.shape)}", "magenta")
            cprint(f" * Reshaping for Encoder:      [{nd * T}, -1]", "magenta")

        # 1. Project through the initial MLP layer
        # [nd * T, input_features] -> [nd * T, channel_size * 3]
        projection = self.encoder(obs.reshape([nd * T, -1]))
        
        if self.first_forward:
            cprint(f" * Post-Projection shape:      {list(projection.shape)}", "magenta")
            cprint(f" * Permuting for Conv1d:       [{nd}, {projection.shape[-1]}, {T}]", "magenta")

        # 2. Reshape and Permute for Conv1d: (Batch, Channels, Time)
        # Permute (0, 2, 1) turns [nd, T, Channels] -> [nd, Channels, T]
        conv_input = projection.reshape([nd, T, -1]).permute((0, 2, 1))
        
        # 3. Pass through Conv layers and Flatten
        output = self.conv_layers(conv_input)
        
        if self.first_forward:
            cprint(f" * Post-Conv/Flatten shape:    {list(output.shape)}", "magenta")
        
        # 4. Final Linear Output
        output = self.linear_output(output)
        
        if self.first_forward:
            cprint(f" * Final Output shape:         {list(output.shape)}", "magenta")
            cprint("-" * 50, "magenta")
            self.first_forward = False # Disable printing for future passes

        return output

class Actor(nn.Module):
    def __init__(self, num_observations,
                 num_motion_observations,
                 num_motion_steps,
                 motion_latent_dim,
                 num_actions,
                 actor_hidden_dims, 
                 activation, 
                 layer_norm=False,
                 tanh_encoder_output=False,
                 name=None,
                **kwargs) -> None:
        super().__init__()
        
        # --- Debug Printout ---
        cprint("="*50, "magenta")
        if name is not None:
            cprint(f" INITIALIZING ACTOR WITH NAME: {name}", "magenta", attrs=["bold"])
        else:
            cprint(f" INITIALIZING ACTOR BACKBONE", "magenta", attrs=["bold"])
        cprint(f" * Total Observations:      {num_observations}", "magenta")
        cprint(f" * Motion History Total:    {num_motion_observations} (Steps: {num_motion_steps})", "magenta")
        cprint(f" * Motion Latent Dimension: {motion_latent_dim}", "magenta")
        cprint(f" * Actions:                 {num_actions}", "magenta")
        
        self.num_observations = num_observations
        self.num_actions = num_actions
        self.num_motion_observations = num_motion_observations
        self.num_motion_steps = num_motion_steps
        
        # Calculate size of a single frame in the history
        self.num_single_motion_observations = int(num_motion_observations / num_motion_steps)
        
        cprint(f" * Single Frame Dimension:  {self.num_single_motion_observations}", "magenta")
        if self.num_motion_observations != 0:
            # Initialize the Motion Encoder (which has its own magenta prints)
            self.motion_encoder = MotionEncoder(
                activation, 
                self.num_single_motion_observations, 
                self.num_motion_steps, 
                motion_latent_dim,
                name=name
            )
            # Logic: (Total Obs - History) + Encoded Latent + Current Frame
            input_dim = (self.num_observations - self.num_motion_observations + 
                        motion_latent_dim + self.num_single_motion_observations)
        else:
            cprint(f"NO MOTION ENCODER CONFIGURED (num_motion_observation == 0). SKIPPING CREATION","red")
            input_dim = (self.num_observations)

        
        cprint(f" * Calculated Input Layer:  {input_dim}", "magenta", attrs=["bold"])

        actor_layers = []
        # First Layer
        actor_layers.append(nn.Linear(input_dim, actor_hidden_dims[0]))
        actor_layers.append(activation)
        
        # Hidden Layers
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                if layer_norm and l == len(actor_hidden_dims) - 2:
                    actor_layers.append(nn.LayerNorm(actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
                
        if tanh_encoder_output:
            cprint(f"Actor initialized with TANH encoder output!", "magenta")
            
            actor_layers.append(nn.Tanh())
            
        cprint(f"Actor successfully built.", "magenta", attrs=["bold"])
        cprint("="*50, "magenta")
        self.actor_backbone = nn.Sequential(*actor_layers)
        

    def forward(self, obs, hist_encoding: bool = False):
        if self.num_motion_observations != 0:
            motion_obs = obs[:, :self.num_motion_observations]
            motion_latent = self.motion_encoder(motion_obs)
            backbone_input = torch.cat([obs[:, self.num_motion_observations:], obs[:, :self.num_single_motion_observations], motion_latent], dim=1)
        else:
            backbone_input = obs
            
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

        print(f"Initialized HierarchicalActor with a keypoint dimension of {self.keypoint_dim}")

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


class ActorCriticMimic(nn.Module,BaseSchematicConfig):
    is_recurrent = False

    SCHEMA = {
        # Required Parameters (No defaults provided in your list)
        "num_observations":        Field(int, required=True),
        "num_critic_observations": Field(int, required=True),
        "num_motion_observations": Field(int, required=True),
        "num_motion_steps":        Field(int, required=True),
        "num_actions":             Field(int, required=True),

        # --- Missing Parameters Identified from Code ---
        "low_level_checkpoint":    Field((str, type(None)), default=None), # Path to pretrained model
        "obs_slices":              Field((list, tuple, type(None)), default=None), # Used in Hierarchical mode
        "tanh_encoder_output":     Field(bool, default=False),             # Used in Actor instantiation
        "high_level_dims":         Field((list, tuple), default=[256, 256, 256]), # Used in HierarchicalActor

        # Parameters with Defaults
        "actor_hidden_dims":       Field((list, tuple), default=[256, 256, 256]),
        "critic_hidden_dims":      Field((list, tuple), default=[256, 256, 256]),
        "motion_latent_dim":       Field(int, default=64),
        "activation":              Field(str, default='elu'),
        "init_noise_std":          Field((float, int), default=1.0),
        "fix_action_std":          Field(bool, default=False),
        "action_std":              Field((float, int, type(None),list), default=None),
        "layer_norm":              Field(bool, default=False),

        # New parameters
        "obs_context_len":         Field(int, default=0),
        "priv_encoder_dims":       Field(list, default=[0,0]),

        # Name
        "name":                    Field((str, type(None)), default=None)
    }

    def __init__(self,**kwargs):
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super().__init__()

        BaseSchematicConfig.__init__(self, **kwargs)
       
        activation_fn = get_activation(self.activation) 
        # --- SWITCH START ---
        # Check if we provided a path to a pre-trained low-level controller
        
        # 2. Check for hierarchical mode using the new attribute access
        # Ensure 'low_level_checkpoint' is in your SCHEMA as a Field
        low_level_path = getattr(self, 'low_level_checkpoint', None)

        if low_level_path is not None:
            # === HIERARCHICAL MODE ===
            self.is_hierarchical = True

            print(f"Configuring ActorCriticMimic Actor!")
            print(f"Loading Low-Level Policy from: {low_level_path}")
            print(f"Low-Level Actor - Observations: {self.num_observations}")
            print(f"Low-Level Actor - Motion Observations: {self.num_motion_observations}")
            print(f"High-Level Actor - Observation Slices: {self.obs_slices}")
            print(f"Critic - Observation size: {self.num_critic_observations}")
            
            # A. Instantiate Actor (Use self. for every argument)
            low_level_actor = Actor(
                num_observations=self.num_observations,
                num_actions=self.num_actions, 
                num_motion_observations=self.num_motion_observations,
                num_motion_steps=self.num_motion_steps,
                motion_latent_dim=self.motion_latent_dim,
                actor_hidden_dims=self.actor_hidden_dims, 
                activation=activation_fn, 
                layer_norm=self.layer_norm, 
                tanh_encoder_output=self.tanh_encoder_output # Now accessed via self
            )

            # B. Load Weights (Standard Torch Logic)
            loaded_dict = torch.load(low_level_path)
            state_dict = {k.replace('actor.', ''): v for k, v in loaded_dict['model_state_dict'].items() if 'actor' in k}
            low_level_actor.load_state_dict(state_dict)
            
            self.actor = HierarchicalActor(
                low_level_actor=low_level_actor,
                obs_slices=self.obs_slices,
                num_hl_obs=self.num_observations,
                hl_hidden_dims=self.high_level_dims,
                activation_fn=activation_fn
            )

            # High Level Critic
            self.critic = nn.Sequential(
                nn.Linear(self.num_critic_observations, self.critic_hidden_dims[0]),
                activation_fn,
                nn.Linear(self.critic_hidden_dims[0], self.critic_hidden_dims[1]),
                activation_fn,
                nn.Linear(self.critic_hidden_dims[1], 1)
            )
            
        else:
            # --- STANDARD MODE ---
            actor_name = self.name+"_actor" if self.name is not None else "actor"
            self.actor = Actor(
                num_observations=self.num_observations,
                num_actions=self.num_actions, 
                num_motion_observations=self.num_motion_observations,
                num_motion_steps=self.num_motion_steps,
                motion_latent_dim=self.motion_latent_dim,
                actor_hidden_dims=self.actor_hidden_dims, 
                activation=activation_fn, 
                layer_norm=self.layer_norm, 
                tanh_encoder_output=self.tanh_encoder_output,
                name=actor_name
            )
            
            self.num_single_motion_obs = int(self.num_motion_observations / self.num_motion_steps)
            if self.num_single_motion_obs != 0:
                # Initialize Critic with MotionEncoder
                critic_name = self.name+"_critic" if self.name is not None else "critic"
                self.critic_motion_encoder = MotionEncoder(
                    activation_fn, self.num_single_motion_obs, self.num_motion_steps, self.motion_latent_dim,name=critic_name
                )
                input_dim = (self.num_critic_observations - self.num_motion_observations + 
                            self.motion_latent_dim + self.num_single_motion_obs)
            else:
                cprint("CRITIC WILL NOT USE MOTION ENCODER (num_motion_observations == 0).","red")
                input_dim = (self.num_critic_observations)
            critic_layers = []
            # Calculate input dim using self attributes
            
            critic_layers.append(nn.Linear(input_dim, self.critic_hidden_dims[0]))
            critic_layers.append(activation_fn)
            
            # Build MLP layers
            for l in range(len(self.critic_hidden_dims)):
                if l == len(self.critic_hidden_dims) - 1:
                    critic_layers.append(nn.Linear(self.critic_hidden_dims[l], 1))
                else:
                    critic_layers.append(nn.Linear(self.critic_hidden_dims[l], self.critic_hidden_dims[l + 1]))
                    if self.layer_norm and l == len(self.critic_hidden_dims) - 2:
                        critic_layers.append(nn.LayerNorm(self.critic_hidden_dims[l + 1]))
                    critic_layers.append(activation_fn)
            
            self.critic = nn.Sequential(*critic_layers)

        # --- 3. Initialize Exploration Noise ---
        # This parameter controls how random the robot's actions are.
        # It usually decreases over time or is learned.
        if self.fix_action_std:
            self.init_action_std_tensor = torch.tensor(self.action_std)
            self.std = nn.Parameter(self.init_action_std_tensor, requires_grad=False)
        else:
            # self.init_noise_std and self.num_actions from SCHEMA
            self.std = nn.Parameter(self.init_noise_std * torch.ones(self.num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False
        
    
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
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, eval=False, **kwargs):
        # Note: Actor.forward() doesn't use the eval parameter, it only has hist_encoding
        # So we just call the actor without passing eval
        actions_mean = self.actor(observations)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        if self.num_single_motion_obs != 0:
            motion_obs = critic_observations[:, :self.num_motion_observations]
            motion_single_obs = critic_observations[:, :self.num_single_motion_obs]
            motion_latent = self.critic_motion_encoder(motion_obs)
            backbone_input = torch.cat([critic_observations[:, self.num_motion_observations:], motion_single_obs, motion_latent], dim=1)
        else:
            backbone_input = critic_observations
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
