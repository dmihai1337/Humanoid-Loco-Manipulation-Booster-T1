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

from legged_gym.envs.configs.base_config import BaseConfig
from typing import List, Dict, Any, Union

class DefaultRobotCfgPPO(BaseConfig):
    seed: int = 1

    class policy:
        init_noise_std: float = 1.0
        actor_hidden_dims: List[int] = [512, 512, 256, 128]
        critic_hidden_dims: List[int] = [512, 512, 256, 128]
        priv_encoder_dims: List[int] = [64, 20]
        activation: str = 'silu'# can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        # only for 'ActorCriticRecurrent':
        tanh_encoder_output: bool = False
        fix_action_std: bool = False
        obs_context_len: int = 11
        layer_norm: bool = True
        motion_latent_dim: int = 128
        # Placeholder for list construction
        action_std: List[float] = []
    
    class algorithm:
        # training params
        value_loss_coef: float = 1.0
        use_clipped_value_loss: bool = True
        clip_param: float = 0.2
        entropy_coef: float = 0.005

        num_learning_epochs: int = 5
        num_mini_batches: int = 4
        learning_rate: float = 2e-4
        schedule: str = 'adaptive'
        gamma: float = 0.99
        lam: float = 0.95
        desired_kl: float = 0.008
        max_grad_norm: float = 1.
        # Dagger parameters
        dagger_update_freq: int = 20
        dagger_coef_anneal_steps: int = 60000 
        dagger_coef: float = 0.1
        dagger_coef_min: float = 0.01 

        priv_reg_coef_schedual: List[float] = [0, 0.1, 2000, 3000]
        priv_reg_coef_schedual_resume: List[float] = [0, 0.1, 0, 1]
        grad_penalty_coef: float = 0.0
        normalizer_update_iterations: int = 3000
        grad_penalty_coef_schedule: List[float] = [0.00, 0.00, 700, 1000]
        std_schedule: List[float] = [1.0, 0.4, 4000, 1500]
    

    class runner:
        runner_class_name: str = 'OnPolicyRunnerMimic'
        policy_class_name: str = 'ActorCriticMimic'
        algorithm_class_name: str = 'PPO'
        num_steps_per_env: int = 24
        max_iterations: int = 30_002
        warm_iters: int = 100

        # logging
        save_interval: int = 500
        experiment_name: str = 'test'
        run_name: str = ''
        # load and resume
        resume: bool = False
        load_run: int = -1
        checkpoint: int = -1
        resume_path: Union[str, None] = None

class DefaultPPODaggerCfg(DefaultRobotCfgPPO):
    class runner(DefaultRobotCfgPPO.runner):
        teacher_experiment_name: str = 'test'
        teacher_proj_name: str = 't1_priv_mimic'
        teacher_checkpoint: int = -1
        eval_student: bool = False