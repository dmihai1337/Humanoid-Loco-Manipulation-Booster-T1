from typing_extensions import override

from .base_config import VisualMimicPrivCfg
from legged_gym import LEGGED_GYM_ROOT_DIR

class VisualMimicLowLevelCfg(VisualMimicPrivCfg):
    class env(VisualMimicPrivCfg.env):
        tar_obs_steps = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45,
                         50, 55, 60, 65, 70, 75, 80, 85, 90, 95,]
        
        num_actions = 23 # Matches the number of joints provided
        extra_critic_obs = 3

        history_len = 10
        env_spacing = 3.  # not used with heightfields/trimeshes 
        send_timeouts = True # send time out information to the algorithm
        episode_length_s = 10
        
        randomize_start_pos = True
        randomize_start_yaw = False
        
        history_encoding = True
        contact_buf_len = 10
        
        normalize_obs = True
        
        enable_early_termination = True
        pose_termination = True
        pose_termination_dist = 0.7
        rand_reset = True
        track_root = False
     
        # ADJUSTMENT: Reset dof_err_w to 23 equal weights. 
        # You must adjust this based on the specific joint order in your URDF.
        dof_err_w = [1.0] * 23
        global_obs = False
        
        ### CALCULATED IN POST_INIT() ###
        n_priv_latent: int = 0 # calculated in post_init()
        n_proprio: int = 0 # calculated in post_init()
        num_critic_observations: int = 0 # calculated in post_init()
        num_motion_observations: int = 0 # calculated in post_init()

    def post_init(self):
        """
        Calculates dependent variables AFTER the dictionary update.
        This ensures that if 'num_actions' changes in the dict, 
        'num_observations' updates automatically.
        """
        super().post_init()
        e = self.env
        # Equal for both:
        e.delta_mimic_dim = 3 + 3*e.num_key_bodies # root position + 3*num_keybodies
        e.n_priv_latent = 4 + 1 + 2*e.num_actions
        e.n_priv_info = e.delta_mimic_dim + 1 + 2 + e.n_priv_latent
        e.num_motion_steps = len(e.tar_obs_steps)

        # Privileged
        e.n_priv_mimic_obs = e.num_motion_steps * e.delta_mimic_dim
        e.n_proprio = 3 + 2 + 3*e.num_actions
        e.num_privileged_obs = e.n_priv_mimic_obs + e.n_proprio + e.n_priv_info # number of critic observations

        if e.obs_type == "student":
            # Used to initialize teacher and student actors with variables: 
            # "num_observations":           teacher: num_privileged_obs     student: num_observations
            # "num_critic_observations"     teacher: num_privileged_obs     student: num_privileged_obs
            # "num_motion_observations"     teacher: n_priv_mimic_obs       student: n_mimic_obs
            # "num_motion_steps"            teacher: num_motion_steps       student: 1
            # "num_actions"                 teacher: num_actions            student: num_actions

            # Enable motion encoder for student: use current-step delta mimic as motion input.
            e.n_mimic_obs = e.delta_mimic_dim
            e.n_obs_single = e.delta_mimic_dim + e.n_proprio
            e.num_observations = e.n_obs_single * (e.history_len + 1) # equal to env.num_obs
            

        elif e.obs_type == "priv":
            # Used to initialize teacher and student actors with variables: 
            # "num_observations":           teacher: n_obs_single
            # "num_critic_observations"     teacher: num_privileged_obs 
            # "num_motion_observations"     teacher: n_priv_mimic_obs
            # "num_motion_steps"            teacher: num_motion_steps
            # "num_actions"                 teacher: num_actions
            
            e.n_obs_single = e.n_priv_mimic_obs + e.n_proprio + e.n_priv_info
            e.num_observations = e.n_obs_single 
        else:
            raise ValueError("Observation type not known. Should be either <student> or <teacher>")

    class rewards(VisualMimicPrivCfg.rewards):
        # Rewards section remains largely the same, but you may need to
        # re-evaluate the impact of 'ankle' and 'waist' specific rewards
        # if the new joint names/groups change the behavior.
        regularization_names = [
                        # "dof_acc",
                        # "dof_vel",
                        # "action_rate",
                        ]
        regularization_scale = 1.0
        regularization_scale_range = [0.8,2.0]
        regularization_scale_curriculum = False
        regularization_scale_gamma = 0.0001

        # Tracking Rewards
        tracking_joint_dof = {"scale": 0.6}
        tracking_joint_vel = {"scale": 0.2}
        tracking_root_pose = {"scale": 0.6}
        tracking_root_vel = {"scale": 1.0}
        tracking_keybody_pos = {"scale": 2.0}
        
        # Contact & Gait
        feet_slip = {"scale": -0.1}
        feet_contact_forces = {"scale": -5e-4}      
        feet_stumble = {"scale": -1.25}
        feet_air_time = {"scale": 5.0}
        
        # Limits & Regularization
        dof_pos_limits = {"scale": -5.0}
        dof_torque_limits = {"scale": -1.0}
        dof_vel = {"scale": -1e-4}
        dof_acc = {"scale": -5e-8}
        action_rate = {"scale": -0.01}
        
        # Movement & Orientation
        ang_vel_xy = {"scale": -0.01}
        
        # Joint Specific Regularization
        ankle_dof_acc = {"scale": -5e-8 * 2}
        ankle_dof_vel = {"scale": -1e-4 * 2}
            
        min_dist = 0.1
        max_dist = 0.4
        max_knee_dist = 0.4
        feet_height_target = 0.2
        feet_air_time_target = 0.5
        only_positive_rewards = False
        tracking_sigma = 0.2
        tracking_sigma_ang = 0.125
        max_contact_force = 100  # Forces above this value are penalized
        soft_torque_limit = 0.95
        torque_safety_limit = 0.9
        root_height_diff_threshold = 0.2
