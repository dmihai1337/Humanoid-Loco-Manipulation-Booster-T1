from isaacgym.torch_utils import *
import torch

from legged_gym.envs.base.humanoid_mimic import HumanoidMimic
from legged_gym.envs.configs.visual_mimic.base_config import VisualMimicPrivCfg
from legged_gym.gym_utils.math import *
from pose.utils import torch_utils
from legged_gym.envs.base.legged_robot import euler_from_quaternion
from legged_gym.envs.base.humanoid_char import convert_to_local_root_body_pos, convert_to_global_root_body_pos
from termcolor import cprint
from typing_extensions import override

def g1_body_from_38_to_52(body_pos_38: torch.Tensor) -> torch.Tensor:
    """
    Convert joint coordinates from shape (N, 38, 3) to (N, 52, 3).
    Extra finger joints are filled with (0, 0, 0).
    """
    idx_map_52_list = [-1] * 52
    for i in range(30):
        idx_map_52_list[i] = i
    idx_map_52_list[37] = 30
    idx_map_52_list[38] = 31
    idx_map_52_list[39] = 32
    idx_map_52_list[40] = 33
    idx_map_52_list[41] = 34
    idx_map_52_list[42] = 35
    idx_map_52_list[43] = 36
    idx_map_52_list[44] = 37

    idx_map_52 = torch.tensor(idx_map_52_list,
                              dtype=torch.long,
                              device=body_pos_38.device)

    N = body_pos_38.shape[0]
    body_pos_52 = torch.zeros((N, 52, 3),
                              dtype=body_pos_38.dtype,
                              device=body_pos_38.device)

    valid_mask = (idx_map_52 >= 0)
    body_pos_52[:, valid_mask, :] = body_pos_38[:, idx_map_52[valid_mask], :]

    return body_pos_52

class VisualMimicBase(HumanoidMimic):
    def __init__(self, cfg: VisualMimicPrivCfg, sim_params, physics_engine, sim_device, headless):
        self.cfg = cfg
        self.obs_type = cfg.env.obs_type

        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

        self.last_feet_z = 0.05
        self.episode_length = torch.zeros((self.num_envs), device=self.device)
        self.feet_height = torch.zeros((self.num_envs, 2), device=self.device)

        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        
        if self.obs_type == 'student':
            self.total_env_steps_counter = 24 * 100000
            self.global_counter = 24 * 100000
            # self.motion_difficulty = torch.ones_like(self.motion_difficulty)

        # Parameters which should be placed in the config:
        self.waist_dof_idx = self.cfg.asset.waist_dof_idx
        self.ankle_dof_idx = self.cfg.asset.ankle_dof_idx

    def _reset_ref_motion(self, env_ids, motion_ids=None):
        n = len(env_ids)
        if motion_ids is None:
            motion_ids = self._motion_lib.sample_motions(n, motion_difficulty=self.motion_difficulty)
        
        if self._rand_reset:
            motion_times = self._motion_lib.sample_time(motion_ids)
        else:
            motion_times = torch.zeros(motion_ids.shape, device=self.device, dtype=torch.float)
        
        self._motion_ids[env_ids] = motion_ids
        self._motion_time_offsets[env_ids] = motion_times
        
        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel, body_pos = self._motion_lib.calc_motion_frame(motion_ids, motion_times)
        root_pos[:, 2] += self.cfg.motion.height_offset
        
        self._ref_root_pos[env_ids] = root_pos
        self._ref_root_rot[env_ids] = root_rot
        self._ref_root_vel[env_ids] = root_vel
        self._ref_root_ang_vel[env_ids] = root_ang_vel
        self._ref_dof_pos[env_ids] = dof_pos
        self._ref_dof_vel[env_ids] = dof_vel
        # TODO: t1 specific, subject to change
        if body_pos.shape[1] != self._ref_body_pos[env_ids].shape[1] and self.cfg.asset.augment_body_pos_function:
            body_pos = self.cfg.asset.augment_body_pos_function(body_pos)
        self._ref_body_pos[env_ids] = convert_to_global_root_body_pos(root_pos=root_pos, root_rot=root_rot, body_pos=body_pos)
    
    
    def _update_ref_motion(self):
        motion_ids = self._motion_ids
        motion_times = self._get_motion_times()
        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel, body_pos = self._motion_lib.calc_motion_frame(motion_ids, motion_times)
        root_pos[:, 2] += self.cfg.motion.height_offset
        root_pos[:, :2] += self.episode_init_origin[:, :2]
        
        self._ref_root_pos[:] = root_pos
        self._ref_root_rot[:] = root_rot
        self._ref_root_vel[:] = root_vel
        self._ref_root_ang_vel[:] = root_ang_vel
        self._ref_dof_pos[:] = dof_pos
        self._ref_dof_vel[:] = dof_vel
        # TODO: t1 specific, subject to change
        if body_pos.shape[1] != self._ref_body_pos.shape[1]:
            body_pos = t1_body_from_38_to_52(body_pos)
        self._ref_body_pos[:] = convert_to_global_root_body_pos(root_pos=root_pos, root_rot=root_rot, body_pos=body_pos)
        
    def _update_motion_difficulty(self, env_ids):
        if self.obs_type == 'priv':
            super()._update_motion_difficulty(env_ids)
        elif self.obs_type == 'student':
            super()._update_motion_difficulty(env_ids) # currently we use the same strategy for student
        else:
            return

    def _get_body_indices(self):
        upper_arm_names = []
        for pattern in  self.cfg.asset.upper_arm_names:
            upper_arm_names.extend([s for s in self.body_names if pattern in s])
        lower_arm_names = [s for s in self.body_names if self.cfg.asset.lower_arm_name in s]
        torso_name = [s for s in self.body_names if self.cfg.asset.torso_name in s]
        self.torso_indices = torch.zeros(len(torso_name), dtype=torch.long, device=self.device,
                                                 requires_grad=False)
        for j in range(len(torso_name)):
            self.torso_indices[j] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0],
                                                                                  torso_name[j])
        self.upper_arm_indices = torch.zeros(len(upper_arm_names), dtype=torch.long, device=self.device,
                                                     requires_grad=False)
        for j in range(len(upper_arm_names)):
            self.upper_arm_indices[j] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0],
                                                                                upper_arm_names[j])
        self.lower_arm_indices = torch.zeros(len(lower_arm_names), dtype=torch.long, device=self.device,
                                                requires_grad=False)
        for j in range(len(lower_arm_names)):
            self.lower_arm_indices[j] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0],
                                                                                lower_arm_names[j])
        knee_names = [s for s in self.body_names if self.cfg.asset.shank_name in s]
        self.knee_indices = torch.zeros(len(knee_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(knee_names)):
            self.knee_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], knee_names[i])
    
    def _init_buffers(self):
        super()._init_buffers()
        # History buffers for the Dagger/Distillation process
        # Initialize Observation History Buffer
        self.obs_history_buf = torch.zeros(
            (self.num_envs, self.cfg.env.history_len, self.cfg.env.n_obs_single), 
            device=self.device
        )
        cprint(f"Initialized obs_history_buf: {list(self.obs_history_buf.shape)} (Student)", "yellow")

        # Initialize Privileged Observation History Buffer
        self.privileged_obs_history_buf = torch.zeros(
            (self.num_envs, self.cfg.env.history_len, self.cfg.env.num_privileged_obs), 
            device=self.device
        )
        cprint(f"Initialized privileged_obs_history_buf: {list(self.privileged_obs_history_buf.shape)} (Teacher)", "yellow")

        # Assertion check to prevent silent shape mismatches
        assert self.obs_history_buf.shape[-1] == self.cfg.env.n_obs_single, "Student history buffer feature dim mismatch!"
        assert self.privileged_obs_history_buf.shape[-1] == self.cfg.env.num_privileged_obs, "Privileged history buffer feature dim mismatch!"

    def _get_noise_scale_vec(self, cfg):
        noise_scale_vec = torch.zeros(1, self.cfg.env.n_proprio, device=self.device)
        if not self.cfg.noise.add_noise:
            return noise_scale_vec
        
        ang_vel_dim = 3
        imu_dim = 2
        # Indexing for proprioceptive noise
        noise_scale_vec[:, 0:ang_vel_dim] = self.cfg.noise.noise_scales.ang_vel
        noise_scale_vec[:, ang_vel_dim:ang_vel_dim+imu_dim] = self.cfg.noise.noise_scales.imu
        noise_scale_vec[:, ang_vel_dim+imu_dim:ang_vel_dim+imu_dim+self.num_dof] = self.cfg.noise.noise_scales.dof_pos
        noise_scale_vec[:, ang_vel_dim+imu_dim+self.num_dof:ang_vel_dim+imu_dim+2*self.num_dof] = self.cfg.noise.noise_scales.dof_vel
        return noise_scale_vec

    def debug_obs_shapes(self, components: dict):
        """Prints shapes of observation components in a clean table."""
        cprint("\n--- Observation Shape Debugger ---", "yellow")
        total_size = 0
        for name, tensor in components.items():
            size = tensor.shape[-1]
            total_size += size
            # Convert the list to a string before applying the format padding
            shape_str = str(list(tensor.shape))
            print(f"{name:25} | Shape: {shape_str:15} | Size: {size}")
        cprint(f"{'TOTAL SIZE':25} | {total_size}", "green")
        print("----------------------------------\n")
            
    def _get_future_mocap_data(self):
        """Returns mocap root/joint/key-body states for all target observation steps."""
        num_steps = self._tar_obs_steps.shape[0]
        assert num_steps > 0, "Invalid number of target observation steps"
        motion_times = self._get_motion_times().unsqueeze(-1)
        obs_motion_times = self._tar_obs_steps * self.dt + motion_times
        motion_ids_tiled = torch.broadcast_to(self._motion_ids.unsqueeze(-1), obs_motion_times.shape)
        motion_ids_tiled = motion_ids_tiled.flatten()
        obs_motion_times = obs_motion_times.flatten()
        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel, body_pos = self._motion_lib.calc_motion_frame(motion_ids_tiled, obs_motion_times)
        # root_pos: mocap root translation in world frame before offsets
        # root_rot: mocap root orientation quaternion
        # root_vel: mocap root linear velocity (world frame)
        # root_ang_vel: mocap root angular velocity (world frame)
        # dof_pos: mocap joint positions for all controllable DoFs
        # dof_vel: mocap joint velocities matching dof_pos ordering
        # body_pos: mocap key-body local positions used for keypoint tracking
        root_pos[:, 2] += self.cfg.motion.height_offset
        root_pos[:, :2] += self.episode_init_origin[:, :2].repeat_interleave(num_steps, dim=0)
        
        roll, pitch, yaw = euler_from_quaternion(root_rot)
        if not self.global_obs:
            root_vel = quat_rotate_inverse(root_rot, root_vel)
            root_ang_vel = quat_rotate_inverse(root_rot, root_ang_vel)
        key_body_pos_local = body_pos[:, self._key_body_ids_motion, :]  # mocap key bodies (local root frame)
        key_body_pos_for_obs = key_body_pos_local
        if self.global_obs:
            key_body_pos_for_obs = convert_to_global_root_body_pos(root_pos=root_pos, root_rot=root_rot, body_pos=key_body_pos_for_obs)

        data = {
            "num_steps": num_steps,
            "root_pos": root_pos.reshape(self.num_envs, num_steps, -1),
            "root_rot": root_rot.reshape(self.num_envs, num_steps, -1),
            "root_vel": root_vel.reshape(self.num_envs, num_steps, -1),
            "root_ang_vel": root_ang_vel.reshape(self.num_envs, num_steps, -1),
            "dof_pos": dof_pos.reshape(self.num_envs, num_steps, -1),
            "roll": roll.reshape(self.num_envs, num_steps, 1),
            "pitch": pitch.reshape(self.num_envs, num_steps, 1),
            "yaw": yaw.reshape(self.num_envs, num_steps, 1),
            "key_body_pos_local": key_body_pos_local.reshape(self.num_envs, num_steps, len(self._key_body_ids_motion), 3),
            "key_body_pos_for_obs": key_body_pos_for_obs.reshape(self.num_envs, num_steps, -1),
        }
        return data

    def _get_mimic_obs(self):
        future_data = self._get_future_mocap_data()
        root_pos = future_data["root_pos"]
        root_vel = future_data["root_vel"]
        root_ang_vel = future_data["root_ang_vel"]
        dof_pos = future_data["dof_pos"]
        roll = future_data["roll"]
        pitch = future_data["pitch"]
        yaw = future_data["yaw"]
        whole_key_body_pos = future_data["key_body_pos_for_obs"]
     
        # teacher v0
        priv_mimic_obs_buf = torch.cat((
            root_pos[..., 2:3], # 1 dim
            roll, pitch, yaw, # 3 dims
            root_vel, # 3 dims
            root_ang_vel[..., 2:3], # 1 dim, yaw only
            dof_pos, # num_dof dims
            whole_key_body_pos, # num_bodies * 3 dims
        ), dim=-1) # shape: (num_envs, num_steps, 7 + num_dof + num_key_bodies * 3)
        
        
        # v6, align mocap
        mimic_obs_buf = torch.cat((
            root_pos[..., 2:3], # 1 dim
            roll, pitch, yaw, # 3 dims
            root_vel, # 3 dims
            root_ang_vel[..., 2:3], # 1 dim, yaw only
            dof_pos, # num_dof dims
        ), dim=-1)[:, 0:1] # shape: (num_envs, 1, 7 + num_dof)
        
        
        return priv_mimic_obs_buf.reshape(self.num_envs, -1), mimic_obs_buf.reshape(self.num_envs, -1)

    def _compute_delta_mimic_series(self, future_data, key_body_pos_local_robot):
        """
        Yaw-only frame 的 per-step delta:
        [Δroot_xyz_in_yaw_frame, Δkeypoints_local_in_yaw_frame]
        
        说明：
        - 统一用“机器人当前 yaw”定义的水平坐标系（x前、y左、z上）
        - 忽略 roll/pitch 带来的坐标轴倾斜，delta 更稳、更适合高层任务接口
        """
        num_steps = future_data["num_steps"]

        # ---------- reference (mocap) ----------
        ref_root_world = future_data["root_pos"]           # (N, S, 3) world
        ref_root_rot = future_data["root_rot"]             # (N, S, 4) world quat
        ref_key_local_refroot = future_data["key_body_pos_local"]  # (N, S, K, 3) local in ref-root frame

        # ref keypoints: local(ref-root) -> world
        ref_key_world = convert_to_global_root_body_pos(
            root_pos=ref_root_world.reshape(self.num_envs * num_steps, 3),
            root_rot=ref_root_rot.reshape(self.num_envs * num_steps, 4),
            body_pos=ref_key_local_refroot.reshape(self.num_envs * num_steps, -1, 3),
        ).reshape(self.num_envs, num_steps, -1, 3)  # (N, S, K, 3)

        # ---------- robot current ----------
        robot_root_world = self.root_states[:, :3]         # (N, 3)

        # 关键：构造 yaw-only quaternion（绕世界 z 轴旋转 yaw）
        # 你的 env 里已经有 self.yaw（compute_observations 里也用过）
        yaw = self.yaw  # (N,)
        yaw_quat = quat_from_euler_xyz(
            torch.zeros_like(yaw),
            torch.zeros_like(yaw),
            yaw
        )  # (N, 4)

        # ---------- root delta: world -> yaw frame ----------
        root_delta_world = ref_root_world - robot_root_world[:, None, :]  # (N, S, 3)

        # 用 yaw-only quat 做 local
        root_delta_yaw = convert_to_local_root_body_pos(
            yaw_quat.repeat_interleave(num_steps, dim=0),
            root_delta_world.reshape(self.num_envs * num_steps, 1, 3)
        ).reshape(self.num_envs, num_steps, 3)  # (N, S, 3)

        # ---------- keypoints delta: world -> yaw frame ----------
        ref_key_rel_world = ref_key_world - robot_root_world[:, None, None, :]  # (N, S, K, 3)

        ref_key_yaw = convert_to_local_root_body_pos(
            yaw_quat.repeat_interleave(num_steps, dim=0),
            ref_key_rel_world.reshape(self.num_envs * num_steps, -1, 3)
        ).reshape(self.num_envs, num_steps, -1, 3)  # (N, S, K, 3)

        # 机器人当前 keypoints：你传进来的 key_body_pos_local_robot 是 full-root-local
        # 但 yaw-only delta 要的是 yaw-frame 下的 robot keypoints，所以这里必须重新算一次 yaw-frame 的 robot keypoints
        # 做法：把机器人 keypoints world->root-centered->yaw-local
        key_body_pos_world = self.rigid_body_states[:, self._key_body_ids, :3]   # (N, K, 3)
        key_body_rel_world = key_body_pos_world - robot_root_world[:, None, :]   # (N, K, 3)
        key_body_yaw = convert_to_local_root_body_pos(
            yaw_quat,
            key_body_rel_world
        )  # (N, K, 3)

        key_delta_yaw = ref_key_yaw - key_body_yaw[:, None, :, :]  # (N, S, K, 3)

        # ---------- concat ----------
        delta_series = torch.cat(
            (root_delta_yaw, key_delta_yaw.reshape(self.num_envs, num_steps, -1)),
            dim=-1
        )  # (N, S, 3 + 3*K)

        return delta_series


    def _get_delta_student_mimic_obs(self, future_data, key_body_pos_local_robot):
        """Student delta mimic obs: use current-step delta (30 dims)."""
        delta_series = self._compute_delta_mimic_series(future_data, key_body_pos_local_robot)
        return delta_series[:, 0, :]

    def _get_delta_priv_mimic_obs(self, future_data, key_body_pos_local_robot):
        """Teacher delta mimic obs: flatten per-step deltas matching priv mimic steps."""
        delta_series = self._compute_delta_mimic_series(future_data, key_body_pos_local_robot)
        return delta_series.reshape(self.num_envs, -1)

    @override
    def compute_observations(self):
        if self.enable_mimic:
            self.compute_mimic_observations()
        else:
            self.compute_non_mimic_observations()

    def compute_mimic_observations(self):
        future_mocap_data = self._get_future_mocap_data()
        # === Robot sensor/proprio data (current env state: IMU, root, 23 joints, keypoints) ===
        imu_obs = torch.stack((self.roll, self.pitch), dim=1)  # on-board IMU (roll/pitch) from simulated robot
        self.base_yaw_quat = quat_from_euler_xyz(0*self.yaw, 0*self.yaw, self.yaw)
        
        proprio_obs_buf = torch.cat((
                            self.base_ang_vel  * self.obs_scales.ang_vel,   # 3 dims, robot root angular velocity
                            imu_obs,    # 2 dims, robot IMU roll/pitch
                            self.reindex((self.dof_pos - self.default_dof_pos_all) * self.obs_scales.dof_pos),  # robot 23 joint positions
                            self.reindex(self.dof_vel * self.obs_scales.dof_vel),  # robot 23 joint velocities
                            self.reindex(self.action_history_buf[:, -1]),  # last action command applied to the robot joints
                            ),dim=-1)
        
        if self.cfg.noise.add_noise and self.headless:
            proprio_obs_buf += (2 * torch.rand_like(proprio_obs_buf) - 1) * self.noise_scale_vec * min(self.total_env_steps_counter / (self.cfg.noise.noise_increasing_steps * 24),  1.)
        elif self.cfg.noise.add_noise and not self.headless:
            proprio_obs_buf += (2 * torch.rand_like(proprio_obs_buf) - 1) * self.noise_scale_vec
        else:
            proprio_obs_buf += 0.
        dof_vel_start_dim = 5 + self.dof_pos.shape[1]

        # disable ankle dof
        ankle_idx = [15, 16, 21, 22]
        proprio_obs_buf[:, [dof_vel_start_dim + i for i in ankle_idx]] = 0.
        
        key_body_pos_world = self.rigid_body_states[:, self._key_body_ids, :3]  # robot key body world positions from simulator (e.g. 9 points)
        key_body_pos_rel = key_body_pos_world - self.root_states[:, None, :3]
        if not self.global_obs:
            key_body_pos = convert_to_local_root_body_pos(self.root_states[:, 3:7], key_body_pos_rel)
        else:
            key_body_pos = key_body_pos_rel
        key_body_pos_local_robot = convert_to_local_root_body_pos(self.root_states[:, 3:7], key_body_pos_rel)  # always keep a local copy for deltas
        key_body_pos = key_body_pos.reshape(self.num_envs, -1) # shape: (num_envs, num_key_bodies * 3)

        delta_priv_mimic_obs = self._get_delta_priv_mimic_obs(future_mocap_data, key_body_pos_local_robot)
        delta_mimic_obs = self._get_delta_student_mimic_obs(future_mocap_data, key_body_pos_local_robot)
        
        if self.cfg.domain_rand.domain_rand_general:
            priv_info = torch.cat((
                self.base_lin_vel, # 3 dims, robot root linear velocity (from simulator)
                self.root_states[:, 2:3], # 1 dim, robot root height (from simulator)
                key_body_pos, # 3 dims,robot key body relative positions
                self.contact_forces[:, self.feet_indices, 2] > 5., # 2 dims, foot contact
                self.mass_params_tensor,
                self.friction_coeffs_tensor,
                self.motor_strength[0] - 1, 
                self.motor_strength[1] - 1,
            ), dim=-1)
        else:
            priv_info = torch.zeros((self.num_envs, self.cfg.env.n_priv_info), device=self.device)
        
        obs_buf = torch.cat((
            delta_mimic_obs,
            proprio_obs_buf,
        ), dim=-1)
        
        priv_obs_buf = torch.cat((
            delta_priv_mimic_obs,
            proprio_obs_buf,
            priv_info,
        ), dim=-1)
        
        self.privileged_obs_buf = priv_obs_buf
        
        if self.obs_type == 'priv':
            self.obs_buf = priv_obs_buf
        elif self.obs_type == 'student':
            # Student observation includes temporal history
            self.obs_buf = torch.cat([obs_buf, self.obs_history_buf.view(self.num_envs, -1)], dim=-1)


        # 6. Update History Buffers
        if self.cfg.env.history_len > 0:
            self.privileged_obs_history_buf = torch.where(
                (self.episode_length_buf <= 1)[:, None, None], 
                torch.stack([priv_obs_buf] * self.cfg.env.history_len, dim=1),
                torch.cat([
                    self.privileged_obs_history_buf[:, 1:],
                    priv_obs_buf.unsqueeze(1)
                ], dim=1)
            )
            if self.obs_type == 'priv':
                self.obs_history_buf[:] = self.privileged_obs_history_buf[:]
            elif self.obs_type == 'student':
                self.obs_history_buf = torch.where(
                    (self.episode_length_buf <= 1)[:, None, None], 
                    torch.stack([obs_buf] * self.cfg.env.history_len, dim=1),
                    torch.cat([
                        self.obs_history_buf[:, 1:],
                        obs_buf.unsqueeze(1)
                    ], dim=1)
                )
        # --- DETAILED LOGGING FOR FINAL BUFFERS ---
        if self.common_step_counter == 1:
            # Component Calculations
            num_envs = self.num_envs
            # Proprio: ang_vel(3) + imu(2) + dof_pos(23) + dof_vel(23) + last_action(23) = 74
            proprio_dim = 3 + 2 + self.dof_pos.shape[1] + self.dof_vel.shape[1] + self.action_history_buf.shape[-1]
            mimic_dim = delta_mimic_obs.shape[-1]
            priv_mimic_dim = delta_priv_mimic_obs.shape[-1]
            
            # Priv Info Breakdown
            if self.cfg.domain_rand.domain_rand_general:
                # lin_vel(3) + height(1) + key_body(N*3) + contact(2) + mass + friction + motor(2)
                priv_info_dim = 3 + 1 + key_body_pos.shape[-1] + 2 + \
                                self.mass_params_tensor.shape[-1] + \
                                self.friction_coeffs_tensor.shape[-1] + 2
            else:
                priv_info_dim = self.cfg.env.n_priv_info

            print("\n" + "█"*60)
            cprint(" TENSOR COMPONENT ANALYSIS ", "yellow", "on_grey", attrs=["bold"])
            print("█"*60)

            # 1. Proprioceptive Buffer
            cprint(f"\n[1] PROPRIO_OBS_BUF: {list(proprio_obs_buf.shape)}", "green", attrs=["bold"])
            print(f"  • Root Ang Vel:  3")
            print(f"  • IMU (R/P):     2")
            print(f"  • Joint Pos:     {self.dof_pos.shape[1]}")
            print(f"  • Joint Vel:     {self.dof_vel.shape[1]}")
            print(f"  • Last Action:   {self.action_history_buf.shape[-1]}")
            print(f"  = Total Proprio: {proprio_dim}")

            # 2. Privileged Observation (Teacher)
            cprint(f"\n[2] PRIVILEGED_OBS_BUF (Teacher): {list(self.privileged_obs_buf.shape)}", "cyan", attrs=["bold"])
            print(f"  • Delta Mimic (Priv): {priv_mimic_dim}")
            print(f"  • Proprio Buffer:     {proprio_dim}")
            print(f"  • Privileged Info:    {priv_info_dim}")
            print(f"  = Total Teacher:      {priv_mimic_dim + proprio_dim + priv_info_dim}")

            # 3. Final Observation (Student/Active)
            cprint(f"\n[3] FINAL OBS_BUF (Mode: {self.obs_type}): {list(self.obs_buf.shape)}", "magenta", attrs=["bold"])
            if self.obs_type == 'student':
                history_size = self.obs_history_buf.view(num_envs, -1).shape[-1]
                print(f"  • Delta Mimic (Std):  {mimic_dim}")
                print(f"  • Proprio Buffer:      {proprio_dim}")
                print(f"  • History Stack:       {history_size} ({self.cfg.env.history_len} steps)")
            else:
                print(f"  • Same as Privileged Buffer")

            print("-" * 60)
            
            # Dimension Verification
            expected_priv = self.cfg.env.num_privileged_obs
            actual_priv = self.privileged_obs_buf.shape[-1]
            
            if actual_priv != expected_priv:
                cprint(f"❌ DIMENSION MISMATCH: Expected {expected_priv}, got {actual_priv}", "red", attrs=["bold"])
            else:
                cprint("✅ Dimensions align with configuration.", "green")
            
            print("█"*60 + "\n")
            self.first_main_obs_run = False

    def compute_non_mimic_observations(self):
        # 1. IMU & Orientation
        imu_obs = torch.stack((self.roll, self.pitch), dim=1) 
        self.base_yaw_quat = quat_from_euler_xyz(0*self.yaw, 0*self.yaw, self.yaw)

        # 2. Basic Proprioceptive Observation (Shared by Teacher and Student)
        proprio_obs_buf = torch.cat((
                self.base_ang_vel  * self.obs_scales.ang_vel,   # 3
                imu_obs,                                        # 2
                (self.dof_pos - self.default_dof_pos_all) * self.obs_scales.dof_pos, # num_dof
                self.dof_vel * self.obs_scales.dof_vel,                              # num_dof
                self.action_history_buf[:, -1],                                     # num_dof
                ), dim=-1)
        
        # Apply Noise
        if self.cfg.noise.add_noise:
            scale = min(self.total_env_steps_counter / (self.cfg.noise.noise_increasing_steps * 24), 1.) if self.headless else 1.
            proprio_obs_buf += (2 * torch.rand_like(proprio_obs_buf) - 1) * self.noise_scale_vec * scale

        # Masking Ankle Velocities (specific robot requirement)
        dof_vel_start_dim = 5 + self.dof_pos.shape[1]
        ankle_idx = [15, 16, 21, 22]
        proprio_obs_buf[:, [dof_vel_start_dim + i for i in ankle_idx]] = 0.
        
        # 3. Key Body Positions (Relative to Root)
        key_body_pos_rel = self.rigid_body_states[:, self._key_body_ids, :3] - self.root_states[:, None, :3]
        if not self.global_obs:
            key_body_pos = convert_to_local_root_body_pos(self.root_states[:, 3:7], key_body_pos_rel)
        else:
            key_body_pos = key_body_pos_rel
        key_body_pos = key_body_pos.reshape(self.num_envs, -1)

        # 4. Privileged Information (Teacher Only)
        if self.cfg.domain_rand.domain_rand_general:
            priv_info = torch.cat((
                self.base_lin_vel,                         # 3
                self.root_states[:, 2:3],                  # 1
                key_body_pos,                              # num_key * 3
                (self.contact_forces[:, self.feet_indices, 2] > 5.).float(), # 2
                self.mass_params_tensor,
                self.friction_coeffs_tensor,
                self.motor_strength[0] - 1, 
                self.motor_strength[1] - 1,
            ), dim=-1)
        else:
            priv_info = torch.zeros((self.num_envs, self.cfg.env.n_priv_info), device=self.device)
        
        # Gather components for debugging
        if self.common_step_counter == 1:
            obs_components = {
                "proprio_base (ang/imu)": torch.cat((self.base_ang_vel, imu_obs), dim=-1),
                "proprio_joints (pos/vel/act)": torch.cat(((self.dof_pos - self.default_dof_pos_all), self.dof_vel, self.action_history_buf[:, -1]), dim=-1),
                "priv_lin_vel_height": torch.cat((self.base_lin_vel, self.root_states[:, 2:3]), dim=-1),
                "priv_key_bodies": key_body_pos,
                "priv_dynamics (mass/fric/motor)": torch.cat((self.mass_params_tensor, self.friction_coeffs_tensor, self.motor_strength[0], self.motor_strength[1]), dim=-1)
            }

            # Print once then stop
            cprint("Debugging observation shapes!","cyan")
            self.debug_obs_shapes(obs_components)
                
            obs_components = {
                "priv_info": priv_info,
                "proprio_obs_buf": proprio_obs_buf,
            }
            # Print once then stop
            cprint("Debugging observation shapes!","cyan")
            self.debug_obs_shapes(obs_components)
        
        # 5. Assemble Final Observation Buffers
        # Student sees current proprioception
        obs_buf = proprio_obs_buf
        
        # Teacher sees current proprioception + privileged info
        priv_obs_buf = torch.cat((proprio_obs_buf, priv_info), dim=-1)
        
        self.privileged_obs_buf = priv_obs_buf
        
        if self.obs_type == 'priv':
            self.obs_buf = priv_obs_buf
        elif self.obs_type == 'student':
            # Student observation includes temporal history
            self.obs_buf = torch.cat([obs_buf, self.obs_history_buf.view(self.num_envs, -1)], dim=-1)


        # 6. Update History Buffers
        if self.cfg.env.history_len > 0:
            # Handle Resets (fill history with current frame if just reset)
            reset_mask = (self.episode_length_buf <= 1)[:, None, None]
            
            self.privileged_obs_history_buf = torch.where(
                reset_mask, 
                torch.stack([priv_obs_buf] * self.cfg.env.history_len, dim=1),
                torch.cat([self.privileged_obs_history_buf[:, 1:], priv_obs_buf.unsqueeze(1)], dim=1)
            )
            
            if self.obs_type == 'student':
                self.obs_history_buf = torch.where(
                    reset_mask, 
                    torch.stack([obs_buf] * self.cfg.env.history_len, dim=1),
                    torch.cat([self.obs_history_buf[:, 1:], obs_buf.unsqueeze(1)], dim=1)
                )

    # --- Extra Reward Functions ---
    def _reward_waist_dof_acc(self):
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt)[:, self.waist_dof_idx], dim=1)
    
    def _reward_waist_dof_vel(self):
        return torch.sum(torch.square(self.dof_vel[:, self.waist_dof_idx]), dim=1)
    
    def _reward_ankle_dof_acc(self):
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt)[:, self.ankle_dof_idx], dim=1)
    
    def _reward_ankle_dof_vel(self):
        return torch.sum(torch.square(self.dof_vel[:, self.ankle_dof_idx]), dim=1)
    
    def _reward_ankle_action(self):
        return torch.norm(self.action_history_buf[:, -1, self.ankle_dof_idx], dim=1)