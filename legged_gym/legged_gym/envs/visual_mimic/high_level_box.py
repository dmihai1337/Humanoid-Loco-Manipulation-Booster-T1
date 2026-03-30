# Box env implementation notes (relative to t1_visual_mimic.VisualMimicBase):
# - Adds a second actor (box) per env and keeps box handles/root states.
# - Extends root/rigid-body tensors to include both humanoid + box actors.
# - Adds box reset and per-episode placement using cfg.box offset/size.
# - Extends observations with box pos/vel (local or world) via _get_box_obs.
# - Sizes force tensors for total bodies to keep apply_rigid_body_force_tensors valid.
import os
import numpy as np
import torch

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import (
    get_axis_params,
    quat_from_euler_xyz,
    quat_rotate_inverse,
    torch_rand_float,
)

from legged_gym.envs.visual_mimic.base import VisualMimicBase
from legged_gym.envs.configs.visual_mimic.high_level_config import VisualMimicHighLevelBoxCameraCfg
from legged_gym.envs.base.humanoid_char import convert_to_local_root_body_pos
from legged_gym import LEGGED_GYM_ROOT_DIR
from typing_extensions import override
from termcolor import cprint

class VisualMimicHighLevelBox(VisualMimicBase):
    """T1 mimic env with an extra dynamic box actor and box state in observations."""

    def __init__(self, cfg: VisualMimicHighLevelBoxCameraCfg, sim_params, physics_engine, sim_device, headless):
        self.cfg = cfg
        self._actors_per_env = 2  # humanoid + box
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    @override
    def _post_create_actor_hook(self, i, env_handle, pos, start_pose,robot_handle,extra_assets):
        # print("post creation actor hook")
        box_cfg = extra_assets['config']
        box_asset = extra_assets['asset']
        
        self._humanoid_actor_indices.append(
            self.gym.get_actor_index(env_handle, robot_handle, gymapi.DOMAIN_SIM)
        )
        rand_yaw = 0.0
        if self.cfg.env.randomize_start_yaw:
            rand_yaw = self.cfg.env.rand_yaw_range * np.random.uniform(-1.0, 1.0)
            start_pose.r = gymapi.Quat.from_euler_zyx(0.0, 0.0, rand_yaw)

        box_pose = gymapi.Transform()
        box_xy_offset = self._box_xy_offset
        if rand_yaw != 0.0:
            c = np.cos(rand_yaw)
            s = np.sin(rand_yaw)
            rot = torch.tensor([[c, -s], [s, c]], device=self.device, dtype=torch.float)
            box_xy_offset = rot @ box_xy_offset
        box_pos = pos.clone()
        box_pos[:2] += box_xy_offset
        if abs(box_cfg.offset[2]) < 1e-6:
            box_pos[2] = self.env_origins[i, 2] + box_cfg.size[2] * 0.5
        else:
            box_pos[2] = self.env_origins[i, 2] + box_cfg.offset[2]
        box_pose.p = gymapi.Vec3(*box_pos)
        box_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        box_handle = self.gym.create_actor(env_handle, box_asset, box_pose, "box", i, 0, 0)
        self._box_actor_indices.append(
            self.gym.get_actor_index(env_handle, box_handle, gymapi.DOMAIN_SIM)
        )
        shape_props = self.gym.get_actor_rigid_shape_properties(env_handle, box_handle)
        for s in range(len(shape_props)):
            shape_props[s].friction = box_cfg.friction
            shape_props[s].restitution = box_cfg.restitution
        self.gym.set_actor_rigid_shape_properties(env_handle, box_handle, shape_props)
        self.gym.set_rigid_body_color(
            env_handle, box_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1.0, 0.0, 0.0)
        )
        self.box_handles.append(box_handle)

        self._box_init_states[i, 0:3] = box_pos
        self._box_init_states[i, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self._box_init_states[i, 7:13] = 0.0

    @override
    def _prepare_extra_assets(self):
        # print("Preparing extra box asset")

        self.box_handles = []
        self._humanoid_actor_indices = []
        self._box_actor_indices = []

        box_cfg = self.cfg.box
        self._box_xy_offset = torch.tensor(box_cfg.offset[:2], device=self.device, dtype=torch.float)
        box_asset_options = gymapi.AssetOptions()
        box_asset_options.fix_base_link = box_cfg.fixed_base
        box_asset_options.density = box_cfg.density
        box_asset = self.gym.create_box(
            self.sim, box_cfg.size[0], box_cfg.size[1], box_cfg.size[2], box_asset_options
        )
        self.box_num_bodies = self.gym.get_asset_rigid_body_count(box_asset)

        self._box_init_states = torch.zeros(
            self.num_envs, 13, dtype=torch.float, device=self.device, requires_grad=False
        )
        return {
                "asset": box_asset,
                "config": self.cfg.box
            }

    @override
    def _finalize_extra_indices(self):
        # print("finalize extra indices")
        self._humanoid_actor_indices = torch.tensor(
            self._humanoid_actor_indices, device=self.device, dtype=torch.int32
        )
        self._box_actor_indices = torch.tensor(self._box_actor_indices, device=self.device, dtype=torch.int32)

    # TODO: should be added, a lot of copy code
    def _init_buffers(self):
        # self._load_motions()
        # if self.viewer is None:
        #     self.max_episode_length_s = self._get_max_motion_len().item()
        #     self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.common_step_counter = 0
        cprint("Initialized common_step_counter to 0","cyan")

        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        all_root_states = gymtorch.wrap_tensor(actor_root_state)
        # Keep a raw view for Isaac Gym API calls; use reshaped view for indexing.
        self.all_root_states_raw = all_root_states
        self.all_root_states = all_root_states.view(self.num_envs, self._actors_per_env, 13)
        self.root_states = self.all_root_states[:, 0, :]
        self.box_root_states = self.all_root_states[:, 1, :]

        rigid_body_states_all = gymtorch.wrap_tensor(rigid_body_state_tensor).view(self.num_envs, -1, 13)
        self.rigid_body_states_all = rigid_body_states_all
        self.rigid_body_states = rigid_body_states_all[:, : self.num_bodies, :]
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]

        self.force_sensor_tensor = gymtorch.wrap_tensor(force_sensor_tensor).view(self.num_envs, 2, 6)
        contact_forces_all = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3)
        self.contact_forces_all = contact_forces_all
        self.contact_forces = contact_forces_all[:, : self.num_bodies, :]

        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = torch.tensor(
            get_axis_params(-1.0, self.up_axis_idx), device=self.device, dtype=torch.float
        ).repeat((self.num_envs, 1))
        self.forward_vec = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float).repeat(
            (self.num_envs, 1)
        )
        self.torques = torch.zeros(
            self.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False
        )
        # forces shape: (num_envs, total_bodies, 3)： robot bodies + box bodies
        total_bodies = self.rigid_body_states_all.shape[1]
        self.forces = torch.zeros(
            self.num_envs, total_bodies, 3, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.p_gains = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_actions = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_high_level_actions = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_torques = torch.zeros_like(self.torques)

        str_rng = self.cfg.domain_rand.motor_strength_range
        self.motor_strength = (
            (str_rng[1] - str_rng[0])
            * torch.rand(2, self.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            + str_rng[0]
        )
        if self.cfg.env.history_encoding:
            self.obs_history_buf = torch.zeros(
                self.num_envs, self.cfg.env.history_len, self.cfg.env.n_obs_single, device=self.device
            )
        self.action_history_buf = torch.zeros(
            self.num_envs, self.cfg.domain_rand.action_buf_len, self.num_actions, device=self.device
        )

        self.contact_buf = torch.zeros(self.num_envs, self.cfg.env.contact_buf_len, 2, device=self.device)

        self.commands = torch.zeros(
            self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.feet_air_time = torch.zeros(
            self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False
        )
        self.feet_land_time = torch.zeros(
            self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_contacts = torch.zeros(
            self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False
        )
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.episode_init_origin = self.env_origins.clone()
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.measured_heights = 0

        self.episode_length = torch.zeros((self.num_envs), device=self.device)

        self._ref_body_pos = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        self.feet_force_sum = torch.ones(self.num_envs, 2, device=self.device)
        key_bodies = self.cfg.motion.key_bodies
        upper_key_bodies = self.cfg.motion.upper_key_bodies
        self._key_body_ids = self._build_body_ids_tensor(key_bodies)
        self._upper_key_body_ids = self._build_body_ids_tensor(upper_key_bodies)
        self.init_yaw = torch.zeros(self.num_envs, device=self.device)

        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.default_dof_pos_all = torch.zeros(
            self.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False
        )
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.0
                self.d_gains[i] = 0.0
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        self.default_dof_pos_all[:] = self.default_dof_pos[0]

        self.height_update_interval = 1
        if hasattr(self.cfg.env, "height_update_dt"):
            self.height_update_interval = int(self.cfg.env.height_update_dt / (self.cfg.sim.dt * self.cfg.control.decimation))

        # self._init_motion_buffers()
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

    def _reset_root_states(self, env_ids, root_vel=None, root_quat=None, root_pos=None, root_ang_vel=None):
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            if self.cfg.env.randomize_start_pos:
                rand_pos = torch_rand_float(-0.3, 0.3, (len(env_ids), 2), device=self.device)
                self.root_states[env_ids, :2] += rand_pos
                self.episode_init_origin[env_ids, :2] = self.env_origins[env_ids, :2] + rand_pos
            if self.cfg.env.randomize_start_yaw:
                rand_yaw = torch_rand_float(-1, 1, (len(env_ids), 1), device=self.device).squeeze(1)
                quat = quat_from_euler_xyz(0 * rand_yaw, 0 * rand_yaw, rand_yaw)
                self.root_states[env_ids, 3:7] = quat[:, :]

            if root_vel is not None:
                self.root_states[env_ids, 7:10] = root_vel[env_ids, :]
            if root_quat is not None:
                self.root_states[env_ids, 3:7] = root_quat[env_ids, :]
            if root_pos is not None:
                self.root_states[env_ids, 2] = root_pos[env_ids, 2] + 0.05
                self.root_states[env_ids, :2] += root_pos[env_ids, :2]
            if root_ang_vel is not None:
                self.root_states[env_ids, 10:13] = root_ang_vel[env_ids, :]
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]

        actor_ids = self._humanoid_actor_indices[env_ids].to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.all_root_states_raw),
            gymtorch.unwrap_tensor(actor_ids),
            len(actor_ids),
        )

    def _reset_dofs(self, env_ids, dof_pos, dof_vel):
        dof_pos_src = dof_pos if dof_pos.shape[0] == len(env_ids) else dof_pos[env_ids]
        dof_vel_src = dof_vel if dof_vel.shape[0] == len(env_ids) else dof_vel[env_ids]
        self.dof_pos[env_ids] = dof_pos_src * torch_rand_float(
            0.8, 1.2, (len(env_ids), self.num_dof), device=self.device
        )
        self.dof_vel[env_ids] = dof_vel_src
        actor_ids = self._humanoid_actor_indices[env_ids].to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(actor_ids),
            len(actor_ids),
        )

    def _reset_box_states(self, env_ids):
        if len(env_ids) == 0:
            return
        self.box_root_states[env_ids] = self._box_init_states[env_ids]
        box_pos = self.box_root_states[env_ids, 0:3]
        box_pos[:, :2] = self.episode_init_origin[env_ids, :2]
        box_pos[:, :2] += self._box_xy_offset
        if abs(self.cfg.box.offset[2]) < 1e-6:
            box_pos[:, 2] = self.env_origins[env_ids, 2] + self.cfg.box.size[2] * 0.5
        else:
            box_pos[:, 2] = self.env_origins[env_ids, 2] + self.cfg.box.offset[2]
        self.box_root_states[env_ids, 0:3] = box_pos
        self.box_root_states[env_ids, 7:13] = 0.0
        actor_ids = self._box_actor_indices[env_ids].to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.all_root_states_raw),
            gymtorch.unwrap_tensor(actor_ids),
            len(actor_ids),
        )

    def reset_idx(self, env_ids, motion_ids=None):
        super().reset_idx(env_ids)

        if len(env_ids) == 0:
            return
        self._reset_box_states(env_ids)

    def _push_robots(self):
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device)
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.all_root_states_raw))

    def _get_box_obs(self):
        # print("getting box obs")
        box_pos = self.box_root_states[:, 0:3]
        box_vel = self.box_root_states[:, 7:10]
        if self.cfg.box.obs_local:
            rel_pos = box_pos - self.root_states[:, 0:3]
            rel_vel = box_vel - self.root_states[:, 7:10]
            box_pos = quat_rotate_inverse(self.root_states[:, 3:7], rel_pos)
            box_vel = quat_rotate_inverse(self.root_states[:, 3:7], rel_vel)
        if self.cfg.box.obs_vel:
            return torch.cat((box_pos, box_vel), dim=-1)
        return box_pos

    def get_extra_obs(self):
        return self._get_box_obs()
