import os
import sys

import numpy as np

try:
    import cv2
except ImportError as exc:
    raise ImportError("cv2 is required for depth visualization. Please install opencv-python.") from exc

from isaacgym import gymapi

import torch

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.visual_mimic.high_level_box import VisualMimicHighLevelBox
from legged_gym.envs.configs.visual_mimic import VisualMimicHighLevelBoxCameraCfg
from legged_gym.gym_utils.helpers import class_to_dict, parse_arguments, parse_sim_params


def _parse_vec3(value, name):
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError(f"{name} must be three comma-separated values, got: {value!r}")
    return [float(part) for part in parts]


def parse_viz_args():
    custom_parameters = [
        {"name": "--device", "type": str, "default": None, "help": "Sim device override, e.g. cuda:0 or cpu"},
        {"name": "--headless", "action": "store_true", "default": False, "help": "Disable viewer (not supported for depth)"},
        {"name": "--num_envs", "type": int, "default": 1, "help": "Number of envs"},
        {"name": "--env_id", "type": int, "default": 0, "help": "Env index to visualize"},
        {"name": "--env_type", "type": str, "default": "visual", "help": "Env type: visual or test"},
        {"name": "--simple_scene", "action": "store_true", "default": False,
         "help": "Use a simple sim (robot + box) instead of the RL env"},
        {"name": "--no_viewer", "action": "store_true", "default": False,
         "help": "Disable Isaac Gym viewer window in simple scene"},
        {"name": "--robot_fix_base", "action": "store_true", "default": False,
         "help": "Fix robot base link in simple scene"},
        {"name": "--eye_body", "type": str, "default": "head_eye", "help": "Rigid body name for camera attachment"},
        {"name": "--cam_width", "type": int, "default": 320, "help": "Depth camera width"},
        {"name": "--cam_height", "type": int, "default": 240, "help": "Depth camera height"},
        {"name": "--cam_fov", "type": float, "default": 90.0, "help": "Horizontal FOV in degrees"},
        {"name": "--cam_near", "type": float, "default": 0.05, "help": "Near plane"},
        {"name": "--cam_far", "type": float, "default": 5.0, "help": "Far plane"},
        {"name": "--cam_offset", "type": str, "default": "0.03,0,0",
         "help": "Local xyz offset from the eye body, comma-separated"},
        {"name": "--cam_rpy", "type": str, "default": "0,0,0",
         "help": "Local roll/pitch/yaw in degrees, comma-separated"},
        {"name": "--box_size", "type": str, "default": "0.6,0.6,0.6",
         "help": "Box size (x,y,z) in meters"},
        {"name": "--box_offset", "type": str, "default": "1.0,0,0",
         "help": "Box offset (x,y,z) from robot base; z=0 auto-places on ground"},
        {"name": "--box_fixed", "action": "store_true", "default": False,
         "help": "Fix box base link in simple scene"},
        {"name": "--box_density", "type": float, "default": 200.0, "help": "Box density (kg/m^3)"},
        {"name": "--box_log_every", "type": int, "default": 1, "help": "Print box position every N frames"},
        {"name": "--max_steps", "type": int, "default": 1000000, "help": "Max sim steps"},
        {"name": "--save_dir", "type": str, "default": "", "help": "Optional directory to save depth PNGs"},
        {"name": "--save_every", "type": int, "default": 0, "help": "Save every N frames (0 disables)"},
    ]
    args = parse_arguments(
        description="T1 eye depth visualization",
        custom_parameters=custom_parameters,
    )
    if args.simple_scene and args.device is None:
        # Simple scene is for visualization; prefer CPU physics to avoid GPU PhysX instability.
        args.sim_device = "cpu"
        args.sim_device_type = "cpu"
        args.compute_device_id = 0
        args.use_gpu = False
        args.pipeline = "cpu"
        args.use_gpu_pipeline = False
    args.sim_device_id = args.compute_device_id
    if args.sim_device_type == "cuda" and ":" not in args.sim_device:
        args.sim_device = f"{args.sim_device_type}:{args.sim_device_id}"
    args.env_type = args.env_type.lower()
    if args.env_type not in ("visual", "test"):
        raise ValueError(f"Unsupported env type: {args.env_type!r}")
    args.cam_offset = _parse_vec3(args.cam_offset, "--cam_offset")
    args.cam_rpy = _parse_vec3(args.cam_rpy, "--cam_rpy")
    args.box_size = _parse_vec3(args.box_size, "--box_size")
    args.box_offset = _parse_vec3(args.box_offset, "--box_offset")
    return args


def disable_rewards(cfg):
    if not hasattr(cfg, "rewards") or not hasattr(cfg.rewards, "scales"):
        return
    for name in dir(cfg.rewards.scales):
        if name.startswith("_"):
            continue
        value = getattr(cfg.rewards.scales, name)
        if isinstance(value, (int, float)):
            setattr(cfg.rewards.scales, name, 0.0)


def apply_play_cfg(cfg, num_envs):
    cfg.env.num_envs = num_envs
    cfg.env.episode_length_s = 60
    cfg.terrain.num_rows = 5
    cfg.terrain.num_cols = 5
    cfg.terrain.curriculum = False
    cfg.terrain.max_difficulty = True

    cfg.noise.add_noise = False
    cfg.domain_rand.randomize_friction = True
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.push_interval_s = 5
    cfg.domain_rand.max_push_vel_xy = 2.5
    cfg.domain_rand.randomize_base_mass = False
    cfg.domain_rand.randomize_base_com = False
    cfg.domain_rand.action_delay = False

    if hasattr(cfg, "motion"):
        cfg.motion.motion_curriculum = False


def build_env(args):
    ## Should be a parameter
    if args.env_type == "test":
        cfg = T1TestMimicPrivBoxCfg()
        env_cls = T1TestMimicDistillBox
    else:
        cfg = T1MimicPrivBoxCfg()
        env_cls = T1MimicDistillBox
    apply_play_cfg(cfg, args.num_envs)
    cfg.env.record_video = False
    cfg.env.debug_viz = False
    cfg.env.rand_reset = False
    cfg.asset.collapse_fixed_joints = False
    cfg.box.size = args.box_size
    cfg.box.offset = args.box_offset
    cfg.box.density = args.box_density
    cfg.box.fixed_base = args.box_fixed
    disable_rewards(cfg)

    sim_params = parse_sim_params(args, {"sim": class_to_dict(cfg.sim)})
    env = env_cls(
        cfg=cfg,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device=args.sim_device,
        headless=args.headless,
    )
    return env


def create_eye_camera(env, env_id, body_name, args):
    cam_props = gymapi.CameraProperties()
    cam_props.width = args.cam_width
    cam_props.height = args.cam_height
    cam_props.horizontal_fov = args.cam_fov
    cam_props.near_plane = args.cam_near
    cam_props.far_plane = args.cam_far

    env_handle = env.envs[env_id]
    actor_handle = env.actor_handles[env_id]
    body_handle = env.gym.find_actor_rigid_body_handle(env_handle, actor_handle, body_name)
    if body_handle < 0:
        raise ValueError(f"Rigid body '{body_name}' not found in env {env_id}")

    cam_handle = env.gym.create_camera_sensor(env_handle, cam_props)
    local_transform = gymapi.Transform()
    local_transform.p = gymapi.Vec3(*args.cam_offset)
    roll, pitch, yaw = [np.radians(v) for v in args.cam_rpy]
    local_transform.r = gymapi.Quat.from_euler_zyx(yaw, pitch, roll)
    env.gym.attach_camera_to_body(
        cam_handle,
        env_handle,
        body_handle,
        local_transform,
        gymapi.FOLLOW_TRANSFORM,
    )
    return cam_handle


def create_eye_camera_for_actor(gym, env_handle, actor_handle, body_name, args):
    cam_props = gymapi.CameraProperties()
    cam_props.width = args.cam_width
    cam_props.height = args.cam_height
    cam_props.horizontal_fov = args.cam_fov
    cam_props.near_plane = args.cam_near
    cam_props.far_plane = args.cam_far

    body_handle = gym.find_actor_rigid_body_handle(env_handle, actor_handle, body_name)
    if body_handle < 0:
        raise ValueError(f"Rigid body '{body_name}' not found on the actor")

    cam_handle = gym.create_camera_sensor(env_handle, cam_props)
    local_transform = gymapi.Transform()
    local_transform.p = gymapi.Vec3(*args.cam_offset)
    roll, pitch, yaw = [np.radians(v) for v in args.cam_rpy]
    local_transform.r = gymapi.Quat.from_euler_zyx(yaw, pitch, roll)
    gym.attach_camera_to_body(
        cam_handle,
        env_handle,
        body_handle,
        local_transform,
        gymapi.FOLLOW_TRANSFORM,
    )
    return cam_handle


def reshape_depth(depth, height, width):
    depth = np.asarray(depth)
    if depth.ndim == 2:
        if depth.shape == (height, width):
            return depth
        if depth.shape == (width, height):
            return depth.T
    if depth.size == height * width:
        return depth.reshape(height, width)
    raise ValueError(f"Unexpected depth shape: {depth.shape}, expected {height}x{width}")


def reshape_color(color, height, width):
    color = np.asarray(color)
    if color.ndim == 3 and color.shape[2] in (3, 4):
        return color
    if color.ndim == 2:
        if color.shape == (height * width, 4):
            return color.reshape(height, width, 4)
        if color.shape == (height, width * 4):
            return color.reshape(height, width, 4)
        if color.shape == (width, height * 4):
            return color.reshape(width, height, 4).transpose(1, 0, 2)
    if color.ndim == 1 and color.size == height * width * 4:
        return color.reshape(height, width, 4)
    raise ValueError(f"Unexpected color shape: {color.shape}, expected {height}x{width}x4")


def depth_to_color(depth, near, far):
    depth = np.asarray(depth, dtype=np.float32)
    finite = depth[np.isfinite(depth)]
    if finite.size and np.median(finite) < 0:
        # Isaac Gym returns negative depth along camera -Z; flip to positive meters.
        depth = -depth
    depth = np.nan_to_num(depth, nan=far, posinf=far, neginf=far)
    depth = np.clip(depth, near, far)
    denom = max(far - near, 1e-6)
    depth_norm = (depth - near) / denom
    depth_norm = 1.0 - depth_norm
    depth_u8 = (depth_norm * 255).astype(np.uint8)
    return cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)


def _apply_dof_pos_targets(gym, env_handle, actor_handle, dof_pos):
    if dof_pos is None:
        return
    gym.set_actor_dof_position_targets(env_handle, actor_handle, dof_pos)


def _resolve_box_position(base_pos, box_offset, box_size):
    box_pos = np.array(base_pos, dtype=np.float32)
    box_pos[:2] += box_offset[:2]
    if abs(box_offset[2]) < 1e-6:
        box_pos[2] = box_size[2] * 0.5
    else:
        box_pos[2] += box_offset[2]
    return box_pos


def build_simple_scene(args):
    cfg = T1MimicPrivBoxCfg()
    sim_params = parse_sim_params(args, {"sim": class_to_dict(cfg.sim)})

    gym = gymapi.acquire_gym()
    sim = gym.create_sim(args.sim_device_id, args.graphics_device_id, args.physics_engine, sim_params)
    if sim is None:
        raise RuntimeError("Failed to create Isaac Gym sim.")

    plane_params = gymapi.PlaneParams()
    if getattr(sim_params, "up_axis", 1) == 1:
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
    else:
        plane_params.normal = gymapi.Vec3(0.0, 1.0, 0.0)
    plane_params.static_friction = 1.0
    plane_params.dynamic_friction = 1.0
    plane_params.restitution = 0.0
    gym.add_ground(sim, plane_params)

    extent = max(2.0, abs(args.box_offset[0]) + args.box_size[0])
    env_lower = gymapi.Vec3(-extent, -extent, 0.0)
    env_upper = gymapi.Vec3(extent, extent, extent)
    env_handle = gym.create_env(sim, env_lower, env_upper, 1)

    asset_path = cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
    asset_root = os.path.dirname(asset_path)
    asset_file = os.path.basename(asset_path)
    asset_options = gymapi.AssetOptions()
    asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
    asset_options.collapse_fixed_joints = cfg.asset.collapse_fixed_joints
    asset_options.replace_cylinder_with_capsule = cfg.asset.replace_cylinder_with_capsule
    asset_options.flip_visual_attachments = cfg.asset.flip_visual_attachments
    asset_options.fix_base_link = args.robot_fix_base
    asset_options.density = cfg.asset.density
    asset_options.angular_damping = cfg.asset.angular_damping
    asset_options.linear_damping = cfg.asset.linear_damping
    asset_options.max_angular_velocity = cfg.asset.max_angular_velocity
    asset_options.max_linear_velocity = cfg.asset.max_linear_velocity
    asset_options.armature = cfg.asset.armature
    asset_options.thickness = cfg.asset.thickness
    asset_options.disable_gravity = cfg.asset.disable_gravity

    robot_asset = gym.load_asset(sim, asset_root, asset_file, asset_options)
    robot_pose = gymapi.Transform()
    robot_pose.p = gymapi.Vec3(*cfg.init_state.pos)
    robot_pose.r = gymapi.Quat(*cfg.init_state.rot)
    robot_handle = gym.create_actor(env_handle, robot_asset, robot_pose, "robot", 0, cfg.asset.self_collisions, 0)

    dof_names = gym.get_asset_dof_names(robot_asset)
    dof_props = gym.get_actor_dof_properties(env_handle, robot_handle)
    default_dof_pos = None
    if dof_props is not None and len(dof_names) > 0:
        dof_props["driveMode"].fill(gymapi.DOF_MODE_POS)
        default_dof_pos = np.zeros(len(dof_names), dtype=np.float32)
        for i, name in enumerate(dof_names):
            default_dof_pos[i] = cfg.init_state.default_joint_angles.get(name, 0.0)
            if name in cfg.control.stiffness:
                dof_props["stiffness"][i] = cfg.control.stiffness[name]
                dof_props["damping"][i] = cfg.control.damping.get(name, 0.0)
            else:
                for key, value in cfg.control.stiffness.items():
                    if key in name:
                        dof_props["stiffness"][i] = value
                        dof_props["damping"][i] = cfg.control.damping.get(key, 0.0)
                        break
        gym.set_actor_dof_properties(env_handle, robot_handle, dof_props)
        dof_states = gym.get_actor_dof_states(env_handle, robot_handle, gymapi.STATE_NONE)
        dof_states["pos"] = default_dof_pos
        dof_states["vel"].fill(0.0)
        gym.set_actor_dof_states(env_handle, robot_handle, dof_states, gymapi.STATE_ALL)
        gym.set_actor_dof_position_targets(env_handle, robot_handle, default_dof_pos)

    box_asset_options = gymapi.AssetOptions()
    box_asset_options.fix_base_link = args.box_fixed
    box_asset_options.density = args.box_density
    box_asset = gym.create_box(sim, args.box_size[0], args.box_size[1], args.box_size[2], box_asset_options)
    box_pose = gymapi.Transform()
    box_pos = _resolve_box_position(cfg.init_state.pos, args.box_offset, args.box_size)
    box_pose.p = gymapi.Vec3(*box_pos)
    box_handle = gym.create_actor(env_handle, box_asset, box_pose, "box", 0, 0, 0)
    gym.set_rigid_body_color(env_handle, box_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1.0, 0.0, 0.0))

    return {
        "gym": gym,
        "sim": sim,
        "env": env_handle,
        "robot": robot_handle,
        "box": box_handle,
        "dof_pos": default_dof_pos,
    }


def _get_box_position(gym, env_handle, box_handle):
    states = gym.get_actor_rigid_body_states(env_handle, box_handle, gymapi.STATE_POS)
    pose = gymapi.Transform.from_buffer(states["pose"][0])
    return pose.p


def _get_camera_images(gym, sim, env_handle, cam_handle, args):
    depth = gym.get_camera_image(sim, env_handle, cam_handle, gymapi.IMAGE_DEPTH)
    color = gym.get_camera_image(sim, env_handle, cam_handle, gymapi.IMAGE_COLOR)
    depth = reshape_depth(depth, args.cam_height, args.cam_width)
    depth_vis = depth_to_color(depth, args.cam_near, args.cam_far)
    color = reshape_color(color, args.cam_height, args.cam_width)
    if color.shape[2] == 4:
        color = color[..., :3]
    if color.dtype != np.uint8:
        color = np.clip(color, 0, 255).astype(np.uint8)
    rgb_vis = color[..., ::-1]
    return depth_vis, rgb_vis


def main():
    args = parse_viz_args()
    if args.headless:
        raise RuntimeError("Depth visualization needs graphics; run without --headless.")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    window_depth = "t1_eye_depth"
    window_rgb = "t1_eye_rgb"

    try:
        if args.simple_scene:
            scene = build_simple_scene(args)
            gym = scene["gym"]
            sim = scene["sim"]
            env_handle = scene["env"]
            robot_handle = scene["robot"]
            box_handle = scene["box"]
            dof_pos = scene["dof_pos"]
            viewer = None
            if not args.no_viewer:
                viewer = gym.create_viewer(sim, gymapi.CameraProperties())
                if viewer is None:
                    raise RuntimeError("Failed to create Isaac Gym viewer.")
                cam_pos = gymapi.Vec3(2.5, 1.5, 1.5)
                cam_target = gymapi.Vec3(0.0, 0.0, 0.8)
                gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

            cam_handle = create_eye_camera_for_actor(gym, env_handle, robot_handle, args.eye_body, args)
            for step in range(args.max_steps):
                _apply_dof_pos_targets(gym, env_handle, robot_handle, dof_pos)
                gym.simulate(sim)
                gym.fetch_results(sim, True)
                gym.step_graphics(sim)
                gym.render_all_camera_sensors(sim)

                depth_vis, rgb_vis = _get_camera_images(gym, sim, env_handle, cam_handle, args)
                if args.box_log_every > 0 and step % args.box_log_every == 0:
                    box_pos = _get_box_position(gym, env_handle, box_handle)
                    print(
                        f"box_pos step={step} x={box_pos.x:.3f} y={box_pos.y:.3f} z={box_pos.z:.3f}",
                        flush=True,
                    )

                if viewer is not None:
                    if gym.query_viewer_has_closed(viewer):
                        break
                    gym.draw_viewer(viewer, sim, True)
                    gym.sync_frame_time(sim)

                cv2.imshow(window_depth, depth_vis)
                cv2.imshow(window_rgb, rgb_vis)
                if args.save_dir and args.save_every > 0 and step % args.save_every == 0:
                    depth_path = os.path.join(args.save_dir, f"depth_{step:06d}.png")
                    rgb_path = os.path.join(args.save_dir, f"rgb_{step:06d}.png")
                    cv2.imwrite(depth_path, depth_vis)
                    cv2.imwrite(rgb_path, rgb_vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if viewer is not None:
                gym.destroy_viewer(viewer)
            gym.destroy_sim(sim)
        else:
            env = build_env(args)
            env_id = min(max(args.env_id, 0), env.num_envs - 1)
            cam_handle = create_eye_camera(env, env_id, args.eye_body, args)

            actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
            for step in range(args.max_steps):
                env.step(actions)
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                if args.box_log_every > 0 and step % args.box_log_every == 0:
                    if hasattr(env, "box_root_states"):
                        box_pos = env.box_root_states[env_id, 0:3].detach().cpu().tolist()
                        print(
                            f"box_pos step={step} x={box_pos[0]:.3f} y={box_pos[1]:.3f} z={box_pos[2]:.3f}",
                            flush=True,
                        )
                depth_vis, rgb_vis = _get_camera_images(
                    env.gym, env.sim, env.envs[env_id], cam_handle, args
                )

                cv2.imshow(window_depth, depth_vis)
                cv2.imshow(window_rgb, rgb_vis)
                if args.save_dir and args.save_every > 0 and step % args.save_every == 0:
                    depth_path = os.path.join(args.save_dir, f"depth_{step:06d}.png")
                    rgb_path = os.path.join(args.save_dir, f"rgb_{step:06d}.png")
                    cv2.imwrite(depth_path, depth_vis)
                    cv2.imwrite(rgb_path, rgb_vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
