# Original License and Copyright found at:
#   - TWIST/LICENSE
#   - TWIST/legged_gym/LICENSE
# This file was modified during the project SMLR at TU Munich.
# SMLR, TU Munich
# Simon Schmidt, Mengxuan Gu, Mihai-Andrei Dancu, Haoliang Huang (2026)

import os
import sys
import copy
import json
import yaml

from legged_gym.envs import *
from legged_gym.gym_utils import get_args, task_registry
from legged_gym.gym_utils.helpers import update_cfg_from_args, class_to_dict, set_seed, parse_sim_params
import torch
import faulthandler
from tqdm import tqdm
from termcolor import cprint
from legged_gym import LEGGED_GYM_ROOT_DIR

def get_load_path(root, load_run=-1, checkpoint=-1, model_name_include="jit"):
    if checkpoint==-1:
        models = [file for file in os.listdir(root) if model_name_include in file]
        models.sort(key=lambda m: '{0:0>15}'.format(m))
        model = models[-1]
        checkpoint = model.split("_")[-1].split(".")[0]
    return model, checkpoint

def set_play_cfg(env_cfg, args):
    env_cfg.env.num_envs = 2 if args.num_envs is None else args.num_envs
    env_cfg.env.episode_length_s = 60
    # env_cfg.commands.resampling_time = 60
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.max_difficulty = True
    
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = True
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.push_interval_s = 5
    env_cfg.domain_rand.max_push_vel_xy = 2.5
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.action_delay = False
    
    if hasattr(env_cfg, "motion"):
        env_cfg.motion.motion_curriculum = False

def get_config_classes(log_dir):
    """
    Reads registration_config.yaml and returns the environment and 
    training configuration class types.
    """
    config_path = os.path.join(log_dir, "registration_config.yaml")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Could not find config at {config_path}")

    with open(config_path, 'r') as f:
        # unsafe_load is required to resolve !!python/name tags
        config_data = yaml.unsafe_load(f)

    env_cfg_type = config_data.get('env_cfg_class')
    train_cfg_type = config_data.get('train_cfg_class')
    task_class = config_data.get('task_class')
    return task_class,env_cfg_type, train_cfg_type

def load_cfg(log_folder,file_name):
    """Safely loads a yaml file."""
    file_path = os.path.join(log_folder,file_name)
    with open(file_path, 'r') as stream:
        try:
            return yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(f"Error loading {file_path}: {exc}")
            return None

def play(args):
    faulthandler.enable()
    log_pth = os.path.join(LEGGED_GYM_ROOT_DIR,"logs",args.log_path)

    task_class,env_cls, train_cls = get_config_classes(log_pth)

    # Initialize the configurations
    env_cfg_dir = load_cfg(log_pth,"env_cfg.yaml")
    train_cfg_dir = load_cfg(log_pth,"train_cfg.yaml")

    env_cfg = env_cls(**env_cfg_dir)
    train_cfg = train_cls(**train_cfg_dir)
    cprint("Loading training and environment configuration from log path: {log_path}","cyan")
    print(f"Environment configuration class: {env_cls}")
    print(f"Training configuration class: {train_cls}")

    set_play_cfg(env_cfg, args)
    env_cfg, _ = update_cfg_from_args(env_cfg, None, args)
    # Only override graphics device when explicitly requested.
    # Defaulting to 0 can cause Isaac Gym viewer/context segfaults when sim runs on another GPU (e.g. --device cuda:1).
    if "--graphics_device_id" in sys.argv:
        env_cfg.graphics_device_id = args.graphics_device_id

    env_cfg.env.record_video = args.record_video
    env_cfg.env.rand_reset = False
    if getattr(args, "record_camera", False) and hasattr(env_cfg, "visual"):
        env_cfg.visual.enabled = True

    if_normalize = env_cfg.env.normalize_obs
    cprint(f"if_normalize: {if_normalize}", "green")

    if env_cfg.env.record_video:
        env_cfg.env.episode_length_s = 10

    # Special handling for box_visual tasks that require frozen_policy_model
    sim_params = {"sim": class_to_dict(env_cfg.sim)}
    sim_params = parse_sim_params(args, sim_params)

    # High-level tasks (box_visual) need a frozen low-level policy
    if args.level == "hl":
        from legged_gym.envs.visual_mimic.modules.model_manager import ModelManager
        model_manager = ModelManager(args.device)
        frozen_policy_model = model_manager.load_frozen_student(env_cfg, train_cfg)
        env = task_class(cfg=env_cfg,
                            sim_params=sim_params,
                            physics_engine=args.physics_engine,
                            sim_device=args.sim_device,
                            headless=args.headless,
                            frozen_policy_model=frozen_policy_model) # pass frozen policy model as kwargs?
    else:
        env = task_class(cfg=env_cfg,
                            sim_params=sim_params,
                            physics_engine=args.physics_engine,
                            sim_device=args.sim_device,
                            headless=args.headless,
                        )

    obs = env.get_observations()

    # load policy
    train_cfg.runner.resume = True
    # Not working currently
    ppo_runner, train_cfg, log_pth = task_registry.make_alg_runner_play(log_root = log_pth, env=env, args=args, train_cfg=train_cfg, return_log_dir=True)


    # 1. Setup Policy and Normalization (Pre-loop)
    if args.use_jit:
        path = os.path.join(log_pth, "traced")
        model_name, _ = get_load_path(root=path, checkpoint=args.checkpoint)
        jit_path = os.path.join(path, model_name)
        print(f"Loading JIT policy: {jit_path}")
        policy_jit = torch.jit.load(jit_path, map_location=env.device)
        get_action = lambda o: policy_jit(o.detach())
    else:
        policy = ppo_runner.get_inference_policy(device=env.device)
        normalizer = None
        if if_normalize:
            try:
                normalizer = ppo_runner.get_normalizer(device=env.device)
            except:
                print("No normalizer found")
        
        # Define a unified action function with normalization logic baked in
        def get_action(o):
            input_obs = normalizer.normalize(o.detach()) if normalizer else o.detach()
            return policy(input_obs, hist_encoding=True)

    # 2. Setup Recording & Paths
    run_name = os.path.basename(os.path.normpath(log_pth))
    logs_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs")
    video_dir = os.path.join(logs_root, "videos_retarget", run_name)
    log_dir = os.path.join(logs_root, "env_logs", run_name)
    dict_name = os.path.join(log_dir, f"{args.proj_name}-{args.exptid}.json")
    recording_any = args.record_video or args.record_log

    traj_length = 2 * int(env.max_episode_length) if recording_any else 100 * int(env.max_episode_length)

    mp4_writers = []
    camera_writers = []
    camera_viz = None

    if args.record_video:
        import imageio
        os.makedirs(video_dir, exist_ok=True)
        env.enable_viewer_sync = True
        
        # Initialize Main Video Writers
        for i in range(env.num_envs):
            video_path = os.path.join(video_dir, f"{args.proj_name}-{args.exptid}.mp4")
            mp4_writers.append(imageio.get_writer(video_path, fps=int(1/env.dt)))

        # Initialize Camera Video Writers (if applicable)
        if getattr(args, "record_camera", False) and getattr(env, "visual_module", None):
            from legged_gym.envs.visual_mimic.modules.camera_visualizer import CameraVisualizer
            camera_viz = CameraVisualizer(enable=False)
            for i in range(env.num_envs):
                c_v_path = os.path.join(video_dir, f"{args.proj_name}-{args.exptid}_camera.mp4")
                camera_writers.append(imageio.get_writer(c_v_path, fps=int(1/env.dt)))

    if args.record_log:
        os.makedirs(log_dir, exist_ok=True)

    # 3. The Main Loop
    logs_dict = []
    interrupted = False
    camera_frame_size = None
    try:
        for i in tqdm(range(traj_length)):
            actions = get_action(obs)
            obs, _, rews, dones, infos = env.step(actions.detach())

            # Visualization Logic
            if args.record_video:
                main_imgs = env.render_record(mode='rgb_array')

                camera_frames = []
                if camera_viz:
                    with torch.no_grad():
                        depth, rgb = env.visual_module._get_camera_images()

                        def extract_features(encoder, data, use_flag):
                            if use_flag and encoder is not None:
                                method = getattr(encoder, "get_patch_features", None)
                                if method:
                                    return method(data)
                            return None

                        v_mod = env.visual_module
                        depth_features = extract_features(v_mod.depth_encoder, depth, getattr(v_mod, "_use_depth", False))
                        rgb_features   = extract_features(v_mod.rgb_encoder, rgb, getattr(v_mod, "_use_rgb", False))

                    for i in range(env.num_envs):
                        frame = camera_viz.render_frame(
                            rgb=rgb,
                            depth=depth,
                            rgb_features=rgb_features,
                            depth_features=depth_features,
                            env_id=i,
                            debug=False,
                        )
                        if frame is not None:
                            frame_rgb = frame[:, :, ::-1].copy()
                            camera_frames.append(frame_rgb)
                            if camera_frame_size is None:
                                camera_frame_size = frame_rgb.shape[:2]
                        else:
                            camera_frames.append(None)

            # Messy, should be edited
            if args.record_video and main_imgs is not None:
                import numpy as np
                import cv2
                for i in range(env.num_envs):
                    main_frame = main_imgs[i]
                    if main_frame.shape[2] == 4:
                        main_frame = main_frame[:, :, :3]

                    cam_frame = camera_frames[i] if camera_frames else None
                    if cam_frame is not None:
                        # Resize camera frame to half the width of main frame
                        target_w = main_frame.shape[1] // 2  # Half width
                        target_h = max(1, int(cam_frame.shape[0] * target_w / cam_frame.shape[1]))
                        cam_frame = cv2.resize(cam_frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                        
                        # Center the camera frame horizontally
                        padding = (main_frame.shape[1] - target_w) // 2
                        cam_frame_centered = np.zeros((target_h, main_frame.shape[1], 3), dtype=cam_frame.dtype)
                        cam_frame_centered[:, padding:padding+target_w, :] = cam_frame
                        
                        combined = np.vstack([cam_frame_centered, main_frame])
                        mp4_writers[i].append_data(combined)
                        continue
                    mp4_writers[i].append_data(main_frame)

            if camera_writers and camera_frames is not None:
                for i in range(env.num_envs):
                    cam_frame = camera_frames[i]
                    if cam_frame is not None:
                        camera_writers[i].append_data(cam_frame)
                        
            if args.record_log:
                log_dict = env.get_episode_log()
                logs_dict.append(log_dict)
            # Interaction
            if env.button_pressed:
                print(f"env_id: {env.lookat_id:<{5}}")
    except KeyboardInterrupt:
        interrupted = True
        cprint("Interrupted by user. Finalizing video files...", "yellow")
    finally:
        if args.record_video:
            for mp4_writer in mp4_writers:
                mp4_writer.close()
        if camera_writers:
            for camera_writer in camera_writers:
                camera_writer.close()
        if interrupted:
            cprint("Video writers closed. Partial videos saved.", "green")
    
    if args.record_log:
        with open(dict_name, 'w') as f:
            json.dump(logs_dict, f)
    

if __name__ == '__main__':
    args = get_args()
    play(args)
