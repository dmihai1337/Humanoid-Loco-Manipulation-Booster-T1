# Original License and Copyright found at:
#   - TWIST/LICENSE
#   - TWIST/legged_gym/LICENSE
# This file was modified during the project SMLR at TU Munich.
# SMLR, TU Munich
# Simon Schmidt, Mengxuan Gu, Mihai-Andrei Dancu, Haoliang Huang (2026)

import os
import sys
import copy
from datetime import datetime

# try:
#     import isaacgym
# except ImportError:
#     import isaac_mock  # This 'fakes' the library for all following imports
from legged_gym.envs import *
from legged_gym.gym_utils import get_args, task_registry
from legged_gym.gym_utils.yaml_parser import load_env_cfg, verify_config,save_config_to_yaml
from legged_gym.gym_utils.hydra_utils import get_hydra_config,config_registry
from legged_gym.gym_utils.helpers import get_args, update_cfg_from_args, class_to_dict, get_load_path, set_seed, parse_sim_params
from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

import wandb
from termcolor import cprint
import yaml

def make_inference_train_cfg(train_cfg):
    """Create a play-time copy of train config with teacher-free runner settings."""
    play_cfg = copy.deepcopy(train_cfg)
    runner = getattr(play_cfg, "runner", None)
    if runner is None:
        return play_cfg

    if getattr(runner, "runner_class_name", None) == "OnPolicyDaggerRunner":
        runner.runner_class_name = "OnPolicyRunnerMimic"
    if getattr(runner, "algorithm_class_name", None) == "DaggerPPO":
        runner.algorithm_class_name = "PPO"
    return play_cfg

def train(args):
    
    level = "high_level" if args.level == "hl" else "low_level"
    log_pth = os.path.join(LEGGED_GYM_ROOT_DIR,"logs",level,args.robot,args.scenario,args.role,args.exptid)

    try:
        os.makedirs(log_pth)
    except:
        pass
    
    if args.debug:
        mode = "disabled"
        args.rows = 10
        args.cols = 5
        args.num_envs = 2
        args.headless = True
    else:
        args.headless = True
        mode = "online"
    
    if args.no_wandb:
        mode = "disabled"
        
    robot_type = args.robot
    
    wandb_project = f"{robot_type}_mimic"
    wandb_entity = os.getenv("WANDB_ENTITY") or None
    logs_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs")
    os.makedirs(logs_root, exist_ok=True)
    os.environ.setdefault("WANDB_DIR", logs_root)
    print(f"[W&B] project={wandb_project} entity={wandb_entity} mode={mode}")
    wandb.init(project=wandb_project, entity=wandb_entity, name=args.exptid, mode=mode, dir=logs_root)

    if robot_type == "g1":
        wandb.save(LEGGED_GYM_ENVS_DIR + "/g1/g1_mimic_distill_config.py", policy="now")
    elif "t1" in robot_type and args.level == "ll":
        wandb.save(LEGGED_GYM_ENVS_DIR + "/booster_t1/t1_visual_mimic_distill_config.py", policy="now")

    env_cfg, train_cfg,reg = task_registry.get_cfgs(
            robot=args.robot,
            role=args.role,
            level=args.level,
            scenario=args.scenario
        )
        
    # 2. Get the specific task class
    task_class = task_registry.get_task_class(
        robot=args.robot,
        role=args.role,
        level=args.level,
        scenario=args.scenario
    )

    print(f"Running Task: {args.robot} | {args.role} | {args.level} | {args.scenario}")

    env_cfg, _ = update_cfg_from_args(env_cfg, train_cfg, args)
    # Only override graphics device when explicitly requested.
    # Defaulting to 0 can cause Isaac Gym viewer/context segfaults when sim runs on another GPU (e.g. --device cuda:1).
    if "--graphics_device_id" in sys.argv:
        env_cfg.graphics_device_id = args.graphics_device_id

    # Enable camera visualization in debug mode
    if args.debug and hasattr(env_cfg.env, 'enable_camera_viz'):
        env_cfg.env.enable_camera_viz = True

    set_seed(env_cfg.seed)
    # parse sim params (convert to dict first)
    sim_params = {"sim": class_to_dict(env_cfg.sim)}
    sim_params = parse_sim_params(args, sim_params)

    # 3. Save configurations to YAML.
    # Keep train_cfg in-memory unchanged for training; export a play-time cfg so
    # inference does not require manual YAML edits.
    train_cfg_for_play = make_inference_train_cfg(train_cfg)
    save_config_to_yaml(env_cfg,log_pth,"env_cfg.yaml")
    save_config_to_yaml(train_cfg_for_play,log_pth,"train_cfg.yaml")
    save_config_to_yaml(train_cfg,log_pth,"train_cfg_train.yaml")
    with open(os.path.join(log_pth,"registration_config.yaml"), "w") as file:
        yaml.dump(reg, file, default_flow_style=False, sort_keys=False)
    cprint(f"All configurations saved to log directory.","light_magenta")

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
        
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        robot=args.robot,
        role=args.role,
        level=args.level,
        scenario=args.scenario,
        args=args,
        train_cfg=train_cfg,
        log_root=log_pth  # Pass your custom log path here
    )
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == "__main__":
    args = get_args()
    train(args)
