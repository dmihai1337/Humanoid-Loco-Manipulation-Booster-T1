# Original License and Copyright found at:
#   - TWIST/LICENSE
#   - TWIST/legged_gym/LICENSE
# This file was modified during the project SMLR at TU Munich.
# SMLR, TU Munich
# Simon Schmidt, Mengxuan Gu, Mihai-Andrei Dancu, Haoliang Huang (2026)

from copy import deepcopy
import os
from datetime import datetime
from typing import Tuple,TYPE_CHECKING,Union,Any
import torch
import numpy as np

from rsl_rl.env import VecEnv
from rsl_rl.runners import *

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from .helpers import get_args, update_cfg_from_args, class_to_dict, get_load_path, set_seed, parse_sim_params

from legged_gym.envs.configs.env.legged_robot_config import LeggedRobotCfg
from legged_gym.envs.configs.algorithm.ppo_default_configs import DefaultRobotCfgPPO
from hydra import compose, initialize_config_dir, initialize
from omegaconf import OmegaConf
from .hydra_utils import get_hydra_config
from copy import deepcopy
from termcolor import cprint

class TaskRegistry():
    def __init__(self):
        self.registrations = {}

    def register(self, 
                 robot: str, 
                 role: str, 
                 level: str, 
                 scenario: str, 
                 task_class, 
                 env_cls, 
                 train_cls, 
                 teacher_train_cls = None,
                 hydra_env_config_name: Union[str,None] = None, 
                 hydra_train_config_name: Union[str,None] = None,
                 hydra_teacher_train_config_name: Union[str,None] = None,
        ):
        """
        Args:
            robot: 'g1' or 't1'
            role: 'teacher' (was priv) or 'student' (was stu)
            level: 'll' (low-level) or 'hl' (high-level)
            scenario: 'base', 'box', 'visual', 'box_visual', etc.
        """
        key = (robot.lower(), role.lower(), level.lower(), scenario.lower())
        self.registrations[key] = {
            "task_class": task_class,
            "env_cfg_class": env_cls,
            "train_cfg_class": train_cls,
            "teacher_train_cfg_class": teacher_train_cls,
            "hydra_env_config_name": hydra_env_config_name,
            "hydra_train_config_name": hydra_train_config_name,
            "hydra_teacher_train_config_name": hydra_teacher_train_config_name
        }

    def get_cfgs(self, robot, role, level, scenario):
        key = (robot.lower(), role.lower(), level.lower(), scenario.lower())
        if key not in self.registrations:
            raise ValueError(f"No task registered for: {key}")
        
        reg = self.registrations[key]

        env_kwargs = {}
        train_kwargs = {}
        teacher_train_kwargs = {}

        # CHECK FOR HYDRA OVERRIDES
        if reg["hydra_env_config_name"]:
            env_kwargs = get_hydra_config(reg["hydra_env_config_name"])
        if reg["hydra_train_config_name"]:
            train_kwargs = get_hydra_config(reg["hydra_train_config_name"])
        if reg["hydra_teacher_train_config_name"]:
            teacher_train_kwargs = get_hydra_config(reg["hydra_teacher_train_config_name"])

        if hasattr(train_kwargs, "env"):
            env_spacing = env_kwargs.get("env", {}).get("env_spacing", None)
            if env_spacing is not None:
                train_kwargs = deepcopy(train_kwargs)
                train_kwargs.setdefault("env", {})
                train_kwargs["env"].setdefault("env_spacing", env_spacing)

        env_cfg = reg["env_cfg_class"](**env_kwargs)
        train_cfg = reg["train_cfg_class"](**train_kwargs)
        if reg["teacher_train_cfg_class"]:
            teacher_train_cfg = reg["teacher_train_cfg_class"](**teacher_train_kwargs)
            train_cfg.teachercfg = teacher_train_cfg
            cprint(f"Adding teacher class {type(teacher_train_cfg).__name__} to student train configuration.","light_magenta")
            
        # copy seed
        env_cfg.seed = train_cfg.seed

        return env_cfg, train_cfg,reg,

    def get_task_class(self, robot, role, level, scenario):
        key = (robot.lower(), role.lower(), level.lower(), scenario.lower())
        return self.registrations[key]["task_class"]
    
    def make_env(self, robot: str, role: str, args=None, env_cfg=None) -> Tuple[VecEnv, LeggedRobotCfg]:
        """ Creates an environment either from a registered namme or from the provided config file.

        Args:
            name (string): Name of a registered env.
            args (Args, optional): Isaac Gym comand line arguments. If None get_args() will be called. Defaults to None.
            env_cfg (Dict, optional): Environment config file used to override the registered config. Defaults to None.

        Raises:
            ValueError: Error if no registered env corresponds to 'name' 

        Returns:
            isaacgym.VecTaskPython: The created environment
            Dict: the corresponding config file
        """
        # 1. Get the registered components
        key = (robot.lower(), role.lower())
        if key not in self.registrations:
            raise ValueError(f"No task registered for Robot: {robot}, Role: {role}")
        task_class = self.registrations[key]["task_class"]
        # if no args passed get command line arguments
        if args is None:
            args = get_args()
        # 2. Get Config (if not provided externally)
        if env_cfg is None:
            env_cfg, _ = self.get_cfgs(robot, role)
        # override cfg from args (if specified)
        env_cfg, _ = update_cfg_from_args(env_cfg, None, args)
        set_seed(env_cfg.seed)
        # parse sim params (convert to dict first)
        sim_params = {"sim": class_to_dict(env_cfg.sim)}
        sim_params = parse_sim_params(args, sim_params)
        env = task_class(   cfg=env_cfg,
                            sim_params=sim_params,
                            physics_engine=args.physics_engine,
                            sim_device=args.sim_device,
                            headless=args.headless)
        return env, env_cfg

    # def create_runner(runner_class,env,train_cfg,log_dir,init_wandb,device,**kwargs):
    #     runner = runner_class(env, 
    #         train_cfg, 
    #         log_dir, 
    #         init_wandb=init_wandb,
    #         device=device,
    #         **kwargs
    #     )
    #     #save resume path before creating a new log_dir
    #     resume = train_cfg.runner.resume

    #     if resume:
    #         # load previously trained model
    #         resume_path = get_load_path(log_dir, 
    #                                     load_run=train_cfg.runner.load_run, 
    #                                     checkpoint=train_cfg.runner.checkpoint)
    #         print(f"Resuming from: {resume_path}")
    #         runner.load(resume_path)

    #     return runner

    def make_alg_runner(self, env, robot: str, role: str, level: str, scenario: str, 
                        args=None, train_cfg=None, init_wandb=True, log_root="default", **kwargs):
        """ Creates the training algorithm runner using structured keys.

        Args:
            env (isaacgym.VecTaskPython): The environment to train (TODO: remove from within the algorithm)
            name (string, optional): Name of a registered env. If None, the config file will be used instead. Defaults to None.
            args (Args, optional): Isaac Gym comand line arguments. If None get_args() will be called. Defaults to None.
            train_cfg (Dict, optional): Training config file. If None 'name' will be used to get the config file. Defaults to None.
            log_root (str, optional): Logging directory for Tensorboard. Set to 'None' to avoid logging (at test time for example). 
                                      Logs will be saved in <log_root>/<date_time>_<run_name>. Defaults to "default"=<path_to_LEGGED_GYM>/logs/<experiment_name>.

        Raises:
            ValueError: Error if neither 'name' or 'train_cfg' are provided
            Warning: If both 'name' or 'train_cfg' are provided 'name' is ignored

        Returns:
            PPO: The created algorithm
            Dict: the corresponding config file
        """
        # if no args passed get command line arguments
        if args is None:
            args = get_args()
        # if config files are passed use them, otherwise load from the name
        if train_cfg is None:
            # Load from registry using the 4-part key
            _, train_cfg = self.get_cfgs(robot, role, level, scenario, args=args)
        
        # Final override from CLI args (handled inside update_cfg_from_args)
        _, train_cfg = update_cfg_from_args(None, train_cfg, args)
        
        if log_root == "default":
            log_root = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', args.proj_name)
            # Create a unique timestamped folder for this specific run
            log_dir = os.path.join(log_root, datetime.now().strftime('%b%d_%H-%M-%S') + '_' + args.exptid)
        elif log_root is None:
            log_dir = None
        else:
            log_dir = log_root

        # 3. Instantiate the Runner
        train_cfg_dict = class_to_dict(train_cfg)
        print("Train config dictionary loaded!")
        print(f"Configuration includes: {train_cfg_dict}")
        runner_class = eval(train_cfg.runner.runner_class_name)
        runner = runner_class(env, 
                                train_cfg_dict, 
                                log_dir, 
                                init_wandb=init_wandb,
                                device=args.rl_device, **kwargs)
        #save resume path before creating a new log_dir
        resume = train_cfg.runner.resume
        if args.resumeid:
            log_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", args.proj_name, args.resumeid)
            resume = True

        if resume:
            # load previously trained model
            resume_path = get_load_path(log_root, 
                                        load_run=train_cfg.runner.load_run, 
                                        checkpoint=train_cfg.runner.checkpoint)
            print(f"Resuming from: {resume_path}")
            runner.load(resume_path)

        if "return_log_dir" in kwargs:
            return runner, train_cfg, log_dir
        else:    
            return runner, train_cfg


    # Dirty Copy Code
    def make_alg_runner_play(self, env, args=None, train_cfg=None, init_wandb=True, log_root="default", **kwargs):
        """ Creates the training algorithm runner using structured keys.

        Args:
            env (isaacgym.VecTaskPython): The environment to train (TODO: remove from within the algorithm)
            name (string, optional): Name of a registered env. If None, the config file will be used instead. Defaults to None.
            args (Args, optional): Isaac Gym comand line arguments. If None get_args() will be called. Defaults to None.
            train_cfg (Dict, optional): Training config file. If None 'name' will be used to get the config file. Defaults to None.
            log_root (str, optional): Logging directory for Tensorboard. Set to 'None' to avoid logging (at test time for example). 
                                      Logs will be saved in <log_root>/<date_time>_<run_name>. Defaults to "default"=<path_to_LEGGED_GYM>/logs/<experiment_name>.

        Raises:
            ValueError: Error if neither 'name' or 'train_cfg' are provided
            Warning: If both 'name' or 'train_cfg' are provided 'name' is ignored

        Returns:
            PPO: The created algorithm
            Dict: the corresponding config file
        """
        if log_root == "default":
            log_root = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', args.proj_name)
            # Create a unique timestamped folder for this specific run
            log_dir = os.path.join(log_root, datetime.now().strftime('%b%d_%H-%M-%S') + '_' + args.exptid)
        elif log_root is None:
            log_dir = None
        else:
            log_dir = log_root

        # 3. Instantiate the Runner
        train_cfg_dict = class_to_dict(train_cfg)
        print("Train config dictionary loaded!")
        print(f"Configuration includes: {train_cfg_dict}")
        runner_class = eval(train_cfg.runner.runner_class_name)
        runner = runner_class(env, 
                                train_cfg_dict, 
                                log_dir, 
                                init_wandb=init_wandb,
                                device=args.rl_device, **kwargs)
        #save resume path before creating a new log_dir
        resume = train_cfg.runner.resume
        if args.resumeid:
            log_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", args.proj_name, args.resumeid)
            resume = True

        if resume:
            # load previously trained model
            resume_path = get_load_path(log_root, 
                                        load_run=train_cfg.runner.load_run, 
                                        checkpoint=train_cfg.runner.checkpoint)
            print(f"Resuming from: {resume_path}")
            runner.load(resume_path)

        if "return_log_dir" in kwargs:
            return runner, train_cfg, log_dir
        else:    
            return runner, train_cfg

# make global task registry
task_registry = TaskRegistry()
