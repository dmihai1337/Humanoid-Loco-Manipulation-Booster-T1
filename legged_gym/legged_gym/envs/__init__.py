# Original License and Copyright found at:
#   - TWIST/LICENSE
#   - TWIST/legged_gym/LICENSE
# This file was modified during the project SMLR at TU Munich.
# SMLR, TU Munich, Simon Schmidt (2026)

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

# Environments
from .visual_mimic import VisualMimicBase, VisualMimicHighLevelBoxCamera

# Environment Configs
from .configs.visual_mimic import VisualMimicLowLevelCfg
from legged_gym.envs.configs.visual_mimic import (
    VisualMimicHighLevelBoxCameraCfg
)

# Algorithm Configs
from legged_gym.envs.configs.algorithm import (
    DefaultPPODaggerCfg,
    DefaultRobotCfgPPO,
)

from legged_gym.gym_utils.task_registry import task_registry

# ======================= LOW LEVEL ENVIRONMENT REGISTRATIONS =======================
# G1 Private Mimic (Teacher)
task_registry.register(
    robot="g1", 
    role="teacher", 
    level="ll", 
    scenario="base", 
    task_class=VisualMimicBase, 
    env_cls=VisualMimicLowLevelCfg, 
    train_cls=DefaultRobotCfgPPO,
    hydra_env_config_name="tasks/low_level/visual_mimic_g1_priv",
    hydra_train_config_name="tasks_ppo/ppo_low_level_priv",
)

# G1 Student RL
task_registry.register(
    robot="g1", 
    role="student", 
    level="ll", 
    scenario="base", 
    task_class=VisualMimicBase, 
    env_cls=VisualMimicLowLevelCfg, 
    train_cls=DefaultPPODaggerCfg,
    hydra_env_config_name="tasks/low_level/visual_mimic_g1_stu",
    hydra_train_config_name="tasks_ppo/ppo_low_level_stu",
    teacher_train_cls=DefaultRobotCfgPPO,
    hydra_teacher_train_config_name="tasks_ppo/ppo_low_level_priv",
)

# T1 Visual Private Mimic (Teacher)
task_registry.register(
    robot="t1", 
    role="teacher", 
    level="ll", 
    scenario="base", 
    task_class=VisualMimicBase, 
    env_cls=VisualMimicLowLevelCfg, 
    train_cls=DefaultRobotCfgPPO,
    hydra_env_config_name="tasks/low_level/visual_mimic_t1_priv",
    hydra_train_config_name="tasks_ppo/ppo_low_level_priv",
)

# T1 Visual Student RL
task_registry.register(
    robot="t1", 
    role="student", 
    level="ll", 
    scenario="base", 
    task_class=VisualMimicBase, 
    env_cls=VisualMimicLowLevelCfg, 
    train_cls=DefaultPPODaggerCfg,
    hydra_env_config_name="tasks/low_level/visual_mimic_t1_stu",
    hydra_train_config_name="tasks_ppo/ppo_low_level_stu",
    teacher_train_cls=DefaultRobotCfgPPO,
    hydra_teacher_train_config_name="tasks_ppo/ppo_low_level_priv",
)

# ======================= HIGH LEVEL ENVIRONMENT REGISTRATIONS =======================
# ======================= T1 REGISTRATIONS =======================

# Box Scenario
task_registry.register(robot="t1_11kp", 
                        role="teacher", 
                        level="hl", 
                        scenario="box", 
                        task_class=VisualMimicHighLevelBoxCamera, 
                        env_cls=VisualMimicHighLevelBoxCameraCfg, 
                        train_cls=DefaultRobotCfgPPO,
                        hydra_env_config_name="tasks/high_level/visual_mimic_t1_priv_box_camera_11k",
                        hydra_train_config_name="tasks_ppo/ppo_high_level_generic_11k",
                        )

# Box 9KP Scenario
task_registry.register(robot="t1_9kp", 
                        role="teacher", 
                        level="hl", 
                        scenario="box", 
                        task_class=VisualMimicHighLevelBoxCamera, 
                        env_cls=VisualMimicHighLevelBoxCameraCfg, 
                        train_cls=DefaultRobotCfgPPO,
                        hydra_env_config_name="tasks/high_level/visual_mimic_t1_priv_box_camera_9k",
                        hydra_train_config_name="tasks_ppo/ppo_high_level_generic_9k",
                        )

task_registry.register(robot="t1_11kp", 
                        role="student", 
                        level="hl",
                        scenario="box", 
                        task_class=VisualMimicHighLevelBoxCamera, 
                        env_cls=VisualMimicHighLevelBoxCameraCfg, 
                        train_cls=DefaultPPODaggerCfg,
                        hydra_env_config_name="tasks/high_level/visual_mimic_t1_stu_box_camera_11k",
                        hydra_train_config_name="tasks_ppo/ppo_high_level_student_11k",
                        teacher_train_cls=DefaultRobotCfgPPO,
                        hydra_teacher_train_config_name="tasks_ppo/ppo_high_level_generic_11k",
                        )

task_registry.register(robot="t1_9kp", 
                        role="student", 
                        level="hl", 
                        scenario="box", 
                        task_class=VisualMimicHighLevelBoxCamera, 
                        env_cls=VisualMimicHighLevelBoxCameraCfg, 
                        train_cls=DefaultPPODaggerCfg,
                        hydra_env_config_name="tasks/high_level/visual_mimic_t1_stu_box_camera_9k",
                        hydra_train_config_name="tasks_ppo/ppo_high_level_student_9k",
                        teacher_train_cls=DefaultRobotCfgPPO,
                        hydra_teacher_train_config_name="tasks_ppo/ppo_high_level_generic_9k",
                        )

# ======================= G1 REGISTRATIONS =======================

# Box Scenario
task_registry.register(robot="g1",
                        role="teacher",
                        level="ll",
                        scenario="box", 
                        task_class=VisualMimicHighLevelBoxCamera,
                        env_cls=VisualMimicHighLevelBoxCameraCfg,
                        train_cls=DefaultRobotCfgPPO,
                        hydra_env_config_name="tasks/high_level/visual_mimic_g1_priv_box_camera",
                        hydra_train_config_name="tasks_ppo/ppo_high_level_generic_9k",
                       )

task_registry.register(robot="g1",
                        role="student",
                        level="ll",
                        scenario="box",
                        task_class=VisualMimicHighLevelBoxCamera,
                        env_cls=VisualMimicHighLevelBoxCameraCfg,
                        train_cls=DefaultPPODaggerCfg,
                        hydra_env_config_name="tasks/high_level/visual_mimic_g1_stu_box_camera_9k",
                        hydra_train_config_name="tasks_ppo/ppo_high_level_stu",
                        teacher_train_cls=DefaultRobotCfgPPO,
                        hydra_teacher_train_config_name="tasks_ppo/ppo_high_level_generic_9k",
                       )
