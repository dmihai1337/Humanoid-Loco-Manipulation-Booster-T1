#!/usr/bin/env python3
"""
自动测试motion dataset中的每个动作，检测是否稳定（不摔倒）
对于每个motion，运行10秒，记录是否成功完成
将成功的motion写入新的yaml文件，权重设为100
"""

import os
import yaml

import faulthandler
from tqdm import tqdm
from termcolor import cprint

from legged_gym.envs import *
from legged_gym.gym_utils import get_args, task_registry
import torch


def _bool_tensor_item(val):
    if isinstance(val, torch.Tensor):
        return bool(val.item())
    return bool(val)


def infer_termination_flags(env, motion_idx):
    """Infer termination reasons from env state (humanoid/legged_gym style)."""
    flags = {}

    # motion end / timeout
    motion_len = env._motion_lib.get_motion_length(motion_idx)
    curr_time = env.episode_length_buf[0] * env.dt
    motion_end = _bool_tensor_item(curr_time >= motion_len)
    flags["motion_end"] = motion_end

    if hasattr(env, "time_out_buf"):
        time_out = _bool_tensor_item(env.time_out_buf[0])
    else:
        time_out = _bool_tensor_item(env.episode_length_buf[0] > env.max_episode_length)
    flags["time_out"] = time_out

    # contact termination
    contact_term = False
    if hasattr(env, "contact_forces") and hasattr(env, "termination_contact_indices"):
        if env.termination_contact_indices.numel() > 0:
            contact_term = torch.any(
                torch.norm(env.contact_forces[:, env.termination_contact_indices, :], dim=-1) > 1.0, dim=1
            )
            contact_term = _bool_tensor_item(contact_term[0])
    flags["contact"] = contact_term

    # height / roll / pitch termination
    height_cut = False
    if hasattr(env, "root_states"):
        if hasattr(env, "_ref_root_pos") and hasattr(env, "cfg") and hasattr(env.cfg, "rewards") and hasattr(env.cfg.rewards, "root_height_diff_threshold"):
            height_cut = torch.abs(env.root_states[:, 2] - env._ref_root_pos[:, 2]) > env.cfg.rewards.root_height_diff_threshold
            height_cut = _bool_tensor_item(height_cut[0])
        elif hasattr(env, "cfg") and hasattr(env.cfg, "rewards") and hasattr(env.cfg.rewards, "termination_height"):
            height_cut = env.root_states[:, 2] < env.cfg.rewards.termination_height
            height_cut = _bool_tensor_item(height_cut[0])
    flags["height"] = height_cut

    roll_cut = pitch_cut = False
    if hasattr(env, "roll") and hasattr(env, "pitch") and hasattr(env, "cfg") and hasattr(env.cfg, "rewards"):
        if hasattr(env.cfg.rewards, "termination_roll"):
            roll_cut = torch.abs(env.roll) > env.cfg.rewards.termination_roll
            roll_cut = _bool_tensor_item(roll_cut[0])
        if hasattr(env.cfg.rewards, "termination_pitch"):
            pitch_cut = torch.abs(env.pitch) > env.cfg.rewards.termination_pitch
            pitch_cut = _bool_tensor_item(pitch_cut[0])
    flags["roll"] = roll_cut
    flags["pitch"] = pitch_cut

    # velocity termination (used by humanoid_mimic)
    vel_too_large = False
    if hasattr(env, "root_states"):
        vel_too_large = torch.norm(env.root_states[:, 7:10], dim=-1) > 5.0
        vel_too_large = _bool_tensor_item(vel_too_large[0])
    flags["vel"] = vel_too_large

    # pose termination (humanoid_mimic)
    pose_fail = False
    if hasattr(env, "_pose_termination") and env._pose_termination:
        try:
            from legged_gym.envs.base.humanoid_char import convert_to_local_root_body_pos
            body_pos = env.rigid_body_states[:, env._key_body_ids, 0:3] - env.rigid_body_states[:, 0:1, 0:3]
            tar_body_pos = env._ref_body_pos[:, env._key_body_ids] - env._ref_root_pos[:, None, :]
            if not env.global_obs:
                body_pos = convert_to_local_root_body_pos(env.root_states[:, 3:7], body_pos)
                tar_body_pos = convert_to_local_root_body_pos(env._ref_root_rot, tar_body_pos)
            body_pos_diff = tar_body_pos - body_pos
            body_pos_dist = torch.sum(body_pos_diff * body_pos_diff, dim=-1)
            body_pos_dist = torch.max(body_pos_dist, dim=-1)[0]
            pose_fail = body_pos_dist > env._pose_termination_dist ** 2
            if hasattr(env, "_track_root") and env._track_root:
                root_pos_diff = env._ref_root_pos - env.root_states[:, 0:3]
                root_pos_dist = torch.sum(root_pos_diff * root_pos_diff, dim=-1)
                root_pos_fail = root_pos_dist > env._root_tracking_termination_dist ** 2
                pose_fail |= root_pos_fail
            pose_fail = _bool_tensor_item(pose_fail[0])
        except Exception:
            pose_fail = False
    flags["pose"] = pose_fail

    return flags


def install_termination_hook(env):
    """Hook env.check_termination to capture pre-reset termination flags."""
    if hasattr(env, "_termination_hook_installed"):
        return

    original_check_termination = env.check_termination

    def wrapped_check_termination():
        original_check_termination()
        # If custom check_termination already stored flags, don't overwrite them.
        if getattr(env, "_last_termination_flags", None) is not None:
            return
        try:
            motion_id = int(env._motion_ids[0].item()) if hasattr(env, "_motion_ids") else 0
            flags = infer_termination_flags(env, motion_id)
            env._last_termination_flags = flags
            env._last_termination_motion_id = motion_id
            env._last_termination_time = float(env.episode_length_buf[0].item() * env.dt)
        except Exception:
            env._last_termination_flags = None

    env.check_termination = wrapped_check_termination
    env._termination_hook_installed = True


def install_fall_only_termination(env):
    """Override termination to only use fall/contact (plus time_out/motion_end)."""
    if hasattr(env, "_fall_only_termination_installed"):
        return

    def fall_only_check_termination():
        contact_term = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        if hasattr(env, "contact_forces") and hasattr(env, "termination_contact_indices"):
            if env.termination_contact_indices.numel() > 0:
                contact_term = torch.any(
                    torch.norm(env.contact_forces[:, env.termination_contact_indices, :], dim=-1) > 1.0, dim=1
                )

        motion_end = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        if hasattr(env, "_motion_lib") and hasattr(env, "_motion_ids"):
            motion_lens = env._motion_lib.get_motion_length(env._motion_ids)
            motion_end = env.episode_length_buf * env.dt >= motion_lens

        time_out = env.episode_length_buf > env.max_episode_length
        if env.viewer is None:
            time_out |= motion_end
        env.time_out_buf = time_out

        env.reset_buf = contact_term | env.time_out_buf
        first_step = env.episode_length_buf == 0
        env.reset_buf[first_step] = 0

        try:
            env._last_termination_flags = {
                "motion_end": _bool_tensor_item(motion_end[0]),
                "time_out": _bool_tensor_item(env.time_out_buf[0]),
                "contact": _bool_tensor_item(contact_term[0]),
            }
        except Exception:
            env._last_termination_flags = None

    env.check_termination = fall_only_check_termination
    env._fall_only_termination_installed = True


def load_yaml_config(yaml_path):
    """加载yaml配置文件"""
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_yaml_config(config, yaml_path):
    """保存yaml配置文件"""
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    cprint(f"Saved checked motions to: {yaml_path}", "green")


def get_load_path(root, checkpoint=-1):
    """获取模型路径"""
    if checkpoint == -1:
        models = [file for file in os.listdir(root) if 'model_' in file and '.pt' in file]
        if not models:
            raise FileNotFoundError(f"No model found in {root}")
        models.sort(key=lambda m: int(m.split("_")[-1].split(".")[0]))
        model = models[-1]
    else:
        model = f"model_{checkpoint}.pt"
    return os.path.join(root, model)


def test_single_motion(env, policy, normalizer, motion_idx):
    """
    测试单个motion是否稳定
    
    Args:
        env: 环境
        policy: 策略网络
        normalizer: 归一化器
        motion_idx: motion在数据集中的索引
    
    Returns:
        bool: True表示成功完成，False表示摔倒
    """
    # 获取这个motion的实际长度
    motion_length = env._motion_lib.get_motion_length(motion_idx)
    test_steps = int(motion_length / env.dt) + 10  # 多跑几步以确保能到达motion结束
    
    # 先重置环境
    env.reset()
    
    # 重置后立即设置motion_id（重要：reset可能会重新采样motion）
    env_ids = torch.tensor([0], device=env.device, dtype=torch.long)
    motion_ids = torch.tensor([motion_idx], device=env.device, dtype=torch.long)
    env._reset_ref_motion(env_ids, motion_ids)  # 使用环境的方法来正确设置motion
    
    obs = env.get_observations()
    
    success = True
    termination_reason = "unknown"
    debug_info = []
    
    for step in range(test_steps):
        # 获取动作
        if normalizer is not None:
            normalized_obs = normalizer.normalize(obs.detach())
        else:
            normalized_obs = obs.detach()
        
        actions = policy(normalized_obs, hist_encoding=True)
        
        # 执行动作
        obs, _, rews, dones, infos = env.step(actions.detach())
        
        # Debug: 记录关键信息
        current_time = env.episode_length_buf[0] * env.dt
        reset_buf_val = env.reset_buf[0].item()
        done_val = dones[0].item()
        has_timeout_info = 'time_outs' in infos
        timeout_val = infos['time_outs'][0].item() if has_timeout_info else None
        
        # 每50步或最后几步记录一次
        if step % 50 == 0 or step >= test_steps - 5 or done_val:
            debug_info.append(f"  step={step:3d} time={current_time:.2f}s done={done_val} reset_buf={reset_buf_val} timeout={timeout_val}")
        
        # 使用env状态推断终止原因，避免infos缺失导致误判
        if dones[0].item():
            flags = getattr(env, "_last_termination_flags", None)
            if flags is None:
                flags = infer_termination_flags(env, motion_idx)
            debug_info.append("  termination_flags=" + ", ".join([f"{k}={v}" for k, v in flags.items()]))
            if flags["time_out"] or flags["motion_end"]:
                success = True
                termination_reason = "motion_end" if flags["motion_end"] else "time_out"
            else:
                success = False
                reasons = [k for k, v in flags.items() if v and k not in ("time_out", "motion_end")]
                termination_reason = "failed (" + ", ".join(reasons) + ")" if reasons else "failed (unknown)"
            break
    
    # 如果循环正常结束（没有提前done），说明完成了整个motion
    if not any('done=True' in line for line in debug_info):
        if current_time >= motion_length - env.dt:
            success = True
            termination_reason = "motion_end (no done)"
        else:
            success = False
            termination_reason = "completed without done signal"
    
    return success, termination_reason, debug_info


def main():
    faulthandler.enable()
    
    # 使用与play.py相同的get_args方式
    args = get_args()
    
    # 设置默认值（如果命令行没有提供）
    if not hasattr(args, 'task') or args.task == 'h1_mimic':
        args.task = 't1_priv_mimic'
    if not hasattr(args, 'exptid') or not args.exptid:
        args.exptid = '0128_twist_teacher'
    if args.checkpoint == -1:
        args.checkpoint = 10000
    
    # 设置路径（注意：相对于scripts目录）
    log_pth = "../../logs/{}/".format(args.task) + args.exptid
    
    # 默认配置文件路径
    input_yaml = '../../motion_data_configs/twist_dataset_t1_walking.yaml'
    output_yaml = '../../motion_data_configs/twist_dataset_t1_walking_checked.yaml'
    test_duration = 10.0
    
    cprint(f"Task: {args.task}", "cyan")
    cprint(f"Experiment ID: {args.exptid}", "cyan")
    cprint(f"Checkpoint: {args.checkpoint}", "cyan")
    cprint(f"Loading model from: {log_pth}", "cyan")
    
    # 加载环境配置
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    
    # 配置环境用于测试
    env_cfg.env.num_envs = 1  # 每次测试一个
    env_cfg.env.episode_length_s = test_duration + 2  # 稍长一点
    env_cfg.terrain.num_rows = 6
    env_cfg.terrain.num_cols = 6
    env_cfg.terrain.curriculum = False
    # Use infinite plane to avoid falling off terrain edges
    env_cfg.terrain.mesh_type = 'plane'
    
    # 关闭噪声和随机化
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.domain_rand_general = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.action_delay = False
    env_cfg.domain_rand.push_end_effector = False
    
    # 重要：设置motion文件，确保env使用我们要测试的yaml
    if hasattr(env_cfg, "motion"):
        env_cfg.motion.motion_curriculum = False
        # 将input_yaml设置为env的motion_file（使用绝对路径）
        from legged_gym import LEGGED_GYM_ROOT_DIR
        env_cfg.motion.motion_file = f"{LEGGED_GYM_ROOT_DIR}/motion_data_configs/twist_dataset_t1_walking.yaml"
        cprint(f"Using motion file: {env_cfg.motion.motion_file}", "yellow")
    
    env_cfg.env.rand_reset = False
    env_cfg.env.normalize_obs = True
    env_cfg.env.record_video = False
    if hasattr(env_cfg, "rewards") and hasattr(env_cfg.rewards, "termination_height"):
        env_cfg.rewards.termination_height = 0.1
    
    # 创建环境
    cprint("Creating environment...", "cyan")
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()
    install_fall_only_termination(env)
    install_termination_hook(env)
    
    # 加载策略
    cprint("Loading policy...", "cyan")
    train_cfg.runner.resume = True
    ppo_runner, train_cfg, log_pth = task_registry.make_alg_runner(
        log_root=log_pth, 
        env=env, 
        name=args.task, 
        args=args, 
        train_cfg=train_cfg, 
        return_log_dir=True
    )
    
    policy = ppo_runner.get_inference_policy(device=env.device)
    
    # 获取normalizer
    if_normalize = env_cfg.env.normalize_obs
    cprint(f"if_normalize: {if_normalize}", "green")
    
    try:
        normalizer = ppo_runner.get_normalizer(device=env.device)
        cprint("Normalizer loaded", "green")
    except:
        cprint("No normalizer found, using raw observations", "yellow")
        normalizer = None
    
    # 从环境的motion_lib获取motion总数，而不是从yaml文件
    num_motions = env._motion_lib.num_motions()
    cprint(f"Total motions in motion_lib: {num_motions}", "cyan")
    
    # 加载输入yaml仅用于获取motion信息（文件名等）
    cprint(f"Loading motion config from: {input_yaml}", "cyan")
    input_config = load_yaml_config(input_yaml)
    
    # 验证数量是否匹配
    if len(input_config['motions']) != num_motions:
        cprint(f"WARNING: yaml has {len(input_config['motions'])} motions but motion_lib has {num_motions}!", "red")
        cprint("This may cause index mismatch issues!", "red")
    
    # 计算测试步数（这只是参考值，实际每个motion会用自己的长度）
    test_steps = int(test_duration / env.dt)
    cprint(f"Reference test duration: {test_duration}s = {test_steps} steps (dt={env.dt})", "cyan")
    cprint(f"Note: Each motion will be tested for its actual duration", "yellow")
    
    # 测试每个motion
    successful_motions = []
    failed_motions = []
    
    cprint("\nStarting motion stability tests...\n", "cyan", attrs=['bold'])
    
    for motion_idx in tqdm(range(num_motions), desc="Testing motions"):
        motion_info = input_config['motions'][motion_idx]
        motion_file = motion_info['file']
        
        # 测试这个motion
        try:
            success, reason, debug_info = test_single_motion(env, policy, normalizer, motion_idx)
            
            if success:
                successful_motions.append(motion_info)
                status = "✓ PASS"
            else:
                failed_motions.append(motion_info)
                status = "✗ FAIL"
            
            # 打印结果（包含motion时长和终止原因）
            motion_len = env._motion_lib.get_motion_length(motion_idx)
            tqdm.write(f"{status:8} [{motion_idx+1:4}/{num_motions}] {motion_file} ({motion_len:.2f}s) - {reason}")
            
            # 如果失败，打印debug信息（只打印前几个失败的）
            if not success and len(failed_motions) <= 3:
                tqdm.write("  Debug trace:")
                for line in debug_info[-10:]:  # 只打印最后10行
                    tqdm.write(line)
            
        except Exception as e:
            tqdm.write(f"ERROR   [{motion_idx+1:4}/{num_motions}] {motion_file}: {str(e)}")
            failed_motions.append(motion_info)
    
    # 创建输出配置
    output_config = {
        'root_path': input_config['root_path'],
        'motions': []
    }
    
    # 将成功的motion加入，权重设为100
    for motion in successful_motions:
        output_motion = {
            'file': motion['file'],
            'weight': 100.0,
            'description': motion.get('description', 'walking motion')
        }
        output_config['motions'].append(output_motion)
    
    # 保存输出yaml
    save_yaml_config(output_config, output_yaml)
    
    # 打印统计信息
    cprint("\n" + "="*60, "cyan")
    cprint("TESTING SUMMARY", "cyan", attrs=['bold'])
    cprint("="*60, "cyan")
    cprint(f"Total motions tested:  {num_motions}", "white")
    cprint(f"Successful motions:    {len(successful_motions)} ({len(successful_motions)/num_motions*100:.1f}%)", "green")
    cprint(f"Failed motions:        {len(failed_motions)} ({len(failed_motions)/num_motions*100:.1f}%)", "red")
    cprint("="*60, "cyan")
    cprint(f"\nChecked motions saved to: {output_yaml}", "green", attrs=['bold'])
    
    # 可选：保存失败的motion列表用于调试
    if failed_motions:
        failed_log_path = output_yaml.replace('.yaml', '_failed.txt')
        with open(failed_log_path, 'w') as f:
            f.write(f"Failed motions ({len(failed_motions)}):\n")
            f.write("="*60 + "\n")
            for motion in failed_motions:
                f.write(f"{motion['file']}\n")
        cprint(f"Failed motions list saved to: {failed_log_path}", "yellow")


if __name__ == '__main__':
    main()
