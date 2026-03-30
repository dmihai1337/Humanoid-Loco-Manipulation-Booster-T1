import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from termcolor import cprint

sys.path.append("../../../rsl_rl")

from rsl_rl.modules.actor_critic_mimic import Actor, get_activation


class HardwareRefNN(nn.Module):
    def __init__(
        self,
        num_obs,
        num_motion_observations,
        num_prop,
        num_actions,
        actor_hidden_dims=None,
        activation="silu",
        layer_norm=True,
        motion_latent_dim=128,
    ):
        super().__init__()

        if actor_hidden_dims is None:
            actor_hidden_dims = [512, 512, 256, 128]

        self.num_prop = num_prop
        self.num_actions = num_actions
        self.num_obs = num_obs
        self.normalizer = None

        self.actor = Actor(
            num_observations=num_obs,
            num_motion_observations=num_motion_observations,
            num_motion_steps=1,
            motion_latent_dim=motion_latent_dim,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            activation=get_activation(activation),
            layer_norm=layer_norm,
            tanh_encoder_output=False,
        )

    def load_normalizer(self, normalizer):
        self.normalizer = normalizer

    def forward(self, obs):
        assert obs.shape[1] == self.num_obs, f"Expected {self.num_obs} but got {obs.shape[1]}"
        obs = self.normalizer.normalize(obs)
        return self.actor(obs)


def get_load_path(root, checkpoint=-1, model_name_include="model"):
    if not os.path.isdir(root):
        model_name_cand = os.path.basename(root)
        model_parent = os.path.dirname(root)
        model_names = os.listdir(model_parent)
        model_names = [name for name in model_names if os.path.isdir(os.path.join(model_parent, name))]
        for name in model_names:
            if len(name) >= 6 and name[:6] == model_name_cand:
                root = os.path.join(model_parent, name)

    if checkpoint == -1:
        models = [file for file in os.listdir(root) if model_name_include in file]
        models.sort(key=lambda m: f"{m:0>15}")
        model = models[-1]
        stem = Path(model).stem
        try:
            checkpoint = int(stem.split("_")[-1])
        except ValueError:
            checkpoint = -1
    else:
        model = f"model_{checkpoint}.pt"

    return os.path.join(root, model), checkpoint


def resolve_checkpoint_path(args):
    if args.model_path:
        checkpoint_path = Path(args.model_path).expanduser().resolve()
        run_dir = checkpoint_path.parent
        return checkpoint_path, run_dir, checkpoint_path.stem

    load_root = Path("../../logs") / args.proj_name / args.exptid
    load_path, checkpoint = get_load_path(root=str(load_root), checkpoint=args.checkpoint)
    checkpoint_path = Path(load_path).resolve()
    run_dir = checkpoint_path.parent
    save_stem = f"{args.exptid}-{checkpoint}"
    return checkpoint_path, run_dir, save_stem


def resolve_env_cfg_path(args, run_dir: Path):
    if args.env_cfg_path:
        return Path(args.env_cfg_path).expanduser().resolve()
    return run_dir / "env_cfg.yaml"


def load_env_dimensions(env_cfg_path: Path):
    if not env_cfg_path.exists():
        raise FileNotFoundError(f"env_cfg.yaml not found: {env_cfg_path}")

    with open(env_cfg_path, "r", encoding="utf-8") as f:
        env_cfg = yaml.safe_load(f)

    env = env_cfg["env"]
    dims = {
        "num_observations": int(env["num_observations"]),
        "n_mimic_obs": int(env["n_mimic_obs"]),
        "n_proprio": int(env["n_proprio"]),
        "num_actions": int(env["num_actions"]),
    }
    return dims


def export_jit(args):
    checkpoint_path, run_dir, save_stem = resolve_checkpoint_path(args)
    env_cfg_path = resolve_env_cfg_path(args, run_dir)
    dims = load_env_dimensions(env_cfg_path)

    device = torch.device("cpu")
    policy = HardwareRefNN(
        num_obs=dims["num_observations"],
        num_motion_observations=dims["n_mimic_obs"],
        num_prop=dims["n_proprio"],
        num_actions=dims["num_actions"],
    ).to(device)

    cprint(f"Loading checkpoint: {checkpoint_path}", "green")
    cprint(f"Using env cfg:      {env_cfg_path}", "green")
    cprint(
        "Dims: "
        f"obs={dims['num_observations']} mimic={dims['n_mimic_obs']} "
        f"proprio={dims['n_proprio']} actions={dims['num_actions']}",
        "green",
    )

    ac_state_dict = torch.load(checkpoint_path, map_location=device)
    policy.load_state_dict(ac_state_dict["model_state_dict"], strict=False)
    policy.load_normalizer(ac_state_dict["normalizer"])

    traced_dir = run_dir / "traced"
    traced_dir.mkdir(exist_ok=True)

    policy.eval()
    with torch.no_grad():
        obs_input = torch.ones(2, dims["num_observations"], device=device)
        traced_policy = torch.jit.trace(policy, obs_input, check_trace=False)
        save_path = traced_dir / f"{save_stem}-jit.pt"
        traced_policy.save(str(save_path))

    cprint(f"Saved traced_actor at {save_path}", "green")
    cprint(f"Robot: {args.robot}", "green")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proj_name", type=str, default="low_level/t1/base/student")
    parser.add_argument("--exptid", type=str)
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--robot", type=str, default="t1")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--env_cfg_path", type=str, default="")

    args = parser.parse_args()
    export_jit(args)
