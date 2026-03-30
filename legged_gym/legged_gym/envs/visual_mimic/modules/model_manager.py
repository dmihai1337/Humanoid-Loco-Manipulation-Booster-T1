from __future__ import annotations
import os
import torch
from typing import Optional, Tuple, Dict, Any
from legged_gym import LEGGED_GYM_ROOT_DIR
from rsl_rl.modules import ActorCriticMimic
from rsl_rl.utils.normalizer import Normalizer
import torch.nn as nn
from termcolor import cprint

from termcolor import cprint

# This block is ONLY seen by type checkers, not at runtime
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from legged_gym.envs.configs.visual_mimic.high_level_config import VisualMimicHighLevelBoxCameraCfg

class ModelManager:
    """
    Handles the discovery, instantiation, and loading of pre-trained policies.
    """
    def __init__(self, device: str = 'cuda'):
        self.device = device
        cprint(f"Model Manager initialized for device: {device}","cyan")
        self.log_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs")

    def get_policy_path(self, proj_name: str, exptid: str, checkpoint: int = -1) -> str:
        """
        Automated crawler to find the model path within the logging directory.
        """
        policy_dir = os.path.join(self.log_root, proj_name, exptid)
        
        # If the path doesn't exist, search all project folders for the experiment ID
        if not os.path.isdir(policy_dir):
            candidates = []
            if os.path.isdir(self.log_root):
                for proj in os.listdir(self.log_root):
                    cand = os.path.join(self.log_root, proj, exptid)
                    if os.path.isdir(cand):
                        if any("model" in file for file in os.listdir(cand)):
                            candidates.append(cand)
            
            if len(candidates) == 1:
                policy_dir = candidates[0]
            else:
                raise FileNotFoundError(
                    f"Run '{exptid}' not found at {policy_dir}. "
                    f"Found {len(candidates)} candidates for this ID."
                )

        # Resolve checkpoint (Latest vs Specific)
        if checkpoint == -1:
            models = [f for f in os.listdir(policy_dir) if "model" in f and f.endswith(".pt")]
            if not models:
                raise FileNotFoundError(f"No .pt models found in: {policy_dir}")
            models.sort(key=lambda m: "{0:0>15}".format(m))
            model_file = models[-1]
        else:
            model_file = f"model_{checkpoint}.pt"
            
        cprint(f"Found model_file with {model_file}","yellow")
        return os.path.join(policy_dir, model_file)
        
    def load_frozen_student(self, cfg: VisualMimicHighLevelBoxCameraCfg, train_cfg) -> Tuple[nn.Module, Optional[Normalizer]]:
        """
        Instantiates the ActorCriticMimic model, loads weights, and prints dimensions using termcolor.
        """
        # 1. Resolve Path
        path = getattr(cfg.frozen_student, "model_path", None)
        if not path:
            path = self.get_policy_path(
                proj_name=cfg.frozen_student.proj_name,
                exptid=cfg.frozen_student.experiment_name,
                checkpoint=cfg.frozen_student.checkpoint
            )
        else:
            path = path.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        # 2. Define and Print Model Dimensions
        dims = {
            "Observations": cfg.env.low_level_num_observations,
            "Privileged Obs": cfg.env.low_level_num_privileged_observations,
            "Mimic Obs": cfg.env.low_level_num_mimic_obs,
            "Actions": cfg.env.low_level_num_actions,
        }

        cprint("\n--- Frozen Student Model Dimensions ---", "cyan", attrs=["bold"])
        for key, val in dims.items():
            print(f"{key:20}: {val}")

        # Get the correct policy config for the frozen student
        policy_kwargs = self._get_frozen_student_policy_config(cfg.frozen_student.proj_name, train_cfg)
        policy_kwargs["name"] = "frozen_student"
        policy_kwargs["tanh_encoder_output"] = False # TODO: should be parameterizable

        model = ActorCriticMimic(
            num_observations=dims["Observations"],
            num_critic_observations=dims["Privileged Obs"],
            num_motion_observations=dims["Mimic Obs"],
            num_motion_steps=1,
            num_actions=dims["Actions"],
            **policy_kwargs,
        ).to(self.device)

        # 3. Load State Dict
        if not os.path.exists(path):
            cprint(f"Error: Model file not found at {path}", "red", attrs=["bold"])
            raise FileNotFoundError(f"Model file not found: {path}")
            
        checkpoint_data = torch.load(path, map_location=self.device)
        model.load_state_dict(checkpoint_data["model_state_dict"])

        # Normalizer diagnostics: checkpoint may or may not store a Normalizer object.
        has_norm_key = "normalizer" in checkpoint_data
        cprint(
            f"[FrozenNormStatus] cfg.env.normalize_obs={bool(cfg.env.normalize_obs)} "
            f"checkpoint_has_normalizer_key={has_norm_key}",
            "cyan",
        )

        # 4. Print Parameters in Yellow
        cprint("\n--- Model Parameter Summary ---", "yellow", attrs=["bold"])
        total_params = 0
        for name, param in model.named_parameters():
            param_count = param.numel()
            total_params += param_count
            # Using cprint for each layer line
            layer_info = f"Layer: {name:40} | Shape: {str(list(param.shape)):25} | Params: {param_count}"
            cprint(layer_info, "yellow")
        
        cprint(f"Total Parameters: {total_params:,}", "cyan")

        # 5. Load Normalizer
        normalizer = None
        if has_norm_key:
            ckpt_norm = checkpoint_data["normalizer"]
            if isinstance(ckpt_norm, Normalizer):
                cprint(
                    f"[FrozenNormStatus] checkpoint_normalizer_type=Normalizer shape={tuple(ckpt_norm.get_shape())}",
                    "cyan",
                )
            else:
                cprint(
                    f"[FrozenNormStatus] checkpoint_normalizer_type={type(ckpt_norm)} (not rsl_rl Normalizer)",
                    "yellow",
                )

        if cfg.env.normalize_obs:
            if has_norm_key and isinstance(checkpoint_data["normalizer"], Normalizer):
                normalizer = checkpoint_data["normalizer"]
                normalizer.to(self.device)
                cprint("✔ Normalizer loaded and moved to device (will be applied to frozen obs)", "green")
            elif has_norm_key:
                cprint(
                    "⚠ cfg.env.normalize_obs=True but checkpoint normalizer is not a rsl_rl Normalizer; normalization will be skipped.",
                    "yellow",
                    attrs=["bold"],
                )
            else:
                cprint(
                    "⚠ cfg.env.normalize_obs=True but checkpoint has no 'normalizer' key; normalization will be skipped.",
                    "yellow",
                    attrs=["bold"],
                )
        else:
            if has_norm_key:
                cprint(
                    "ℹ cfg.env.normalize_obs=False; checkpoint normalizer (if any) will not be used.",
                    "yellow",
                )

        # 6. Freeze
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        
        cprint("✔ Model successfully frozen and set to eval mode.\n", "green", attrs=["bold"])
            
        return model, normalizer

    def _get_frozen_student_policy_config(self, proj_name: str, fallback_train_cfg) -> dict:
        """
        Get the correct policy configuration for the frozen student based on project name.
        """
        cprint(f"\n[DEBUG] Received proj_name: '{proj_name}'", "magenta", attrs=["bold"])

        # Map project names to their configurations
        if proj_name == "t1_stu_rl":
            cprint(f"✓ Using frozen student config from: {proj_name}", "green", attrs=["bold"])
            # Configuration for t1_stu_rl (T1VisualMimicStuRLCfgDAgger)
            from legged_gym.envs.configs.algorithm.ppo_default_configs import DefaultPPODaggerCfg
            frozen_cfg = DefaultPPODaggerCfg()
            frozen_cfg.post_init()
            policy_kwargs = self._class_to_dict(frozen_cfg.policy)
            cprint(f"  motion_latent_dim: {policy_kwargs.get('motion_latent_dim', 'N/A')}", "cyan")
            cprint(f"  actor_hidden_dims: {policy_kwargs.get('actor_hidden_dims', 'N/A')}", "cyan")
            cprint(f"  critic_hidden_dims: {policy_kwargs.get('critic_hidden_dims', 'N/A')}\n", "cyan")
        else:
            # Fallback to the current train_cfg
            cprint(f"⚠ Warning: Unknown proj_name '{proj_name}', using fallback config", "yellow", attrs=["bold"])
            policy_kwargs = self._class_to_dict(fallback_train_cfg.policy)
            cprint(f"  motion_latent_dim: {policy_kwargs.get('motion_latent_dim', 'N/A')}", "cyan")
            cprint(f"  actor_hidden_dims: {policy_kwargs.get('actor_hidden_dims', 'N/A')}\n", "cyan")

        return policy_kwargs

    @staticmethod
    def _class_to_dict(obj):
        """Convert a config object to dict, handling both instance and class attributes."""
        if not hasattr(obj, "__dict__"):
            return obj

        result = {}
        # Get instance attributes
        for k, v in obj.__dict__.items():
            if not k.startswith("__"):
                result[k] = v

        # Also get class attributes (for config classes with type annotations)
        for k in dir(obj):
            if not k.startswith("__") and k not in result:
                try:
                    v = getattr(obj, k)
                    # Only include basic types and lists/tuples, not methods
                    if not callable(v) and not isinstance(v, type):
                        result[k] = v
                except:
                    pass

        return result
