from __future__ import annotations
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_from_euler_xyz

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.humanoid_char import convert_to_local_root_body_pos
from legged_gym.gym_utils.helpers import class_to_dict
from rsl_rl.modules import ActorCriticMimic
from rsl_rl.utils.normalizer import Normalizer

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from legged_gym.envs.configs.visual_mimic.high_level_config import T1MimicPrivBoxVisualCfg
    from legged_gym.envs.booster_t1.t1_visual_mimic_hl_box_camera import T1MimicDistillBoxVisual

from termcolor import cprint

class SimpleCNNEncoder(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class SimpleViTEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int = 8,
        num_layers: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 256,
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return x


class SimpleDINOv2Encoder(nn.Module):
    """DINOv2 ViT-S/14 encoder from Hugging Face.

    Loads pretrained DINOv2-small model and aggregates patch tokens
    with a small Conv2d head before output.
    """

    def __init__(self, in_channels: int, embed_dim: int, shared_backbone: Optional[nn.Module] = None):
        super().__init__()
        try:
            from transformers import Dinov2Model
            if shared_backbone is None:
                cprint("Loading DINOv2-small from Hugging Face...", "cyan")
                # Load pretrained DINOv2-small (ViT-S/14)
                self.dinov2 = Dinov2Model.from_pretrained("facebook/dinov2-small")
                self._shared_backbone = False
            else:
                self.dinov2 = shared_backbone
                self._shared_backbone = True
                cprint("Using shared DINOv2-small backbone", "cyan")
            self.actual_embed_dim = self.dinov2.config.hidden_size  # 384 for small

            # If embed_dim doesn't match, add a projection layer
            if embed_dim != self.actual_embed_dim:
                cprint(f"Adding projection layer: {self.actual_embed_dim} -> {embed_dim}", "yellow")
                self.projection = nn.Linear(self.actual_embed_dim, embed_dim)
            else:
                self.projection = None

            # Patch-token aggregation head:
            # [B, 36, 384] -> [B, 384, 6, 6]
            # -> Conv(384->128,1) + GN + ReLU
            # -> Conv(128->64,3,pad=1) + GN + ReLU
            # -> Flatten -> Linear(2304->384)
            self.patch_grid_size = 6
            self.patch_token_head = nn.Sequential(
                nn.Conv2d(self.actual_embed_dim, 128, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=8, num_channels=128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=8, num_channels=64),
                nn.ReLU(inplace=True),
            )
            self.patch_token_fc = nn.Linear(64 * self.patch_grid_size * self.patch_grid_size, self.actual_embed_dim)

            # Handle different input channels (depth=1, rgb=3)
            if in_channels != 3:
                # Add a conv layer to convert 1-channel depth to 3-channel
                self.channel_adapter = nn.Conv2d(in_channels, 3, kernel_size=1)
                cprint(f"Added channel adapter: {in_channels} -> 3 channels", "yellow")
            else:
                self.channel_adapter = None

            cprint(f"✓ DINOv2-small loaded. Output dim: {self.actual_embed_dim}", "green")

        except ImportError:
            cprint("ERROR: transformers library not found. Install with: pip install transformers", "red")
            raise
        except Exception as e:
            cprint(f"ERROR loading DINOv2: {e}", "red")
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (N, C, H, W) where C is 1 (depth) or 3 (rgb)

        Returns:
            Visual embedding from patch-token aggregation (N, embed_dim)
        """
        # Adapt channels if needed (depth: 1 -> 3)
        if self.channel_adapter is not None:
            x = self.channel_adapter(x)

        # DINOv2 expects (N, 3, H, W) with values in [0, 1]
        # Our input is already normalized to [0, 1] by the depth_camera_module

        # Forward through DINOv2
        outputs = self.dinov2(pixel_values=x, return_dict=True)

        # Use patch tokens (exclude CLS): (B, num_patches, C)
        patch_tokens = outputs.last_hidden_state[:, 1:]
        num_patches = patch_tokens.shape[1]
        patch_grid = int(num_patches ** 0.5)
        if patch_grid * patch_grid != num_patches:
            raise ValueError(f"Patch token count {num_patches} is not a square grid")

        # [B, 36, 384] -> [B, 384, 6, 6]
        patch_map = patch_tokens.transpose(1, 2).contiguous().reshape(
            patch_tokens.shape[0], self.actual_embed_dim, patch_grid, patch_grid
        )
        if patch_grid != self.patch_grid_size:
            patch_map = F.interpolate(
                patch_map,
                size=(self.patch_grid_size, self.patch_grid_size),
                mode="bilinear",
                align_corners=False,
            )

        patch_features = self.patch_token_head(patch_map)
        visual_emb = self.patch_token_fc(patch_features.flatten(start_dim=1))

        # Apply projection if needed
        if self.projection is not None:
            visual_emb = self.projection(visual_emb)

        return visual_emb

    def get_patch_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get spatial patch features for visualization.

        Args:
            x: Input tensor (N, C, H, W)

        Returns:
            Patch features as spatial map (N, H_patch, W_patch, embed_dim)
        """
        # Adapt channels if needed
        if self.channel_adapter is not None:
            x = self.channel_adapter(x)

        # Forward through DINOv2
        outputs = self.dinov2(pixel_values=x, return_dict=True)

        # Get patch tokens (exclude CLS token)
        patch_tokens = outputs.last_hidden_state[:, 1:]  # (N, num_patches, 384)

        # Calculate patch grid size (for 84x84 image with patch_size=14: 6x6)
        num_patches = patch_tokens.shape[1]
        patch_size = int(num_patches ** 0.5)

        # Reshape to spatial grid
        B = patch_tokens.shape[0]
        spatial_features = patch_tokens.reshape(B, patch_size, patch_size, -1)

        return spatial_features

import weakref

class VisualModule:
    def __init__(self,env: T1MimicDistillBoxVisual, cfg: T1MimicPrivBoxVisualCfg):
        self.cfg = cfg
        self.num_envs = cfg.env.num_envs
        self._visual_cfg = self.cfg.visual
        self._visual_cached = None
        self._vision_cam_handles = []
        self._vision_depth_tensors = []
        self._vision_rgb_tensors = []

        self._env_ref = weakref.ref(env)
        
    def configure(self):
        self.device = self.env.device

    @property
    def env(self):
        """Access the environment safely."""
        env = self._env_ref()
        if env is None:
            raise ReferenceError("The Environment has been deleted!")
        return env

    def _reset_buffers_extra(self, env_ids):
        self._visual_cached = None

    def _init_visual_modules(self):
        cprint("\n[_init_visual_modules] Starting initialization...", "cyan", attrs=["bold"])
        self._visual_embed_dim = self._visual_cfg.embed_dim
        self._use_depth = self._visual_cfg.use_depth
        self._use_rgb = self._visual_cfg.use_rgb
        cprint(f"  use_depth: {self._use_depth}, use_rgb: {self._use_rgb}", "cyan")

        encoder_type = self._visual_cfg.encoder_type
        cprint(f"  encoder_type: {encoder_type}", "cyan")

        if encoder_type == "cnn":
            encoder_cls = SimpleCNNEncoder
        elif encoder_type == "vit":
            encoder_cls = SimpleViTEncoder
        elif encoder_type == "dinov2":
            encoder_cls = SimpleDINOv2Encoder
        else:
            raise ValueError(f"Unknown visual encoder type: {encoder_type}")

        shared_backbone = None
        encoder_kwargs = {}
        if encoder_type == "dinov2" and self._use_depth and self._use_rgb:
            from transformers import Dinov2Model
            cprint("Loading shared DINOv2-small backbone for depth+rgb...", "cyan")
            shared_backbone = Dinov2Model.from_pretrained("facebook/dinov2-small")
            encoder_kwargs = {"shared_backbone": shared_backbone}

        self.depth_encoder = None
        self.rgb_encoder = None

        if self._use_depth:
            cprint("  Creating depth encoder...", "yellow")
            self.depth_encoder = encoder_cls(1, self._visual_embed_dim, **encoder_kwargs).to(self.env.device)
            cprint(f"  ✓ Depth encoder created: {type(self.depth_encoder).__name__}", "green")

        if self._use_rgb:
            cprint("  Creating RGB encoder...", "yellow")
            self.rgb_encoder = encoder_cls(3, self._visual_embed_dim, **encoder_kwargs).to(self.env.device)
            cprint(f"  ✓ RGB encoder created: {type(self.rgb_encoder).__name__}", "green")

        if self._visual_cfg.freeze_encoder:
            for encoder in [self.depth_encoder, self.rgb_encoder]:
                if encoder is not None:
                    encoder.eval()
                    for p in encoder.parameters():
                        p.requires_grad_(False)
            cprint("  ✓ Encoders frozen", "green")

        self._init_camera_tensors()
        cprint("✓ Visual Modules initialized!\n", "cyan", attrs=["bold"])

    def prepare_properties(self):
        """Prepare properties. Call this AFTER super().__init__ in the main env."""
        self._visual_cfg = self.cfg.visual
        self.device = self.env.device
        # Pre-cache camera properties to avoid re-creating them in a loop
        self.cam_props = gymapi.CameraProperties()
        self.cam_props.width = int(self._visual_cfg.width)
        self.cam_props.height = int(self._visual_cfg.height)
        # IMPORTANT: Vision cameras should ALWAYS try to use GPU tensors
        # They are created FIRST (before rendering cameras) to ensure GPU tensor support
        sim_device_type = "cuda" if "cuda" in str(self.device) else "cpu"
        self.cam_props.enable_tensors = (sim_device_type == "cuda" and self.env.sim_params.use_gpu_pipeline)
        self.cam_props.horizontal_fov = float(self._visual_cfg.horizontal_fov)
        self.cam_props.near_plane = float(self._visual_cfg.near_clip)
        self.cam_props.far_plane = float(self._visual_cfg.far_clip)
        
    def add_camera_to_env(self, env_handle, actor_handle):
        """Creates and attaches a single camera. Called during _create_envs loop."""
        # 1. Create Sensor
        cam_handle = self.env.gym.create_camera_sensor(env_handle, self.cam_props)
        if cam_handle == -1:
             cprint("ERROR: Failed to attach camera handle","red")
             return # Skip if failed

        # 2. Setup Transform (optionally apply a local offset relative to the head link)
        local_transform = gymapi.Transform()
        if getattr(self._visual_cfg, "use_position_offset", False):
            offset = getattr(self._visual_cfg, "position", [0.0, 0.0, 0.0])
        else:
            offset = [0.0, 0.0, 0.0]
        local_transform.p = gymapi.Vec3(*offset)
        local_transform.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        # 3. Attach to head link instead of root body
        # Use configurable camera_body_name (defaults to "head_eye" for T1)
        camera_body_name = getattr(self._visual_cfg, 'camera_body_name', 'head_eye')
        head_handle = self.env.gym.find_actor_rigid_body_handle(env_handle, actor_handle, camera_body_name)
        if head_handle == -1:
            cprint(f"ERROR: Failed to find '{camera_body_name}' link in URDF", "red")
            # Fallback to root if not found
            head_handle = self.env.gym.get_actor_root_rigid_body_handle(env_handle, actor_handle)

        self.env.gym.attach_camera_to_body(
            cam_handle, env_handle, head_handle, local_transform, gymapi.FOLLOW_TRANSFORM
        )
        
        # 4. Store handle
        self._vision_cam_handles.append(cam_handle)

    def _init_camera_tensors(self):
        if not getattr(self._visual_cfg, "use_gpu_tensors", True):
            return
        sim_device_type = "cuda" if "cuda" in str(self.device) else "cpu"
        if sim_device_type != "cuda" or not self.env.sim_params.use_gpu_pipeline:
            return
        self._vision_depth_tensors = []
        self._vision_rgb_tensors = []
        for env_handle, cam_handle in zip(self.env.envs, self._vision_cam_handles):
            depth_tensor = self.env.gym.get_camera_image_gpu_tensor(self.env.sim, env_handle, cam_handle, gymapi.IMAGE_DEPTH)
            self._vision_depth_tensors.append(gymtorch.wrap_tensor(depth_tensor))
            if self._use_rgb:
                rgb_tensor = self.env.gym.get_camera_image_gpu_tensor(self.env.sim, env_handle, cam_handle, gymapi.IMAGE_COLOR)
                self._vision_rgb_tensors.append(gymtorch.wrap_tensor(rgb_tensor))

    def _get_camera_images(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self._visual_cfg.update_interval > 1:
            if self._visual_cached is not None and (self.env.global_counter % self._visual_cfg.update_interval != 0):
                return self._visual_cached
        self.env.gym.step_graphics(self.env.sim)
        use_gpu_tensors = (
            getattr(self._visual_cfg, "use_gpu_tensors", True)
            and "cuda" in str(self.device)
            and self.env.sim_params.use_gpu_pipeline
            and len(self._vision_depth_tensors) == self.num_envs
        )
        if use_gpu_tensors:
            self.env.gym.render_all_camera_sensors(self.env.sim)
            self.env.gym.start_access_image_tensors(self.env.sim)
            depth_frames = []
            rgb_frames = [] if self._use_rgb else None
            if self._use_rgb:
                tensor_pairs = zip(self._vision_depth_tensors, self._vision_rgb_tensors)
            else:
                tensor_pairs = ((depth_tensor, None) for depth_tensor in self._vision_depth_tensors)
            for depth_tensor, rgb_tensor in tensor_pairs:
                depth = depth_tensor.view(self._visual_cfg.height, self._visual_cfg.width)
                depth_frames.append(depth)
                if self._use_rgb and rgb_tensor is not None:
                    rgb = rgb_tensor.view(self._visual_cfg.height, self._visual_cfg.width, 4)[..., :3]
                    rgb_frames.append(rgb)
            depth = torch.stack(depth_frames, dim=0)
            rgb = torch.stack(rgb_frames, dim=0) if self._use_rgb else None
            self.env.gym.end_access_image_tensors(self.env.sim)
            depth = depth.to(self.device)
            if rgb is not None:
                rgb = rgb.to(self.device)
        else:
            self.env.gym.render_all_camera_sensors(self.env.sim)
            depth_frames = []
            rgb_frames = [] if self._use_rgb else None
            for env_handle, cam_handle in zip(self.env.envs, self._vision_cam_handles):
                depth_np = self.env.gym.get_camera_image(self.env.sim, env_handle, cam_handle, gymapi.IMAGE_DEPTH)
                depth = torch.tensor(depth_np, device=self.device)
                depth = depth.view(self._visual_cfg.height, self._visual_cfg.width)
                depth_frames.append(depth)
                if self._use_rgb:
                    rgb_np = self.env.gym.get_camera_image(self.env.sim, env_handle, cam_handle, gymapi.IMAGE_COLOR)
                    rgb = torch.tensor(rgb_np, device=self.device)
                    rgb = rgb.view(self._visual_cfg.height, self._visual_cfg.width, 4)[..., :3]
                    rgb_frames.append(rgb)
            depth = torch.stack(depth_frames, dim=0)
            rgb = torch.stack(rgb_frames, dim=0) if self._use_rgb else None

        # IMPORTANT: Isaac Gym returns negative depth values (along camera -Z axis)
        # We need to flip the sign to get positive distance values
        # Also handle inf/nan values by clamping to far_clip
        depth = torch.where(torch.isfinite(depth), depth, torch.tensor(self._visual_cfg.far_clip, device=self.device))

        # Check if depth values are negative (Isaac Gym convention) and flip them
        finite_depth = depth[torch.isfinite(depth)]
        if finite_depth.numel() > 0 and torch.median(finite_depth) < 0:
            depth = -depth

        if self._visual_cfg.normalize_depth:
            depth = torch.clamp(depth, min=self._visual_cfg.near_clip, max=self._visual_cfg.far_clip)
            depth = (depth - self._visual_cfg.near_clip) / max(self._visual_cfg.far_clip - self._visual_cfg.near_clip, 1e-6)
        if self._visual_cfg.normalize_rgb and rgb is not None:
            rgb = rgb.float() / 255.0
        depth = depth.unsqueeze(1)
        if rgb is not None:
            rgb = rgb.permute(0, 3, 1, 2)
        if self._visual_cfg.update_interval > 1:
            self._visual_cached = (depth.clone(), rgb.clone() if rgb is not None else None)
        return depth, rgb

    def _get_visual_embedding(self) -> torch.Tensor:
        depth, rgb = self._get_camera_images()
        embeddings = []
        if self._use_depth and self.depth_encoder is not None:
            embeddings.append(self.depth_encoder(depth))
        if self._use_rgb and self.rgb_encoder is not None:
            embeddings.append(self.rgb_encoder(rgb))
        if not embeddings:
            return torch.zeros(self.num_envs, 0, device=self.device)
        return torch.cat(embeddings, dim=-1)

    def get_encoder_features_for_viz(self):
        """
        Get encoder features for visualization (used in debug mode).

        Returns:
            depth_features: Spatial features from depth encoder (N, H, W, C) or None
            rgb_features: Spatial features from RGB encoder (N, H, W, C) or None
        """
        # Check if visual module has been initialized
        if not hasattr(self, '_use_depth') or not hasattr(self, '_use_rgb'):
            cprint("[VizDebug] Missing _use_depth or _use_rgb attributes", "red")
            return None, None

        if not hasattr(self, 'depth_encoder') or not hasattr(self, 'rgb_encoder'):
            cprint(f"[VizDebug] Missing encoders - has depth_encoder: {hasattr(self, 'depth_encoder')}, has rgb_encoder: {hasattr(self, 'rgb_encoder')}", "red")
            return None, None

        # cprint(f"[VizDebug] Encoders exist - depth: {self.depth_encoder is not None}, rgb: {self.rgb_encoder is not None}", "green")

        depth, rgb = self._get_camera_images()
        depth_features = None
        rgb_features = None

        if self._use_depth and self.depth_encoder is not None:
            if hasattr(self.depth_encoder, 'get_patch_features'):
                depth_features = self.depth_encoder.get_patch_features(depth)
                # cprint(f"[VizDebug] Got depth features: {depth_features.shape}", "green")
            else:
                cprint("[VizDebug] depth_encoder has no get_patch_features", "yellow")

        if self._use_rgb and self.rgb_encoder is not None:
            if hasattr(self.rgb_encoder, 'get_patch_features'):
                rgb_features = self.rgb_encoder.get_patch_features(rgb)
                # cprint(f"[VizDebug] Got RGB features: {rgb_features.shape}", "green")
            else:
                cprint("[VizDebug] rgb_encoder has no get_patch_features", "yellow")

        return depth_features, rgb_features
