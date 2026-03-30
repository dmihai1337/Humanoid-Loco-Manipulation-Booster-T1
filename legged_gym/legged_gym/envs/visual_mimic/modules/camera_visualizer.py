"""
Camera image visualizer for debugging.
Displays RGB and depth camera images using OpenCV.
"""
import cv2
import numpy as np
import torch
from typing import Optional, Tuple

class CameraVisualizer:
    """Visualizes camera images during training/debugging."""

    def __init__(self, enable: bool = False):
        self.enable = enable
        self.window_name = "Camera Feed - RGB | Depth | RGB Features | Depth Features"
        if self.enable:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 1600, 300)

    def render_frame(
        self,
        rgb: Optional[torch.Tensor] = None,
        depth: Optional[torch.Tensor] = None,
        rgb_features: Optional[torch.Tensor] = None,
        depth_features: Optional[torch.Tensor] = None,
        env_id: int = 0,
        debug: bool = False
    ):
        """
        Build a visualization frame for RGB, depth, and encoder features.

        Args:
            rgb: RGB tensor of shape (N, 3, H, W) or (3, H, W) - channel-first format
            depth: Depth tensor of shape (N, 1, H, W) or (H, W)
            rgb_features: RGB encoder features (N, H_patch, W_patch, C) or None
            depth_features: Depth encoder features (N, H_patch, W_patch, C) or None
            env_id: Which environment's camera to show (if batched)
            debug: Print debug information about tensor shapes and values
        """
        if debug:
            print(f"\n[Camera Debug]")
            if rgb is not None:
                print(f"  RGB shape: {rgb.shape}, min: {rgb.min():.3f}, max: {rgb.max():.3f}")
            else:
                print(f"  RGB: None")
            if depth is not None:
                print(f"  Depth shape: {depth.shape}, min: {depth.min():.3f}, max: {depth.max():.3f}")
            else:
                print(f"  Depth: None")

        # Select specific environment if batched
        if rgb is not None and rgb.ndim == 4:
            # Check if env_id is within bounds
            if env_id < rgb.shape[0]:
                rgb = rgb[env_id]  # Now shape is (3, H, W)
            else:
                rgb = None  # env_id out of bounds
        if depth is not None and depth.ndim == 4:
            # Check if env_id is within bounds
            if env_id < depth.shape[0]:
                depth = depth[env_id]  # Now shape is (1, H, W)
            else:
                depth = None  # env_id out of bounds
        elif depth is not None and depth.ndim == 3:
            # Handle two common 3D layouts:
            # 1) (N, H, W): batched depth without channel dim
            # 2) (1, H, W): single depth map with channel dim
            if depth.shape[0] == 1:
                depth = depth[0]
            elif env_id < depth.shape[0]:
                depth = depth[env_id]
            else:
                depth = None  # env_id out of bounds

        # Convert to numpy
        if rgb is not None:
            if isinstance(rgb, torch.Tensor):
                rgb_np = rgb.cpu().numpy()
            else:
                rgb_np = rgb

            # Convert from (3, H, W) to (H, W, 3) if needed
            if rgb_np.ndim == 3 and rgb_np.shape[0] == 3:
                rgb_np = np.transpose(rgb_np, (1, 2, 0))

            # Normalize to 0-255
            if rgb_np.max() <= 1.0:
                rgb_np = (rgb_np * 255).astype(np.uint8)
            rgb_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        else:
            rgb_np = None

        if depth is not None:
            if isinstance(depth, torch.Tensor):
                depth_np = depth.cpu().numpy()
            else:
                depth_np = depth

            # Convert from (1, H, W) to (H, W) if needed
            if depth_np.ndim == 3 and depth_np.shape[0] == 1:
                depth_np = depth_np[0]

            # Normalize depth for visualization with adaptive contrast
            # Note: depth is already normalized to [0, 1] by the depth_camera_module
            depth_np = depth_np.copy()

            if debug:
                print(f"  Depth raw stats: min={depth_np.min():.4f}, max={depth_np.max():.4f}, mean={depth_np.mean():.4f}")
                unique_vals = len(np.unique(depth_np))
                print(f"  Unique depth values: {unique_vals}")

            # Use percentile-based normalization for better contrast
            # This enhances local details while preserving relative depth information
            if np.any(depth_np > 0):
                valid_depth = depth_np[depth_np > 0]
                p2, p98 = np.percentile(valid_depth, [2, 98])

                if debug:
                    print(f"  Percentiles: p2={p2:.4f}, p98={p98:.4f}")

                # Normalize using the 2nd to 98th percentile range (removes outliers)
                depth_np = np.clip(depth_np, p2, p98)
                if p98 > p2:
                    depth_np = (depth_np - p2) / (p98 - p2)  # Stretch to [0, 1]
                else:
                    depth_np = depth_np * 0  # All zeros if no valid range

                if debug:
                    print(f"  After normalization: min={depth_np.min():.4f}, max={depth_np.max():.4f}")
            else:
                depth_np = depth_np * 0

            depth_np = (depth_np * 255).astype(np.uint8)
            depth_np = cv2.applyColorMap(depth_np, cv2.COLORMAP_JET)
        else:
            depth_np = None

        # Process RGB features for visualization
        rgb_features_np = None
        if rgb_features is not None:
            if isinstance(rgb_features, torch.Tensor):
                # Select environment
                if rgb_features.ndim == 4:
                    rgb_feat = rgb_features[env_id].cpu().numpy()  # (H_patch, W_patch, C)
                else:
                    rgb_feat = rgb_features.cpu().numpy()

                # Reduce to scalar per patch (mean across feature dim)
                rgb_feat_map = rgb_feat.mean(axis=-1)  # (H_patch, W_patch)

                # Normalize to [0, 1]
                rgb_feat_map = (rgb_feat_map - rgb_feat_map.min()) / (rgb_feat_map.max() - rgb_feat_map.min() + 1e-8)

                # Upsample to match original image size
                target_h = rgb_np.shape[0] if rgb_np is not None else 84
                rgb_feat_map = cv2.resize(rgb_feat_map, (target_h, target_h), interpolation=cv2.INTER_NEAREST)

                # Convert to colormap
                rgb_feat_map = (rgb_feat_map * 255).astype(np.uint8)
                rgb_features_np = cv2.applyColorMap(rgb_feat_map, cv2.COLORMAP_VIRIDIS)

        # Process Depth features for visualization
        depth_features_np = None
        if depth_features is not None:
            if isinstance(depth_features, torch.Tensor):
                # Select environment
                if depth_features.ndim == 4:
                    depth_feat = depth_features[env_id].cpu().numpy()  # (H_patch, W_patch, C)
                else:
                    depth_feat = depth_features.cpu().numpy()

                # Reduce to scalar per patch (mean across feature dim)
                depth_feat_map = depth_feat.mean(axis=-1)  # (H_patch, W_patch)

                # Normalize to [0, 1]
                depth_feat_map = (depth_feat_map - depth_feat_map.min()) / (depth_feat_map.max() - depth_feat_map.min() + 1e-8)

                # Upsample to match original image size
                target_h = depth_np.shape[0] if depth_np is not None else 84
                depth_feat_map = cv2.resize(depth_feat_map, (target_h, target_h), interpolation=cv2.INTER_NEAREST)

                # Convert to colormap
                depth_feat_map = (depth_feat_map * 255).astype(np.uint8)
                depth_features_np = cv2.applyColorMap(depth_feat_map, cv2.COLORMAP_VIRIDIS)

        # Combine all images side by side
        images = []
        if rgb_np is not None:
            images.append(rgb_np)
        if depth_np is not None:
            images.append(depth_np)
        if rgb_features_np is not None:
            images.append(rgb_features_np)
        if depth_features_np is not None:
            images.append(depth_features_np)

        if not images:
            return

        # Ensure all images have same height
        target_h = images[0].shape[0]
        resized_images = []
        for img in images:
            if img.shape[0] != target_h:
                img = cv2.resize(img, (img.shape[1], target_h))
            resized_images.append(img)

        combined = np.hstack(resized_images)

        # Create a title bar above the images
        title_height = 25
        title_bar = np.zeros((title_height, combined.shape[1], 3), dtype=np.uint8)

        # Add text labels on the title bar (outside the images)
        x_offset = 0
        titles_and_widths = []

        if rgb_np is not None:
            titles_and_widths.append(("RGB", rgb_np.shape[1]))

        if depth_np is not None:
            # Add depth label with percentile range
            if isinstance(depth, torch.Tensor):
                depth_vals = depth.cpu().numpy()
                if depth_vals.ndim == 3 and depth_vals.shape[0] == 1:
                    depth_vals = depth_vals[0]
                valid_depth = depth_vals[depth_vals > 0]
                if len(valid_depth) > 0:
                    # p2, p50, p98 = np.percentile(valid_depth, [2, 50, 98])
                    # depth_text = f"Depth [p2:{p2:.2f} p50:{p50:.2f} p98:{p98:.2f}]"
                    depth_text = f"Depth"
                else:
                    depth_text = "Depth (no valid data)"
            else:
                depth_text = "Depth"
            titles_and_widths.append((depth_text, depth_np.shape[1]))

        if rgb_features_np is not None:
            titles_and_widths.append(("RGB Features", rgb_features_np.shape[1]))

        if depth_features_np is not None:
            titles_and_widths.append(("Depth Features", depth_features_np.shape[1]))

        # Draw titles centered on each section
        for title, width in titles_and_widths:
            # Center the text in the section
            text_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.2, 1)[0]
            text_x = x_offset + (width - text_size[0]) // 2
            text_y = (title_height + text_size[1]) // 2
            cv2.putText(title_bar, title, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3, (255, 255, 255), 1)
            x_offset += width

        # Stack title bar on top of images
        combined_with_title = np.vstack([title_bar, combined])

        return combined_with_title

    def visualize(
        self,
        rgb: Optional[torch.Tensor] = None,
        depth: Optional[torch.Tensor] = None,
        rgb_features: Optional[torch.Tensor] = None,
        depth_features: Optional[torch.Tensor] = None,
        env_id: int = 0,
        debug: bool = False
    ):
        """
        Visualize RGB, depth, and encoder features side by side.

        Args:
            rgb: RGB tensor of shape (N, 3, H, W) or (3, H, W) - channel-first format
            depth: Depth tensor of shape (N, 1, H, W) or (H, W)
            rgb_features: RGB encoder features (N, H_patch, W_patch, C) or None
            depth_features: Depth encoder features (N, H_patch, W_patch, C) or None
            env_id: Which environment's camera to show (if batched)
            debug: Print debug information about tensor shapes and values
        """
        if not self.enable:
            return

        frame = self.render_frame(
            rgb=rgb,
            depth=depth,
            rgb_features=rgb_features,
            depth_features=depth_features,
            env_id=env_id,
            debug=debug,
        )
        if frame is None:
            return

        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)  # Non-blocking update

    def close(self):
        """Close visualization windows."""
        if self.enable:
            cv2.destroyAllWindows()

    def __del__(self):
        self.close()
