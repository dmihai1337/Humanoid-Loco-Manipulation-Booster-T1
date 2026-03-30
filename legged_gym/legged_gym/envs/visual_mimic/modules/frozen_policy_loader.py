from __future__ import annotations

import numpy as np
import torch

import weakref
from typing import TYPE_CHECKING
from termcolor import cprint

# This block is ONLY seen by type checkers, not at runtime
if TYPE_CHECKING:
    from legged_gym.envs.configs.visual_mimic import VisualMimicHighLevelBoxCameraCfg
    from legged_gym.envs.visual_mimic import VisualMimicHighLevelBoxCamera

## STILL HAS TO BE EDITED ###
class FrozenPolicyManager:
    def __init__(self,env: VisualMimicHighLevelBoxCamera, cfg: VisualMimicHighLevelBoxCameraCfg,frozen_policy_model):
        self.cfg = cfg
        self._frozen_policy, self._frozen_normalizer = frozen_policy_model
        self._frozen_obs_history_buf = None
        self._last_frozen_single_obs = None
        
        self._frozen_history_len = self.cfg.env.low_level_history_len
        self._frozen_n_obs_single = self.cfg.env.low_level_num_obs_single
        self._frozen_num_obs = self.cfg.env.low_level_num_observations
        self._frozen_n_mimic_obs = self.cfg.env.low_level_num_mimic_obs
        self._proprio_obs_size = self.cfg.env.low_level_n_proprio
        self._debug_frozen_input = bool(getattr(self.cfg.env, "debug_frozen_input", False))
        self._debug_frozen_norm = bool(getattr(self.cfg.env, "debug_frozen_norm", False))
        self._debug_frozen_every = int(getattr(self.cfg.env, "debug_frozen_every", 100) or 100)
        self._debug_frozen_norm_every = int(getattr(self.cfg.env, "debug_frozen_norm_every", 100) or 100)
        if self._debug_frozen_every <= 0:
            self._debug_frozen_every = 1
        if self._debug_frozen_norm_every <= 0:
            self._debug_frozen_norm_every = 1
        self._last_debug_step = None
        self._last_norm_step = None

        # Assuming these are defined within your class method:
        cprint(f"-----------------------------------------","yellow")
        cprint(f"CONFIGURATION OF FROZEN POLICY MANAGER","yellow")
        cprint(f"Frozen History Len: {self._frozen_history_len}", "yellow")
        cprint(f"Frozen N Obs Single: {self._frozen_n_obs_single}", "yellow")
        cprint(f"Frozen Num Obs: {self._frozen_num_obs}", "yellow")
        cprint(f"Frozen N Mimic Obs: {self._frozen_n_mimic_obs}", "yellow")
        cprint(f"-----------------------------------------","yellow")


        self._env_ref = weakref.ref(env)
        
    @property
    def env(self):
        """Access the environment safely."""
        env = self._env_ref()
        if env is None:
            raise ReferenceError("The Environment has been deleted!")
        return env

    def _reset_buffers_extra(self, env_ids):
        if self._frozen_obs_history_buf is not None:
            self._frozen_obs_history_buf[env_ids] = 0.0
        self._visual_cached = None

    def init_low_level_action_buffers(self):
        low_level_dim = self.cfg.env.low_level_num_actions
        self.env.actions = torch.zeros(self.cfg.env.num_envs, low_level_dim, dtype=torch.float, device=self.env.device)
        cprint(f"Initialized actions buffer: {self.env.actions.shape}", "yellow")
        self.env.last_actions = torch.zeros_like(self.env.actions)
        cprint(f"Initialized last_actions buffer: {self.env.last_actions.shape}", "yellow")

        self.env.action_history_buf = torch.zeros(
            self.cfg.env.num_envs,
            self.cfg.domain_rand.action_buf_len,
            low_level_dim,
            device=self.env.device,
        )
        cprint(f"Initialized action_history_buf: {self.env.action_history_buf.shape}", "yellow")

    def init_frozen_obs_history(self):
        if self._frozen_history_len <= 0:
            self._frozen_obs_history_buf = None
            cprint("Frozen history length is 0; buffer set to None.", "yellow")
            return
        self._frozen_obs_history_buf = torch.zeros(
            self.cfg.env.num_envs,
            self._frozen_history_len,
            self._frozen_n_obs_single,
            device=self.env.device,
        )
        cprint(f"Initialized _frozen_obs_history_buf: {self._frozen_obs_history_buf.shape}", "yellow")

    def _build_frozen_single_obs(self, delta_mimic_action: torch.Tensor) -> torch.Tensor:
        if delta_mimic_action.shape[1] != self._frozen_n_mimic_obs:
            raise ValueError(
                f"Frozen student expects delta dim {self._frozen_n_mimic_obs}, got {delta_mimic_action.shape[1]}"
            )
        base_proprio = self.env._compute_proprio_obs(include_box=False, apply_noise=self.cfg.frozen_student.apply_noise)

        assert base_proprio.shape[1] == self._proprio_obs_size, \
                f"Buffer dim {base_proprio.shape[1]} != expected {self._proprio_obs_size}"

        return torch.cat((delta_mimic_action, base_proprio), dim=-1)

    def _build_frozen_obs(self, delta_mimic_action: torch.Tensor) -> torch.Tensor:
        single_obs = self._build_frozen_single_obs(delta_mimic_action)

        assert single_obs.shape[1] == self._frozen_n_obs_single, \
                f"Buffer dim {single_obs.shape[1]} != expected {self._frozen_n_obs_single}"
        
        if self._frozen_history_len <= 0 or self._frozen_obs_history_buf is None:
            return single_obs
        init_hist = torch.stack([single_obs] * self._frozen_history_len, dim=1)
        hist = torch.where(
            (self.env.episode_length_buf <= 1)[:, None, None],
            init_hist,
            self._frozen_obs_history_buf,
        )
        return torch.cat((single_obs, hist.view(self.cfg.env.num_envs, -1)), dim=-1)

    def _maybe_debug_frozen_input(self, obs: torch.Tensor):
        if not self._debug_frozen_input:
            return
        step = getattr(self.env, "common_step_counter", None)
        if step is None:
            return
        if self._last_debug_step == step:
            return
        if step % self._debug_frozen_every != 0:
            return
        self._last_debug_step = step
        vec = obs[0].detach().cpu().numpy()
        vec_str = np.array2string(vec, threshold=vec.size, separator=", ")
        print(f"[FrozenInput] step={step} env=0 len={vec.size} vec={vec_str}")

    def _maybe_debug_frozen_norm(self):
        if not self._debug_frozen_norm:
            return
        step = getattr(self.env, "common_step_counter", None)
        if step is None:
            return
        if self._last_norm_step == step:
            return
        if step % self._debug_frozen_norm_every != 0:
            return
        self._last_norm_step = step
        if self._frozen_normalizer is None:
            print("[FrozenNorm] normalizer is None; cannot print mean/std.")
            return
        print(
            f"[FrozenNorm] step={step} note: printing checkpoint-stored per-dim mean/std for step=0 only. "
            f"These stats are not updated during play (no record/update)."
        )
        mean = self._frozen_normalizer.get_mean().detach().cpu().numpy().reshape(-1)
        std = self._frozen_normalizer.get_std().detach().cpu().numpy().reshape(-1)
        n_single = self._frozen_n_obs_single
        mimic_dim = self._frozen_n_mimic_obs
        total_steps = self._frozen_history_len + 1
        expected = n_single * total_steps
        if mean.size != expected:
            print(f"[FrozenNorm] unexpected mean size: {mean.size} (expected {expected})")
            return
        base = 0
        m_mimic = mean[base:base + mimic_dim]
        s_mimic = std[base:base + mimic_dim]
        m_prop = mean[base + mimic_dim: base + n_single]
        s_prop = std[base + mimic_dim: base + n_single]
        m_mimic_str = np.array2string(m_mimic, threshold=m_mimic.size, separator=", ")
        s_mimic_str = np.array2string(s_mimic, threshold=s_mimic.size, separator=", ")
        m_prop_str = np.array2string(m_prop, threshold=m_prop.size, separator=", ")
        s_prop_str = np.array2string(s_prop, threshold=s_prop.size, separator=", ")
        print(f"[FrozenNorm] step=0 mimic_mean={m_mimic_str}")
        print(f"[FrozenNorm] step=0 mimic_std={s_mimic_str}")
        print(f"[FrozenNorm] step=0 proprio_mean={m_prop_str}")
        print(f"[FrozenNorm] step=0 proprio_std={s_prop_str}")

    def _update_frozen_obs_history(self, single_obs: torch.Tensor):
        if self._frozen_history_len <= 0 or self._frozen_obs_history_buf is None:
            return
        self._frozen_obs_history_buf = torch.where(
            (self.env.episode_length_buf <= 1)[:, None, None],
            torch.stack([single_obs] * self._frozen_history_len, dim=1),
            torch.cat([self._frozen_obs_history_buf[:, 1:], single_obs.unsqueeze(1)], dim=1),
        )

    def _get_frozen_policy_action(self, delta_mimic_action: torch.Tensor) -> torch.Tensor:
        if self.cfg.frozen_student.delta_clip is not None:
            delta_mimic_action = torch.clamp(
                delta_mimic_action,
                -self.cfg.frozen_student.delta_clip,
                self.cfg.frozen_student.delta_clip,
            )
        obs = self._build_frozen_obs(delta_mimic_action)
        if self._frozen_normalizer is not None:
            obs = self._frozen_normalizer.normalize(obs)
        self._maybe_debug_frozen_norm()
        self._maybe_debug_frozen_input(obs)
        with torch.inference_mode():
            low_level_action = self._frozen_policy.act_inference(obs, eval=True)
            # print("obtained low level action")
        return low_level_action
