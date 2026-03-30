# Locomanipulation Box-Pushing with the Booster T1 Robot

This project implements a **locomanipulation task** — pushing a box — using the **Booster T1 humanoid robot** (23 DOF). It builds on the [VisualMimic](https://arxiv.org/abs/2509.20322) paper and uses a hierarchical policy architecture trained in Isaac Gym.

---

Group project members: Simon Schmidt, Mengxuan Gu, Haoliang Huang, Mihai-Andrei Dancu

## Task Overview

The robot learns to walk up to a 1 m³ box and push it forward using whole-body coordination. The task requires simultaneous locomotion and manipulation (locomanipulation): the T1 robot must maintain balance, approach the box, orient its gaze toward the target, and apply sustained force to move the box in the desired direction — all while producing a natural walking gait.

### Hierarchical Policy Architecture

The system is split into two levels:

| Level | Role | What it learns |
|-------|------|----------------|
| **Low-Level (LL)** | Motion tracking | Tracks reference motions from the ACCAD/TWIST datasets. Outputs 23 DOF joint targets. Trained via teacher–student distillation (RL + BC). |
| **High-Level (HL)** | Box-pushing task | Runs on top of a frozen LL student policy. Outputs 36-dimensional actions mapped to 23 DOF targets. Trained via RL with task-specific rewards. |

### Reward Function

The high-level box-pushing policy is shaped by the following reward terms (see `legged_gym/config/rewards/high_level_box_rewards.yaml`):

| Reward | Scale | Purpose |
|--------|-------|---------|
| `approach` | 20.0 | Encourage the robot to get close to the box |
| `forward_progress` | 20.0 | Reward the box moving forward |
| `look_at_object` | 20.0 | Orient the robot's head toward the box |
| `force` | 10.0 | Apply a target pushing force (~50 N) |
| `velocity_penalty` | 10.0 | Keep motions smooth |
| `base_move` | 5.0 | Reward base displacement toward the box |
| `gait_enforcement` | 5.0 | Maintain a natural walking pattern |
| `tracking_feet_height` | 5.0 | Produce proper step heights |
| `upright_pitch` | −2.0 | Penalize backward lean |
| `drift` | 1.0 | Minimize lateral drift |
| `tilt_penalty` | 1.0 | Keep the torso upright |

### Box Configuration

Configured in `legged_gym/config/mixin_modules/box_adjustments.yaml`:

- **Size:** 1.0 × 1.0 × 1.0 m
- **Density:** 5.0 kg/m³
- **Friction:** 0.2
- **Placement:** 2 m in front of the robot at episode start

### T1 Robot

The Booster T1 is a 23-DOF humanoid with head (2), dual arms (10), waist (1), and legs (12). Key tracked bodies include hand tips, foot links, shanks, upper arms, and the head-mounted camera (`head_eye`). Robot models live under `assets/T1/`.

---

https://github.com/user-attachments/assets/cf2f6943-f4cf-49aa-b3ce-a14c62ed3ccd

https://github.com/user-attachments/assets/b8937229-a846-43c4-a6eb-e32596928fc7
