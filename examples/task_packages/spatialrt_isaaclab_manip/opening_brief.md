# SpatialRT Isaac Lab Manipulation — Pure-Vision Dual-Camera Pick & Place (Pure-CUDA, Mode A)

## Objective
Improve the embodied tabletop manipulation policy in `/workspace/mount_space/self/harness/` on Headless Isaac Lab 3.0 (NVIDIA Warp/Newton GPU physics) + pure-CUDA SpatialRT dual-camera RGB-D.

## Pure-Vision Observation Contract (NO Privileged Object Coordinates)
`obs` provides ONLY:
- `rgbd_agentview` `[N, 128, 128, 4]` (`rgb_agentview`, `depth_agentview`): third-person camera at `(0.62, 0.0, 1.32)` looking down at tabletop center `(0.02, 0.0, 0.78)` (60° FOV, ROS convention).
- `rgbd_wrist` `[N, 128, 128, 4]` (`rgb_wrist`, `depth_wrist`): wrist-mounted camera at `ee_pos + (0, 0, -0.05)` looking straight downward (78° FOV).
- `proprio` `[N, 7]` = `[ee_pos(3), gripper(1), goal_pos(3)]`, plus `ee_pos`, `goal_pos`, `gripper`, `object_grasped` (tactile contact bool), `step`.
- Privileged cube coordinates (`obj_pos`, `distractor_pos`) are NOT exposed. The scene renders a **crimson red `target_cube`** (must grasp & place at `goal_pos`), a **cobalt blue `distractor_cube`** (must ignore), and a **green `goal_zone`**.

## Action Contract
Return `[N, 4]` FP32 `(dx, dy, dz, gripper_cmd)` (`|dx|,|dy|,|dz| <= 0.08 m`, `gripper_cmd < -0.2` closes, `> +0.2` opens). Nominal goals require releasing the cube at the goal; elevated goals (`counterfactual`) accept holding or placing at elevated height.

## Mode A: Joint Code + Self-Trained Weights
You may both evolve `self/harness/harness.py` AND lease a 1x GPU `train` worker (with `NVIDIA_DRIVER_CAPABILITIES=compute,utility` and `PYTHONPATH=/workspace/mount_space/train_sdk`) to collect `split="train"` dual-camera RGB-D trajectories or online GRPO rollouts and train PyTorch visual localization/manipulation models saved to `self/harness/policy.pt`.
