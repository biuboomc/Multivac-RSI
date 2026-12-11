# SpatialRT Nav3D — Pure-Vision 3D Visual Navigation (Pure-CUDA, Mode A)

## Objective
Improve the embodied 3D visual navigation policy in `/workspace/mount_space/self/harness/` on the pure-CUDA SpatialRT OpenFlyV2 arena (nominal multi-pillar corridors + WorldMutator counterfactual road barriers).

## Pure-Vision Observation Contract (NO Privileged Obstacle Coordinates)
`obs` provides ONLY:
- `rgbd` `[N, 128, 128, 4]` FP16 (plus `rgb` `[N, 128, 128, 3]` and `depth` `[N, 128, 128, 1]`): first-person ROS camera (`+X` fwd, `+Y` left, `+Z` up, 90° FOV) rendering static walls PLUS per-env dynamic obstacles (amber/cyan corridor pillars, orange-red counterfactual road barriers) and emerald green goal beacon.
- `position` `[N, 3]`, `yaw` `[N]`, `goal` `[N, 3]`, `rel_goal` `[N, 3]`, `step` (`int`).
- Privileged obstacle positions/radii/ESDF are NOT exposed; policies must perceive obstacles from `rgb` / `depth` pixels.

## Action Contract
Return `[N, 4]` FP32 `(dx, dy, dz, dyaw)` in world meters / radians per step (`|dx|,|dy| <= 0.42`, `|dz| <= 0.252`, `|dyaw| <= 0.55`).

## Mode A: Joint Code + Self-Trained Weights
You may both evolve `self/harness/harness.py` AND lease a 1x GPU `train` worker (with `NVIDIA_DRIVER_CAPABILITIES=compute,utility` and `PYTHONPATH=/workspace/mount_space/train_sdk`) to collect `split="train"` data via `SpatialRTNav3DEnv` / `SpatialRTDataCollector` (offline trajectories or online GRPO group rollouts) and train PyTorch neural vision policies saved to `self/harness/policy.pt` (automatically loaded as `self.model`).
