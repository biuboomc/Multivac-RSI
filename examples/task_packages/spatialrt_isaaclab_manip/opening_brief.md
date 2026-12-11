# SpatialRT + Headless Isaac Lab 3.0 Manipulation (Route 2)

You are improving a dual-camera RGB-D tabletop pick-and-place policy (`self/harness/harness.py` or trained weights `policy.pt`) running on Headless Isaac Lab 3.0 (Newton/Warp) + pure-CUDA SpatialRT (`NVIDIA_DRIVER_CAPABILITIES=compute,utility`, zero EGL/Vulkan/RTX).

- **Train-split interaction & data collection**: Run `multivac-spatialrt-collect --track isaaclab --split train` for offline demonstrations or online RL group rollouts.
- **Objective**: Maximize `success_rate` (tabletop + elevated goal placement) and `grasp_rate`.
