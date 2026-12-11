# SpatialRT Pure-CUDA 3D Navigation (Route 1)

You are improving a 3D visual navigation policy (`self/harness/harness.py`, or trained PyTorch weights `policy.pt`) in a pure-CUDA SpatialRT environment (`NVIDIA_DRIVER_CAPABILITIES=compute,utility`, zero EGL/Vulkan).

- **Train-split interaction & data collection**: You may freely run `multivac-spatialrt-collect --track nav3d --split train` (offline SFT/DAgger episodes or online Flow-GRPO group rollouts) on `train` seeds. Held-out `dev`/`validation`/`test` splits are strictly isolated.
- **Objective**: Maximize combined `success_rate` (nominal + `WorldMutator` counterfactual obstacle avoidance), `spl`, and minimize `collision_rate`.
