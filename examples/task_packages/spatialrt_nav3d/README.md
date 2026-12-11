# SpatialRT Nav3D Task Package (Route 1)

Pure-CUDA 3D visual navigation embodied RSI task powered by `SpatialRT` (`OpenFlyV2SplitSpaceAdapter` + `WorldMutator`) with zero EGL/OpenGL/Vulkan dependencies (zero Xid 109 on datacenter H200/A800 GPUs).

Provides three decoupled interfaces via `plugins/multivac-rsi-evals-spatialrt`:
1. **Model operation (`SpatialRTNav3DEnv`)**: vectorized GPU FP16 RGB-D + ESDF observations and continuous 4-DoF actions.
2. **Train-split data & RL collection (`SpatialRTDataCollector` / `multivac-spatialrt-collect`)**: offline trajectory export + zero-copy GPU group rollouts for Flow-GRPO / PPO (`train` split only).
3. **Held-out evaluation (`spatialrt-nav3d`)**: scores nominal + counterfactual obstacle robustness with runtime zero-graphics verification.
