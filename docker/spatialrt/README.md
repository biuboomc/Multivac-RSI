# Public SpatialRT Pure-CUDA Embodied Simulation Images

Two self-contained, zero-EGL, zero-Vulkan, zero-RTX-core container recipes for running
embodied RSI on headless datacenter GPUs (A100 / A800 / H100 / H200) without triggering
NVIDIA Xid 109 graphics context-switch errors:

1. **`spatialrt-nav3d` (Route 1 — OpenFlyV2 / 3D Navigation + `WorldMutator`)**
   ```bash
   docker build --target spatialrt-nav3d -t multivac-rsi/spatialrt-nav3d:0.1.0 docker/spatialrt
   ```
2. **`spatialrt-isaaclab` (Route 2 — Headless Isaac Lab 3.0 Newton/Warp Manipulation + SpatialRT)**
   ```bash
   docker build --target spatialrt-isaaclab -t multivac-rsi/spatialrt-isaaclab:3.0.0 docker/spatialrt
   ```

Both targets explicitly set `NVIDIA_DRIVER_CAPABILITIES=compute,utility` (never `graphics`)
and are verified at runtime via `/proc/self/maps` to load zero `libEGL` / `libGL` / `libVulkan`
libraries.
