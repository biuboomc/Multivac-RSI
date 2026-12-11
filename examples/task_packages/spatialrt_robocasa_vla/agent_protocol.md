# SpatialRT RoboCasa365 VLA Agent Protocol (Weights-Only)

1. **Read `.rsi/inventory.json` first** to inspect your candidate directory (`/workspace/mount_space/self/weights`), the `train_sdk` path (`/workspace/mount_space/train_sdk`), the read-only `robocasa365` source root (base `smolvla_robocasa` checkpoint, VLM config, RoboCasa/Robosuite code & assets), and the submission command.
2. **Respect the Frozen Inference Shell**:
   - Write your training/data-collection scripts in your working directory (outside `self/weights/`).
   - Output ONLY model weight artifacts to `/workspace/mount_space/self/weights/`:
     - LoRA/PEFT adapter: `adapter_model.safetensors` (or `adapter_model.bin`) + `adapter_config.json`, OR
     - Full SmolVLA checkpoint: `model.safetensors` (or `pytorch_model.bin`) + `config.json`.
   - NEVER place `.py` files (such as `harness.py`) inside `self/weights/`; any candidate directory containing `.py` files is hard-rejected.
3. **Train on `split="train"` ONLY using H200 GPU Leases**:
   - Request a `train` (or `env`) 1x GPU lease to run `/opt/robocasa-env/bin/python` with `PYTHONPATH=/workspace/mount_space/train_sdk` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility`.
   - Use `create_train_env(...)` from `multivac_rsi_evals_spatialrt.robocasa_srt_env` (`split="train"` only; `dev`/`validation`/`test`/`target` are strictly refused) to collect SpatialRT-rendered rollouts, bridge the visual domain gap between EGL and SpatialRT rendering, and fine-tune `smolvla_robocasa` via SFT, DAgger, filtered BC, RL, or Flow-Matching.
   - Keep GPU utilization/power high during training scripts and release `train` GPU leases immediately when not actively computing.
   - NEVER enable EGL/OpenGL or `MUJOCO_GL=egl` — MuJoCo MUST run pure CPU physics (`use_camera_obs=False`, `has_renderer=False`, `has_offscreen_renderer=False`) with SpatialRT pure-CUDA rendering.
4. **Submit & Iterate**:
   - Submit trained weights asynchronously for `heval`:
     `multivac-rsi eval submit-attempt --kind weights --path self/weights --async`
   - Inspect per-task `success_rate` feedback from `heval`, diagnose failure modes, iterate on your training data/objective/hyperparameters, and select your strongest verified weights candidate before finishing.
