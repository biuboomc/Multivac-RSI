# SpatialRT RoboCasa365 VLA — Weights-Only SmolVLA Training (Pure-CUDA)

## Objective
You are training the **`smolvla_robocasa` Vision-Language-Action (VLA) weights** (LoRA/PEFT adapter or full fine-tuning) to master **RoboCasa365 Atomic-Seen** kitchen manipulation tasks rendered with **SpatialRT pure-CUDA ray tracing** (CPU MuJoCo physics + GPU SpatialRT rendering, zero EGL / zero OpenGL).

## Frozen Inference Shell — Weights-Only Submissions (`candidate_kind="weights"`)
- **The evaluation inference shell is strictly frozen.** It executes standard open-loop SmolVLA action chunking (`predict_chunk(images, state, instruction)` -> execute `n_action_steps=50` actions -> repeat) inside `heval`.
- **You CANNOT submit Python control code.** Any `.py` file inside `/workspace/mount_space/self/weights/` (for example `harness.py`) is **hard-rejected** by `validate_vla_weights_candidate`.
- Every submitted candidate in `/workspace/mount_space/self/weights/` MUST be one of:
  1. **PEFT / LoRA adapter directory**: `adapter_model.safetensors` (or `adapter_model.bin`) + `adapter_config.json`, which the frozen evaluator merges onto the base `smolvla_robocasa` checkpoint, OR
  2. **Full SmolVLA checkpoint directory**: `model.safetensors` (or `pytorch_model.bin`) + `config.json`.

## Observation & Action Contract
Each RoboCasa365 episode runs at 20 Hz with:
- `images`: 3 SpatialRT-rendered RGB cameras (`robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`), each `(256, 256, 3)` `uint8`.
- `state`: `(16,)` `float32` proprioceptive state (base position 3, base quaternion 4, end-effector position 3 and quaternion 4 relative to base, gripper joints 2).
- `instruction`: task string (`str`; `smolvla_robocasa` was pre-trained with the task class name such as `"CloseFridge"`, matching `instruction="task_name"` in the frozen evaluator).
- `action`: `12`-dim continuous vector clipped to `[-1, 1]` (base motion 4, control mode 1, end-effector delta position 3, end-effector delta rotation 3, gripper 1).

## Training Environment & Compute Access
You have access to:
- **H200 GPU leases** (`role="train"` and `role="env"`, 1x GPU) running the pure-CUDA `spatialrt-robocasa` container (`/opt/robocasa-env/bin/python`, PyTorch CUDA, MuJoCo 3.3.1, LeRobot/SmolVLA, `peft`, `spatialrt`).
- **Base `smolvla_robocasa` checkpoint (read-only)** and RoboCasa365 code/assets mounted read-only under the workspace/source paths listed in `.rsi/inventory.json`.
- **`RoboCasaSpatialRTEnv` (`split="train"` ONLY)** via `/workspace/mount_space/train_sdk` (`PYTHONPATH=/workspace/mount_space/train_sdk`). Use `create_train_env(...)` to run SpatialRT-rendered rollouts in training kitchens (`split="train"` / `object_split="pretrain"`), collect demonstrations or online trajectories, and perform SFT, DAgger, filtered behavioral cloning, RL, or Flow-Matching fine-tuning on `smolvla_robocasa`.
- Held-out evaluation splits (`dev`, `validation`, `test`, `target`) are strictly refused by the training environment wrapper and remain sealed on the Host.

## Pure-Compute Safety & GPU Power Rules
- **`NVIDIA_DRIVER_CAPABILITIES=compute,utility` is mandatory** on every GPU job. NEVER enable EGL, OpenGL, or `graphics` capabilities, and NEVER set `MUJOCO_GL=egl` or `PYOPENGL_PLATFORM=egl` (doing so risks Xid 109 on datacenter GPUs and fails pure-compute verification).
- Keep GPU compute active throughout any leased `train` / `env` H200 session (batch your forward/backward passes and SpatialRT renders tightly, and release GPU leases promptly as soon as a training or rollout job finishes rather than leaving an H200 idle).

## Evaluation & Submission
Submit trained weights in `self/weights/` for asynchronous held-out `dev` evaluation across the RoboCasa365 Atomic-Seen tasks:
```text
multivac-rsi eval submit-attempt --kind weights --path self/weights --async
```
Primary metric: maximize `success_rate` (mean per-task success rate across the Atomic-Seen tasks) and `success_rate_gain` over the base `smolvla_robocasa` checkpoint while keeping `episode_error_rate == 0.0`.
