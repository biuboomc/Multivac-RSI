# SpatialRT RoboCasa365 VLA Task Package (Option A — Weights-Only)

Real **RoboCasa365 Atomic-Seen** kitchen manipulation evaluated through a **frozen `SmolVLAPolicy` inference shell** on **pure-CUDA SpatialRT rendering** (CPU MuJoCo physics + GPU SpatialRT ray tracing; zero EGL, zero OpenGL, zero Xid 109).

Unlike policy-harness tasks, this package enforces **`candidate_kind="weights"`**:
- The outer RSI Agent trains `lerobot/smolvla_robocasa` weights (PEFT/LoRA adapter or full SmolVLA checkpoint) on H200 `train` GPU leases using `RoboCasaSpatialRTEnv` (`split="train"` only).
- Any `.py` file inside `self/weights/` is strictly rejected by `validate_vla_weights_candidate`.
- Held-out evaluation runs on standard platform `Role.HEVAL` pure-compute H200 GPU leases (`REQUIRED_DEVICES = ()`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`), reporting per-task `success_rate` rows validated by `multivac_rsi.eval_broker.per_task_rows`.
