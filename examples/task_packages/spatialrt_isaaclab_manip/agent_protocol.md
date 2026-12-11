# SpatialRT Isaac Lab Manipulation Agent Protocol

1. Edit `/workspace/mount_space/self/harness/harness.py` (and optionally save trained PyTorch visual policy weights to `self/harness/policy.pt` / `harness.json`).
2. For local data collection, proxy validation, or neural visual policy training (BC/DAgger/PPO/GRPO), lease a `train` GPU worker and use `PYTHONPATH=/workspace/mount_space/train_sdk` with `split="train"` ONLY (held-out `dev`/`validation`/`test` splits are strictly refused by the collector).
3. Submit candidates for held-out `dev` evaluation (128 nominal + 128 elevated-goal episodes on a leased pure-compute H200):
   `multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async`
4. Primary objective: maximize `success_rate` (average of `nominal_success_rate` and `elevated_goal_sr`) and `grasp_rate` while maintaining `episode_error_rate == 0.0`.
