# SpatialRT Nav3D Agent Protocol

1. Edit `/workspace/mount_space/self/harness/harness.py` (and optionally save trained PyTorch weights to `self/harness/policy.pt` / `harness.json`).
2. For local data collection, proxy validation, or neural policy training (BC/DAgger/PPO/GRPO), lease a `train` GPU worker and use `PYTHONPATH=/workspace/mount_space/train_sdk` with `split="train"` ONLY (held-out `dev`/`validation`/`test` splits are strictly refused by the collector).
3. Submit candidates for held-out `dev` evaluation (128 nominal + 128 counterfactual episodes on a leased pure-compute H200):
   `multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async`
4. Primary objective: maximize `success_rate` (average of `nominal_success_rate` and `counterfactual_sr`) while maintaining `episode_error_rate == 0.0` and low `collision_rate`.
