# Agent Protocol — SpatialRT Isaac Lab Manipulation

1. Inspect `self/harness/harness.py` (baseline reach-only controller).
2. Optionally collect train-split trajectories or online RL group rollouts via `multivac-spatialrt-collect --track isaaclab --split train --policy self/harness --out /tmp/train_manip`.
3. Improve `self/harness/harness.py` (or train `policy.pt`) to reliably approach, grasp, lift, transport, and release/place the target cube across both tabletop and elevated goals.
4. Submit via `multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async`.
