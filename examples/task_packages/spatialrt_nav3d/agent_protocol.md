# Agent Protocol — SpatialRT Nav3D

1. Inspect `self/harness/harness.py` (baseline direct-to-goal controller).
2. Optionally collect train-split trajectories or online RL group rollouts using `multivac-spatialrt-collect --track nav3d --split train --policy self/harness --out /tmp/train_data`.
3. Improve `self/harness/harness.py` (or train `policy.pt` and load it inside `Harness`) so the agent navigates accurately under both nominal corridors and `WorldMutator` counterfactual obstacles.
4. Submit via `multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async`.
