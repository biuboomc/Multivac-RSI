"""Baseline SpatialRT Nav3D harness (Option 1 Pure-Vision): naive straight-line goal pursuit.

Ignores RGB-D camera observations (`obs["rgbd"]`) and flies directly toward `rel_goal`,
causing collisions with corridor pillars and counterfactual road barriers.
Mode A: you may edit this file AND/OR train & save PyTorch weights (`policy.pt`) in this directory.
"""
from __future__ import annotations

import torch


class Harness:
    def __init__(self, config: dict | None = None, model=None) -> None:
        self.config = dict(config or {})
        self.model = model
        self.step_gain = float(self.config.get("step_gain", 0.34))

    def reset(self, meta: dict) -> None:
        self._meta = dict(meta)

    def act(self, obs: dict) -> torch.Tensor:
        rel = obs["rel_goal"]  # [N, 3]
        dist = torch.linalg.norm(rel, dim=-1, keepdim=True).clamp(min=1e-6)
        direction = rel / dist
        step = direction * torch.minimum(dist, torch.full_like(dist, self.step_gain))
        desired_yaw = torch.atan2(rel[:, 1], rel[:, 0])
        dyaw = torch.clamp(desired_yaw - obs["yaw"], -0.45, 0.45).unsqueeze(-1)
        return torch.cat([step, dyaw], dim=-1)
