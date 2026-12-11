"""Baseline SpatialRT Isaac Lab manipulation harness: coarse reach without staged lift/release."""
from __future__ import annotations

import torch


class Harness:
    def __init__(self, config: dict | None = None, model=None) -> None:
        self.config = dict(config or {})
        self.model = model

    def reset(self, meta: dict) -> None:
        self._meta = dict(meta)

    def act(self, obs: dict) -> torch.Tensor:
        ee = obs["ee_pos"]
        obj = obs["obj_pos"]
        grasped = obs["object_grasped"]
        goal = obs["goal_pos"]
        # Naive baseline: moves straight toward object, grasps, drags directly to goal without lifting or opening cleanly
        target = torch.where(grasped.unsqueeze(-1), goal, obj)
        delta = torch.clamp(target - ee, -0.06, 0.06)
        dist_obj = torch.linalg.norm(obj - ee, dim=-1)
        grip = torch.where((dist_obj < 0.05) | grasped, torch.full_like(dist_obj, -1.0), torch.full_like(dist_obj, 1.0))
        return torch.cat([delta, grip.unsqueeze(-1)], dim=-1)
