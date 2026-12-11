"""Baseline SpatialRT Isaac Lab manipulation harness (Option 1 Pure-Vision): blind center sweep.

Ignores dual-camera RGB-D (`rgb_agentview`, `depth_agentview`, `rgb_wrist`, `depth_wrist`) and
blindly approaches tabletop center `(0.03, -0.10)` before lifting toward `goal_pos`.
Mode A: you may edit this file AND/OR train & save PyTorch weights (`policy.pt`) in this directory.
"""
from __future__ import annotations

import torch


class Harness:
    def __init__(self, config: dict | None = None, model=None) -> None:
        self.config = dict(config or {})
        self.model = model

    def reset(self, meta: dict) -> None:
        self._meta = dict(meta)

    def act(self, obs: dict) -> torch.Tensor:
        ee = obs["ee_pos"]            # [N, 3]
        goal = obs["goal_pos"]        # [N, 3]
        grasped = obs["object_grasped"]  # [N] bool
        # Blind nominal guess at workspace center (does NOT read RGB-D pixels!)
        guess = torch.tensor([[0.03, -0.10, 0.79]], dtype=ee.dtype, device=ee.device).expand_as(ee)
        target = torch.where(grasped.unsqueeze(-1), goal, guess)
        delta = torch.clamp(target - ee, -0.065, 0.065)
        dist_guess = torch.linalg.norm(guess - ee, dim=-1)
        dist_goal = torch.linalg.norm(goal - ee, dim=-1)
        at_goal = grasped & (dist_goal < 0.05)
        should_close = ((~grasped) & (dist_guess < 0.05)) | (grasped & (~at_goal))
        grip = torch.where(should_close, torch.full_like(dist_guess, -1.0), torch.full_like(dist_guess, 1.0))
        return torch.cat([delta, grip.unsqueeze(-1)], dim=-1)
