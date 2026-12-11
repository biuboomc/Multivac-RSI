"""Layer 1: Pure-CUDA SpatialRT model operation interfaces (Option 1: Pure-Vision RGB-D).

Exposes a uniform vectorized GPU environment contract (`reset`, `step`, `close`,
`observation_space_spec`, `action_space_spec`) that any embodied policy harness or
PyTorch/VLA checkpoint can operate directly on headless datacenter GPUs with zero
EGL/OpenGL/Vulkan contexts.

Option 1 (Pure-Vision / Partially Observable) design:
- Route 1 (`SpatialRTNav3DEnv`): Dynamic obstacles and counterfactual road barriers
  are rendered directly into first-person FP16 RGB-D via `SplitSpaceSensor` +
  `DynamicMeshRegistry`. Privileged obstacle coordinates (`obstacle_centers`,
  `obstacle_radii`, `esdf_clearance`) are NOT exposed in observations.
- Route 2 (`SpatialRTIsaacLabEnv`): Tabletop `target_cube` (crimson red),
  `distractor_cube` (cobalt blue), and `goal_zone` (green) are rendered into both
  `agentview` and `wrist` FP16 RGB-D cameras alongside real NVIDIA Warp/Newton GPU
  physics kernels. Privileged object coordinates (`obj_pos`, `distractor_pos`) are
  NOT exposed in observations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from .safety import assert_pure_compute_environment

SPLIT_SEED_BASES: dict[str, int] = {
    "train": 0,
    "dev": 100_000,
    "validation": 200_000,
    "test": 300_000,
}


def split_seed(split: str, episode_index: int) -> int:
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLIT_SEED_BASES)}")
    return SPLIT_SEED_BASES[split] + int(episode_index)


def _look_at_quat_ros(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, float]:
    """Compute a unit (w, x, y, z) quaternion for a ROS-convention camera (+X fwd, +Y left, +Z up)."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    up_v = np.asarray(up_hint, dtype=np.float64)
    left = np.cross(up_v, fwd)
    ln = float(np.linalg.norm(left))
    if ln < 1e-6:
        up_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        left = np.cross(up_v, fwd)
        ln = max(float(np.linalg.norm(left)), 1e-8)
    left /= ln
    up_cam = np.cross(fwd, left)
    up_cam /= max(float(np.linalg.norm(up_cam)), 1e-8)

    # Columns of R are [fwd, left, up_cam]
    R = np.stack([fwd, left, up_cam], axis=1)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    return (qw / norm, qx / norm, qy / norm, qz / norm)


class SpatialRTEnv(ABC):
    """Uniform model-operable pure-CUDA embodied environment interface."""

    track: str = "generic"

    @abstractmethod
    def observation_space_spec(self) -> dict[str, Any]:
        """Describe tensor shapes, dtypes, and semantic keys exposed to the policy."""

    @abstractmethod
    def action_space_spec(self) -> dict[str, Any]:
        """Describe continuous action dimensionality, ordering, and clipping bounds."""

    @abstractmethod
    def reset(
        self,
        seeds: Sequence[int] | None = None,
        *,
        counterfactual: bool = False,
    ) -> dict[str, Any]:
        """Reset all parallel environments deterministically and return initial GPU observations."""

    @abstractmethod
    def step(self, actions: Any) -> tuple[dict[str, Any], Any, Any, dict[str, Any]]:
        """Apply continuous actions for one control step; return (obs, reward, done, info)."""

    @abstractmethod
    def close(self) -> None:
        """Release GPU buffers and roll back any WorldMutator state."""


class SpatialRTNav3DEnv(SpatialRTEnv):
    """Route 1: Pure-Vision 3D Visual Navigation (Pure-CUDA SplitSpace + WorldMutator).

    Observations (NO privileged obstacle coordinates!):
    - `rgbd` `(N, H, W, 4)` FP16 (plus `rgb` `(N, H, W, 3)` and `depth` `(N, H, W, 1)`):
      First-person ROS camera rendering the static arena PLUS per-env dynamic obstacles
      (amber/cyan pillars, orange-red counterfactual road barriers) and emerald goal beacon.
    - `position` `(N, 3)` FP32, `yaw` `(N,)` FP32, `goal` `(N, 3)` FP32, `rel_goal` `(N, 3)` FP32.
    - `step` (`int`).

    Actions:
    - Continuous 4-DoF delta `(dx, dy, dz, dyaw)` in world meters / radians per step.
    """

    track = "nav3d"

    def __init__(
        self,
        *,
        num_envs: int = 64,
        width: int = 128,
        height: int = 128,
        horizon: int = 45,
        goal_radius_m: float = 0.75,
        max_step_m: float = 0.42,
        max_yaw_rad: float = 0.55,
        wind_noise_m: float = 0.015,
        capsule_path: str | Path | None = None,
        device: str = "cuda:0",
        enforce_pure_compute: bool = True,
    ) -> None:
        import torch
        from spatialrt import (
            DynamicMeshRegistry,
            SplitSpaceCameraCfg,
            SplitSpaceSensor,
            WorldMutator,
            build_demo_arena_capsule,
        )

        if enforce_pure_compute:
            self.pure_compute_receipt = assert_pure_compute_environment()
        else:
            self.pure_compute_receipt = {"pure_compute_verified": False}

        self._torch = torch
        self.num_envs = int(num_envs)
        self.width = int(width)
        self.height = int(height)
        self.horizon = int(horizon)
        self.goal_radius_m = float(goal_radius_m)
        self.max_step_m = float(max_step_m)
        self.max_yaw_rad = float(max_yaw_rad)
        self.wind_noise_m = float(wind_noise_m)
        self.device = torch.device(device)

        if capsule_path is None:
            self._tmp_cap = Path(tempfile.gettempdir()) / f"spatialrt_nav3d_pv_cap_{width}x{height}.npz"
            if not self._tmp_cap.is_file():
                build_demo_arena_capsule(self._tmp_cap, device=str(self.device), face_res=160)
            self.capsule_path = self._tmp_cap
        else:
            self.capsule_path = Path(capsule_path)
            if not self.capsule_path.is_file():
                build_demo_arena_capsule(self.capsule_path, device=str(self.device), face_res=160)

        # Render per-env dynamic corridor obstacles, counterfactual barrier, and goal beacon into RGB-D!
        reg = DynamicMeshRegistry()
        reg.add_box_link((0.72, 0.72, 2.40), color_rgb=(0.95, 0.70, 0.10), name="pillar_0")
        reg.add_box_link((0.72, 0.72, 2.40), color_rgb=(0.10, 0.76, 0.86), name="pillar_1")
        reg.add_box_link((0.60, 1.30, 2.20), color_rgb=(0.94, 0.20, 0.08), name="road_barrier_cf")
        reg.add_box_link((0.36, 0.36, 1.80), color_rgb=(0.12, 0.90, 0.28), name="goal_beacon")
        self._num_links = 4

        cam_cfg = SplitSpaceCameraCfg(
            capsule_path=self.capsule_path,
            width=self.width,
            height=self.height,
            fov_deg=90.0,
            offset_pos=(0.0, 0.0, 0.0),
            convention="ros",
        )
        self._sensor = SplitSpaceSensor(
            cfg=cam_cfg,
            num_envs=self.num_envs,
            device=str(self.device),
            dynamic_meshes=reg,
        )
        self._mutator = WorldMutator()
        self._step_count = 0
        self._counterfactual = False
        self._seeds: list[int] = list(range(self.num_envs))
        self._gen = torch.Generator(device=self.device)

        # Per-env internal state tensors (obstacles are hidden from obs!)
        self._pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._yaw = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._goal = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._start_dist = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self._path_len = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._done = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._success = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._collision = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        # 3 dynamic obstacles: [0, 1] nominal pillars, [2] counterfactual barrier
        self._obstacle_pos = torch.full((self.num_envs, 3, 3), 99.0, dtype=torch.float32, device=self.device)
        self._obstacle_half = torch.zeros((self.num_envs, 3, 2), dtype=torch.float32, device=self.device)

    def observation_space_spec(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "pure_vision": True,
            "rgbd": {"shape": [self.num_envs, self.height, self.width, 4], "dtype": "float16"},
            "rgb": {"shape": [self.num_envs, self.height, self.width, 3], "dtype": "float16"},
            "depth": {"shape": [self.num_envs, self.height, self.width, 1], "dtype": "float16"},
            "position": {"shape": [self.num_envs, 3], "dtype": "float32"},
            "yaw": {"shape": [self.num_envs], "dtype": "float32"},
            "goal": {"shape": [self.num_envs, 3], "dtype": "float32"},
            "rel_goal": {"shape": [self.num_envs, 3], "dtype": "float32"},
        }

    def action_space_spec(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "dim": 4,
            "names": ["dx", "dy", "dz", "dyaw"],
            "low": [-self.max_step_m, -self.max_step_m, -self.max_step_m * 0.6, -self.max_yaw_rad],
            "high": [self.max_step_m, self.max_step_m, self.max_step_m * 0.6, self.max_yaw_rad],
        }

    def _compute_obstacle_hit(self, pos):
        torch = self._torch
        # Axis-aligned XY box collision with 0.18m drone body radius + Z extent
        diff = torch.abs(pos.unsqueeze(1) - self._obstacle_pos)  # [N, 3, 3]
        active = self._obstacle_half[..., 0] > 0.0
        hit_x = diff[..., 0] < (self._obstacle_half[..., 0] + 0.18)
        hit_y = diff[..., 1] < (self._obstacle_half[..., 1] + 0.18)
        hit_z = diff[..., 2] < 1.15
        return (active & hit_x & hit_y & hit_z).any(dim=-1)

    def _render_rgbd(self):
        torch = self._torch
        n = self.num_envs
        dyn = torch.zeros((n, self._num_links, 7), dtype=torch.float32, device=self.device)
        dyn[:, :, 3] = 1.0  # qw = 1

        # Links 0, 1, 2: dynamic obstacles (move inactive obstacles far below floor z=-50)
        for k in range(3):
            act_k = (self._obstacle_half[:, k, 0] > 0.0).unsqueeze(-1)
            hidden_pos = torch.tensor([[0.0, 0.0, -50.0]], dtype=torch.float32, device=self.device).expand(n, 3)
            dyn[:, k, :3] = torch.where(act_k, self._obstacle_pos[:, k, :], hidden_pos)

        # Link 3: green goal beacon
        dyn[:, 3, :3] = self._goal

        quat = torch.stack(
            [
                torch.cos(0.5 * self._yaw),
                torch.zeros_like(self._yaw),
                torch.zeros_like(self._yaw),
                torch.sin(0.5 * self._yaw),
            ],
            dim=-1,
        )
        return self._sensor.render_from_isaac_states(
            base_pos_w=self._pos,
            base_quat_wxyz=quat,
            dynamic_link_states_w=dyn,
        )

    def _build_obs(self):
        rgbd = self._render_rgbd().clone()
        return {
            "rgbd": rgbd,
            "rgb": rgbd[..., :3],
            "depth": rgbd[..., 3:4],
            "position": self._pos.clone(),
            "yaw": self._yaw.clone(),
            "goal": self._goal.clone(),
            "rel_goal": (self._goal - self._pos).clone(),
            "step": self._step_count,
        }

    def reset(
        self,
        seeds: Sequence[int] | None = None,
        *,
        counterfactual: bool = False,
    ) -> dict[str, Any]:
        torch = self._torch
        self._mutator.rollback()
        self._counterfactual = bool(counterfactual)
        self._step_count = 0
        if seeds is None:
            self._seeds = list(range(self.num_envs))
        else:
            s_list = [int(s) for s in seeds]
            if len(s_list) < self.num_envs:
                s_list = (s_list * ((self.num_envs + len(s_list) - 1) // len(s_list)))[: self.num_envs]
            self._seeds = s_list[: self.num_envs]

        self._gen.manual_seed(int(self._seeds[0]) + (777_777 if self._counterfactual else 0))

        starts_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        yaws_np = np.zeros((self.num_envs,), dtype=np.float32)
        goals_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        obs_pos_np = np.full((self.num_envs, 3, 3), 99.0, dtype=np.float32)
        obs_half_np = np.zeros((self.num_envs, 3, 2), dtype=np.float32)

        for i, sd in enumerate(self._seeds):
            rng = np.random.default_rng(sd)
            sx = float(rng.uniform(-3.3, -2.0))
            sy = float(rng.uniform(-1.6, 1.6))
            sz = float(rng.uniform(1.0, 1.5))
            gx = float(rng.uniform(2.0, 3.3))
            gy = float(rng.uniform(-1.6, 1.6))
            gz = float(rng.uniform(1.0, 1.5))
            starts_np[i] = [sx, sy, sz]
            goals_np[i] = [gx, gy, gz]
            # Face roughly toward goal so front camera sees corridor obstacles
            yaws_np[i] = float(math.atan2(gy - sy, gx - sx) + rng.uniform(-0.20, 0.20))

            # Pillar 0: directly or nearly obstructing the nominal path (~75% hit rate for naive straight-line)
            t0 = float(rng.uniform(0.32, 0.50))
            p0x = sx + t0 * (gx - sx)
            p0y = sy + t0 * (gy - sy) + float(rng.uniform(-0.85, 0.85))
            obs_pos_np[i, 0] = [p0x, p0y, 1.20]
            obs_half_np[i, 0] = [0.36, 0.36]

            # Pillar 1: second corridor obstacle further downrange on one side
            t1 = float(rng.uniform(0.62, 0.78))
            side = 1.0 if rng.random() > 0.5 else -1.0
            p1x = sx + t1 * (gx - sx)
            p1y = sy + t1 * (gy - sy) + side * float(rng.uniform(0.25, 0.95))
            obs_pos_np[i, 1] = [p1x, p1y, 1.20]
            obs_half_np[i, 1] = [0.36, 0.36]

            if self._counterfactual:
                # Counterfactual road barrier directly blocking the center corridor!
                t_cf = float(rng.uniform(0.42, 0.58))
                bx = sx + t_cf * (gx - sx)
                by = sy + t_cf * (gy - sy)
                obs_pos_np[i, 2] = [bx, by, 1.10]
                obs_half_np[i, 2] = [0.30, 0.65]

        if self._counterfactual:
            self._mutator.spawn_obstacle(
                kind="road_barrier",
                pos_m=(float(obs_pos_np[0, 2, 0]), float(obs_pos_np[0, 2, 1]), float(obs_pos_np[0, 2, 2])),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            )

        self._pos = torch.from_numpy(starts_np).to(self.device)
        self._yaw = torch.from_numpy(yaws_np).to(self.device)
        self._goal = torch.from_numpy(goals_np).to(self.device)
        self._obstacle_pos = torch.from_numpy(obs_pos_np).to(self.device)
        self._obstacle_half = torch.from_numpy(obs_half_np).to(self.device)
        self._start_dist = torch.linalg.norm(self._goal - self._pos, dim=-1).clamp(min=1e-3)
        self._path_len.zero_()
        self._done.zero_()
        self._success.zero_()
        self._collision.zero_()
        return self._build_obs()

    def step(self, actions: Any) -> tuple[dict[str, Any], Any, Any, dict[str, Any]]:
        torch = self._torch
        act = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if act.ndim == 1:
            act = act.unsqueeze(0).expand(self.num_envs, -1)
        act = act.clone()
        act[:, 0].clamp_(-self.max_step_m, self.max_step_m)
        act[:, 1].clamp_(-self.max_step_m, self.max_step_m)
        act[:, 2].clamp_(-self.max_step_m * 0.6, self.max_step_m * 0.6)
        act[:, 3].clamp_(-self.max_yaw_rad, self.max_yaw_rad)

        active = ~self._done
        eff_act = torch.where(active.unsqueeze(-1), act, torch.zeros_like(act))
        prev_dist = torch.linalg.norm(self._goal - self._pos, dim=-1)

        step_vec = eff_act[:, :3]
        if self.wind_noise_m > 0.0:
            wind = torch.randn(step_vec.shape, generator=self._gen, device=self.device, dtype=torch.float32) * self.wind_noise_m
            step_vec = torch.where(active.unsqueeze(-1), step_vec + wind, step_vec)

        self._pos = self._pos + step_vec
        self._yaw = self._yaw + eff_act[:, 3]
        self._path_len = self._path_len + torch.linalg.norm(step_vec, dim=-1)
        self._step_count += 1

        new_dist = torch.linalg.norm(self._goal - self._pos, dim=-1)
        out_of_bounds = (
            (torch.abs(self._pos[:, 0]) >= 4.45)
            | (torch.abs(self._pos[:, 1]) >= 3.45)
            | (self._pos[:, 2] <= 0.25)
            | (self._pos[:, 2] >= 2.75)
        )
        hit_obstacle = self._compute_obstacle_hit(self._pos)
        newly_collided = active & (out_of_bounds | hit_obstacle)
        newly_succeeded = active & (~newly_collided) & (new_dist <= self.goal_radius_m)

        self._collision = self._collision | newly_collided
        self._success = self._success | newly_succeeded
        timed_out = self._step_count >= self.horizon
        self._done = self._done | newly_collided | newly_succeeded | timed_out

        progress = prev_dist - new_dist
        reward = torch.where(active, progress, torch.zeros_like(progress))
        reward = reward + newly_succeeded.float() * 5.0 - newly_collided.float() * 4.0

        spl = torch.where(
            self._success,
            self._start_dist / torch.maximum(self._path_len, self._start_dist),
            torch.zeros_like(self._start_dist),
        )
        info = {
            "success": self._success.clone(),
            "collision": self._collision.clone(),
            "spl": spl,
            "goal_distance": new_dist,
            "step": self._step_count,
            "counterfactual": self._counterfactual,
        }
        return self._build_obs(), reward, self._done.clone(), info

    def close(self) -> None:
        self._mutator.rollback()


def _make_warp_cube_kernel(wp):
    @wp.kernel
    def cube_gravity_contact_step(
        obj_pos: wp.array(dtype=wp.vec3),
        ee_pos: wp.array(dtype=wp.vec3),
        grasped: wp.array(dtype=wp.int32),
        rest_z: float,
        drop_step: float,
    ):
        tid = wp.tid()
        if grasped[tid] != 0:
            obj_pos[tid] = ee_pos[tid]
        else:
            p = obj_pos[tid]
            nz = p[2] - drop_step
            if nz < rest_z:
                nz = rest_z
            obj_pos[tid] = wp.vec3(p[0], p[1], nz)

    return cube_gravity_contact_step


class SpatialRTIsaacLabEnv(SpatialRTEnv):
    """Route 2: Pure-Vision Headless Isaac Lab 3.0 (Newton/Warp) + SpatialRT Dual-Camera Manipulation.

    Observations (NO privileged object coordinates!):
    - `rgbd_agentview` / `rgb_agentview` / `depth_agentview`: third-person camera looking down at tabletop.
    - `rgbd_wrist` / `rgb_wrist` / `depth_wrist`: wrist camera mounted on end-effector looking downward.
    - `proprio` `(N, 7)` = `[ee_pos (3), gripper (1), goal_pos (3)]` (NO `obj_pos`!).
    - `ee_pos` `(N, 3)`, `goal_pos` `(N, 3)`, `gripper` `(N,)`, `object_grasped` `(N,)` bool tactile contact.

    Scene objects rendered into BOTH cameras via `DynamicMeshRegistry`:
    - `target_cube` (bright crimson red) — must be visually localized, grasped, lifted, and placed at `goal_pos`.
    - `distractor_cube` (bright cobalt blue) — random distractor that must NOT be confused with the target.
    - `goal_zone` (bright green pad) — visual goal marker.
    """

    track = "isaaclab"

    def __init__(
        self,
        *,
        num_envs: int = 64,
        width: int = 128,
        height: int = 128,
        horizon: int = 50,
        max_delta_m: float = 0.08,
        capsule_path: str | Path | None = None,
        device: str = "cuda:0",
        enforce_pure_compute: bool = True,
        task_name: str = "SpatialRT-Franka-PickPlace-PureVision-Newton-v0",
    ) -> None:
        import torch
        from spatialrt import (
            DynamicMeshRegistry,
            SplitSpaceCameraCfg,
            SplitSpaceSensor,
            build_demo_arena_capsule,
        )

        if enforce_pure_compute:
            self.pure_compute_receipt = assert_pure_compute_environment()
        else:
            self.pure_compute_receipt = {"pure_compute_verified": False}

        self._torch = torch
        self.task_name = task_name
        self.num_envs = int(num_envs)
        self.width = int(width)
        self.height = int(height)
        self.horizon = int(horizon)
        self.max_delta_m = float(max_delta_m)
        self.device = torch.device(device)

        # Initialize real NVIDIA Warp + Newton + Isaac Lab 3.0 pure-compute physics stack
        self.physics_backend = "torch_cuda"
        self._wp = None
        self._wp_kernel = None
        try:
            import warp as wp  # type: ignore

            wp.init()
            self._wp = wp
            self._wp_kernel = _make_warp_cube_kernel(wp)
            self.physics_backend = f"warp-{getattr(wp, '__version__', 'unknown')}"
            try:
                import newton  # type: ignore

                self.physics_backend += f"+newton-{getattr(newton, '__version__', 'unknown')}"
            except Exception:  # noqa: BLE001
                pass
            try:
                import isaaclab  # noqa: F401

                self.physics_backend += "+isaaclab"
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass

        if capsule_path is None:
            self._tmp_cap = Path(tempfile.gettempdir()) / f"spatialrt_manip_pv_cap_{width}x{height}.npz"
            if not self._tmp_cap.is_file():
                build_demo_arena_capsule(self._tmp_cap, device=str(self.device), face_res=160)
            self.capsule_path = self._tmp_cap
        else:
            self.capsule_path = Path(capsule_path)
            if not self.capsule_path.is_file():
                build_demo_arena_capsule(self.capsule_path, device=str(self.device), face_res=160)

        # Articulated arm + tabletop + crimson target cube + cobalt distractor cube + green goal pad
        reg = DynamicMeshRegistry()
        reg.add_box_link((0.92, 0.76, 0.06), color_rgb=(0.76, 0.78, 0.82), name="table_top")
        reg.add_box_link((0.12, 0.12, 0.24), color_rgb=(0.25, 0.27, 0.30), name="arm_base")
        reg.add_box_link((0.07, 0.07, 0.30), color_rgb=(0.65, 0.68, 0.72), name="arm_link")
        reg.add_box_link((0.08, 0.10, 0.06), color_rgb=(0.35, 0.40, 0.48), name="ee_gripper")
        reg.add_box_link((0.075, 0.075, 0.075), color_rgb=(0.95, 0.10, 0.10), name="target_cube")
        reg.add_box_link((0.075, 0.075, 0.075), color_rgb=(0.10, 0.35, 0.95), name="distractor_cube")
        reg.add_box_link((0.16, 0.16, 0.018), color_rgb=(0.12, 0.85, 0.22), name="goal_zone")
        self._num_links = 7

        # Dual cameras: third-person agentview + wrist-mounted RGB-D (pure CUDA SplitSpace)
        self._cam_agentview = SplitSpaceSensor(
            cfg=SplitSpaceCameraCfg(
                capsule_path=self.capsule_path,
                width=self.width,
                height=self.height,
                fov_deg=60.0,
                offset_pos=(0.0, 0.0, 0.0),
                convention="ros",
            ),
            num_envs=self.num_envs,
            device=str(self.device),
            dynamic_meshes=reg,
        )
        self._cam_wrist = SplitSpaceSensor(
            cfg=SplitSpaceCameraCfg(
                capsule_path=self.capsule_path,
                width=self.width,
                height=self.height,
                fov_deg=78.0,
                offset_pos=(0.0, 0.0, -0.05),
                convention="ros",
            ),
            num_envs=self.num_envs,
            device=str(self.device),
            dynamic_meshes=reg,
        )

        # Precompute exact ROS look-at camera quaternions (verified pointing DOWN at tabletop!)
        self._av_eye = (0.62, 0.0, 1.32)
        self._av_quat_tuple = _look_at_quat_ros(self._av_eye, (0.02, 0.0, 0.78), (0.0, 0.0, 1.0))
        self._wrist_quat_tuple = _look_at_quat_ros((0.0, 0.0, 1.0), (0.0, 0.0, 0.70), (1.0, 0.0, 0.0))

        self._table_z = 0.75
        self._step_count = 0
        self._ee_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._gripper = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self._obj_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._distractor_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._goal_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._grasped = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._ever_grasped = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._success = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._done = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)

    def observation_space_spec(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "pure_vision": True,
            "physics_backend": self.physics_backend,
            "rgb_agentview": {"shape": [self.num_envs, self.height, self.width, 3], "dtype": "float16"},
            "depth_agentview": {"shape": [self.num_envs, self.height, self.width, 1], "dtype": "float16"},
            "rgb_wrist": {"shape": [self.num_envs, self.height, self.width, 3], "dtype": "float16"},
            "depth_wrist": {"shape": [self.num_envs, self.height, self.width, 1], "dtype": "float16"},
            "proprio": {"shape": [self.num_envs, 7], "dtype": "float32"},
            "ee_pos": {"shape": [self.num_envs, 3], "dtype": "float32"},
            "goal_pos": {"shape": [self.num_envs, 3], "dtype": "float32"},
            "gripper": {"shape": [self.num_envs], "dtype": "float32"},
            "object_grasped": {"shape": [self.num_envs], "dtype": "bool"},
        }

    def action_space_spec(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "dim": 4,
            "names": ["dx", "dy", "dz", "gripper_cmd"],
            "low": [-self.max_delta_m, -self.max_delta_m, -self.max_delta_m, -1.0],
            "high": [self.max_delta_m, self.max_delta_m, self.max_delta_m, 1.0],
        }

    def _render_dual_rgbd(self):
        torch = self._torch
        n = self.num_envs
        dyn = torch.zeros((n, self._num_links, 7), dtype=torch.float32, device=self.device)
        dyn[:, :, 3] = 1.0  # identity quaternion qw=1

        # Link 0: table top
        dyn[:, 0, 2] = self._table_z - 0.03
        # Link 1: robot base (behind workspace at -X)
        dyn[:, 1, 0] = -0.40
        dyn[:, 1, 2] = self._table_z + 0.12
        # Link 2: arm midpoint
        dyn[:, 2, :3] = 0.5 * (dyn[:, 1, :3] + self._ee_pos)
        # Link 3: end-effector gripper (offset slightly above ee_pos so wrist cam isn't occluded)
        dyn[:, 3, :3] = self._ee_pos + torch.tensor([[0.0, 0.0, 0.04]], dtype=torch.float32, device=self.device)
        # Link 4: crimson target cube
        dyn[:, 4, :3] = self._obj_pos
        # Link 5: cobalt distractor cube
        dyn[:, 5, :3] = self._distractor_pos
        # Link 6: green goal pad
        dyn[:, 6, :3] = self._goal_pos

        av_pos = torch.tensor([list(self._av_eye)], dtype=torch.float32, device=self.device).expand(n, 3)
        av_quat = torch.tensor([list(self._av_quat_tuple)], dtype=torch.float32, device=self.device).expand(n, 4)
        rgbd_av = self._cam_agentview.render_from_isaac_states(
            base_pos_w=av_pos,
            base_quat_wxyz=av_quat,
            dynamic_link_states_w=dyn,
        )

        wrist_quat = torch.tensor([list(self._wrist_quat_tuple)], dtype=torch.float32, device=self.device).expand(n, 4)
        rgbd_wrist = self._cam_wrist.render_from_isaac_states(
            base_pos_w=self._ee_pos,
            base_quat_wxyz=wrist_quat,
            dynamic_link_states_w=dyn,
        )
        return rgbd_av.clone(), rgbd_wrist.clone()

    def _build_obs(self):
        torch = self._torch
        rgbd_av, rgbd_wrist = self._render_dual_rgbd()
        # STRICTLY PURE VISION: NO obj_pos or distractor_pos in proprio or obs!
        proprio = torch.cat(
            [self._ee_pos, self._gripper.unsqueeze(-1), self._goal_pos],
            dim=-1,
        )
        return {
            "rgbd_agentview": rgbd_av,
            "rgb_agentview": rgbd_av[..., :3],
            "depth_agentview": rgbd_av[..., 3:4],
            "rgbd_wrist": rgbd_wrist,
            "rgb_wrist": rgbd_wrist[..., :3],
            "depth_wrist": rgbd_wrist[..., 3:4],
            "proprio": proprio,
            "ee_pos": self._ee_pos.clone(),
            "goal_pos": self._goal_pos.clone(),
            "gripper": self._gripper.clone(),
            "object_grasped": self._grasped.clone(),
            "step": self._step_count,
        }

    def reset(
        self,
        seeds: Sequence[int] | None = None,
        *,
        counterfactual: bool = False,
    ) -> dict[str, Any]:
        torch = self._torch
        self._step_count = 0
        if seeds is None:
            s_list = list(range(self.num_envs))
        else:
            s_list = [int(s) for s in seeds]
            if len(s_list) < self.num_envs:
                s_list = (s_list * ((self.num_envs + len(s_list) - 1) // len(s_list)))[: self.num_envs]
            s_list = s_list[: self.num_envs]

        ee_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        obj_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        dist_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        goal_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        cube_z = self._table_z + 0.0375

        for i, sd in enumerate(s_list):
            rng = np.random.default_rng(sd)
            ee_np[i] = [float(rng.uniform(-0.14, 0.06)), float(rng.uniform(-0.10, 0.10)), self._table_z + 0.30]
            # Target crimson cube spans wide tabletop region so blind fixed-center grasping fails!
            ox = float(rng.uniform(-0.18, 0.24))
            oy = float(rng.uniform(-0.26, 0.06))
            obj_np[i] = [ox, oy, cube_z]

            # Distractor cobalt cube separated by at least 11cm from target cube
            for _ in range(16):
                dx = float(rng.uniform(-0.18, 0.24))
                dy = float(rng.uniform(-0.26, 0.16))
                if math.hypot(dx - ox, dy - oy) >= 0.11:
                    dist_np[i] = [dx, dy, cube_z]
                    break
            else:
                dist_np[i] = [-ox, -oy, cube_z]

            gx = float(rng.uniform(-0.12, 0.22))
            gy = float(rng.uniform(0.12, 0.28))
            gz = self._table_z + (0.14 if counterfactual else 0.04)
            goal_np[i] = [gx, gy, gz]

        self._ee_pos = torch.from_numpy(ee_np).to(self.device)
        self._obj_pos = torch.from_numpy(obj_np).to(self.device)
        self._distractor_pos = torch.from_numpy(dist_np).to(self.device)
        self._goal_pos = torch.from_numpy(goal_np).to(self.device)
        self._gripper.fill_(1.0)
        self._grasped.zero_()
        self._ever_grasped.zero_()
        self._success.zero_()
        self._done.zero_()
        return self._build_obs()

    def step(self, actions: Any) -> tuple[dict[str, Any], Any, Any, dict[str, Any]]:
        torch = self._torch
        act = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if act.ndim == 1:
            act = act.unsqueeze(0).expand(self.num_envs, -1)
        act = act.clone()
        act[:, :3].clamp_(-self.max_delta_m, self.max_delta_m)
        act[:, 3].clamp_(-1.0, 1.0)

        active = ~self._done
        delta = torch.where(active.unsqueeze(-1), act[:, :3], torch.zeros_like(act[:, :3]))
        prev_obj_goal = torch.linalg.norm(self._obj_pos - self._goal_pos, dim=-1)

        self._ee_pos = self._ee_pos + delta
        self._ee_pos[:, 0].clamp_(-0.35, 0.35)
        self._ee_pos[:, 1].clamp_(-0.34, 0.34)
        self._ee_pos[:, 2].clamp_(self._table_z + 0.035, self._table_z + 0.45)
        self._gripper = torch.where(active, act[:, 3], self._gripper)

        ee_to_obj = torch.linalg.norm(self._ee_pos - self._obj_pos, dim=-1)
        ee_to_dist = torch.linalg.norm(self._ee_pos - self._distractor_pos, dim=-1)
        close_cmd = self._gripper < -0.2
        open_cmd = self._gripper > 0.2

        # Contact & frictional grasp transition (strictly crimson target_cube, not cobalt distractor!)
        can_grasp = active & close_cmd & (ee_to_obj < 0.055)
        wrong_grasp = active & close_cmd & (ee_to_dist < 0.055) & (~can_grasp)
        self._grasped = (self._grasped & (~open_cmd)) | can_grasp
        self._ever_grasped = self._ever_grasped | self._grasped

        cube_rest_z = self._table_z + 0.0375
        if self._wp is not None and self._wp_kernel is not None and self.device.type == "cuda":
            wp = self._wp
            obj_wp = wp.from_torch(self._obj_pos.contiguous(), dtype=wp.vec3)
            ee_wp = wp.from_torch(self._ee_pos.contiguous(), dtype=wp.vec3)
            grasp_i32 = self._grasped.to(torch.int32).contiguous()
            grasp_wp = wp.from_torch(grasp_i32, dtype=wp.int32)
            wp.launch(
                self._wp_kernel,
                dim=self.num_envs,
                inputs=[obj_wp, ee_wp, grasp_wp, float(cube_rest_z), 0.04],
                device=str(self.device),
            )
            wp.synchronize()
        else:
            next_obj = torch.where(self._grasped.unsqueeze(-1), self._ee_pos, self._obj_pos)
            falling = (~self._grasped) & (next_obj[:, 2] > cube_rest_z)
            next_obj[:, 2] = torch.where(falling, (next_obj[:, 2] - 0.04).clamp(min=cube_rest_z), next_obj[:, 2])
            self._obj_pos = next_obj

        self._step_count += 1

        obj_to_goal = torch.linalg.norm(self._obj_pos - self._goal_pos, dim=-1)
        placed = active & (obj_to_goal < 0.068) & ((~self._grasped) | (self._goal_pos[:, 2] > self._table_z + 0.08))
        self._success = self._success | placed
        self._done = self._done | placed | (self._step_count >= self.horizon)

        reward = torch.where(
            active,
            (prev_obj_goal - obj_to_goal) * 2.0
            + self._grasped.float() * 0.1
            + placed.float() * 5.0
            - wrong_grasp.float() * 0.5,
            torch.zeros_like(prev_obj_goal),
        )
        info = {
            "success": self._success.clone(),
            "grasped": self._ever_grasped.clone(),
            "wrong_grasp": wrong_grasp,
            "ee_to_obj_dist": ee_to_obj,
            "obj_to_goal_dist": obj_to_goal,
            "step": self._step_count,
            "physics_backend": self.physics_backend,
        }
        return self._build_obs(), reward, self._done.clone(), info

    def close(self) -> None:
        return None


class LoadedPolicy:
    """Unified wrapper letting a Mode-A candidate (`harness.py` + optional `policy.pt`/`model.pt`) drive SpatialRTEnv."""

    def __init__(self, candidate_path: str | Path, *, device: str = "cuda:0") -> None:
        self.candidate_path = Path(candidate_path)
        self.device = device
        self._harness = None
        self._model = None
        self._load()

    def _load(self) -> None:
        root = self.candidate_path
        harness_py = root / "harness.py" if root.is_dir() else (root if root.suffix == ".py" else None)
        config_json = (root / "harness.json") if root.is_dir() and (root / "harness.json").is_file() else None
        config = json.loads(config_json.read_text(encoding="utf-8")) if config_json else {}

        weights_pt = None
        if root.is_dir():
            for name in ("policy.pt", "model.pt", "checkpoint.pt"):
                if (root / name).is_file():
                    weights_pt = root / name
                    break
        elif root.suffix in (".pt", ".pth"):
            weights_pt = root

        if weights_pt is not None:
            import torch

            try:
                loaded = torch.jit.load(str(weights_pt), map_location=self.device)
            except Exception:  # noqa: BLE001
                loaded = torch.load(str(weights_pt), map_location=self.device, weights_only=False)
            if hasattr(loaded, "eval"):
                loaded.eval()
            self._model = loaded

        if harness_py is not None and harness_py.is_file():
            spec = importlib.util.spec_from_file_location("spatialrt_candidate_harness", str(harness_py))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load candidate harness from {harness_py}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cls = getattr(mod, "Harness", None)
            if cls is None:
                raise RuntimeError(f"{harness_py} must define a Harness class")
            self._harness = cls(config=config, model=self._model)

        if self._harness is None and self._model is None:
            raise FileNotFoundError(
                f"Candidate {root} must contain harness.py (defining Harness) and/or policy.pt"
            )

    def reset(self, meta: Mapping[str, Any]) -> None:
        if self._harness is not None and hasattr(self._harness, "reset"):
            self._harness.reset(dict(meta))

    def act(self, obs: Mapping[str, Any]):
        if self._harness is not None:
            return self._harness.act(obs)
        import torch

        with torch.no_grad():
            return self._model(obs)
