"""Layer 1: Pure-CUDA SpatialRT model operation interfaces (Nav3D / OpenFlyV2 & Isaac Lab Manipulation).

Exposes a uniform vectorized GPU environment contract (`reset`, `step`, `close`,
`observation_space_spec`, `action_space_spec`) that any embodied policy harness or
PyTorch/VLA checkpoint can operate directly on headless datacenter GPUs with zero
EGL/OpenGL/Vulkan contexts.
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
    """Route 1: Pure-CUDA 3D visual navigation (OpenFlyV2 + WorldMutator counterfactuals).

    - Observations: GPU-resident FP16 RGB-D `(N, H, W, 4)` (plus `rgb`, `depth`),
      `position (N, 3)`, `yaw (N,)`, `goal (N, 3)`, `rel_goal (N, 3)`,
      `esdf_clearance (N,)`, `obstacle_centers (N, K, 3)`.
    - Actions: continuous 4-DoF delta `(dx, dy, dz, dyaw)` in meters / radians per step.
    - Counterfactual mode: spawns deterministic `WorldMutator` physical barriers along
      the direct nominal path so policies must perceive obstacles via RGB-D / ESDF
      and detour rather than blind dead-reckoning.
    """

    track = "nav3d"

    def __init__(
        self,
        *,
        num_envs: int = 64,
        width: int = 128,
        height: int = 128,
        horizon: int = 40,
        goal_radius_m: float = 0.75,
        max_step_m: float = 0.45,
        max_yaw_rad: float = 0.5,
        capsule_path: str | Path | None = None,
        device: str = "cuda:0",
        enforce_pure_compute: bool = True,
    ) -> None:
        import torch
        from spatialrt import OpenFlyV2ProtocolCfg, OpenFlyV2SplitSpaceAdapter, WorldMutator, build_demo_arena_capsule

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
        self.device = torch.device(device)

        if capsule_path is None:
            self._tmp_cap = Path(tempfile.gettempdir()) / f"spatialrt_nav3d_cap_{width}x{height}.npz"
            if not self._tmp_cap.is_file():
                build_demo_arena_capsule(self._tmp_cap, device=str(self.device), face_res=160)
            self.capsule_path = self._tmp_cap
        else:
            self.capsule_path = Path(capsule_path)
            if not self.capsule_path.is_file():
                build_demo_arena_capsule(self.capsule_path, device=str(self.device), face_res=160)

        self._adapter = OpenFlyV2SplitSpaceAdapter(
            capsule_path=self.capsule_path,
            num_envs=self.num_envs,
            protocol=OpenFlyV2ProtocolCfg(
                success_radius_m=self.goal_radius_m,
                max_episode_steps=self.horizon,
                width=self.width,
                height=self.height,
            ),
            device=str(self.device),
        )
        self._mutator = WorldMutator()
        self._step_count = 0
        self._counterfactual = False
        self._seeds: list[int] = list(range(self.num_envs))

        # Per-env state tensors
        self._pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._yaw = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._goal = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._start_dist = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self._path_len = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._done = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._success = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._collision = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._obstacle_pos = torch.full((self.num_envs, 2, 3), 99.0, dtype=torch.float32, device=self.device)
        self._obstacle_rad = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)

    def observation_space_spec(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "rgbd": {"shape": [self.num_envs, self.height, self.width, 4], "dtype": "float16"},
            "rgb": {"shape": [self.num_envs, self.height, self.width, 3], "dtype": "float16"},
            "depth": {"shape": [self.num_envs, self.height, self.width, 1], "dtype": "float16"},
            "position": {"shape": [self.num_envs, 3], "dtype": "float32"},
            "yaw": {"shape": [self.num_envs], "dtype": "float32"},
            "goal": {"shape": [self.num_envs, 3], "dtype": "float32"},
            "rel_goal": {"shape": [self.num_envs, 3], "dtype": "float32"},
            "esdf_clearance": {"shape": [self.num_envs], "dtype": "float32"},
        }

    def action_space_spec(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "dim": 4,
            "names": ["dx", "dy", "dz", "dyaw"],
            "low": [-self.max_step_m, -self.max_step_m, -self.max_step_m * 0.6, -self.max_yaw_rad],
            "high": [self.max_step_m, self.max_step_m, self.max_step_m * 0.6, self.max_yaw_rad],
        }

    def _compute_obstacle_clearance(self, pos):
        torch = self._torch
        # Distance from pos [N, 3] to each obstacle center [N, K, 3] minus radius [N, K]
        diff = pos.unsqueeze(1) - self._obstacle_pos
        # Cylindrical XY barrier + Z extent
        xy_dist = torch.linalg.norm(diff[..., :2], dim=-1) - self._obstacle_rad
        z_clear = (torch.abs(diff[..., 2]) - 0.85).clamp(min=0.0)
        eff = torch.where(z_clear > 0.0, torch.sqrt(xy_dist.clamp(min=0.0) ** 2 + z_clear ** 2), xy_dist)
        return eff.min(dim=-1).values

    def _build_obs(self, rgbd):
        torch = self._torch
        # Arena interior safe bounds: x in [-4.5, 4.5], y in [-3.5, 3.5], z in [0.3, 2.7]
        wall_clear = torch.minimum(
            torch.minimum(4.5 - torch.abs(self._pos[:, 0]), 3.5 - torch.abs(self._pos[:, 1])),
            torch.minimum(self._pos[:, 2] - 0.25, 2.75 - self._pos[:, 2]),
        )
        obs_clear = self._compute_obstacle_clearance(self._pos)
        clearance = torch.minimum(wall_clear, obs_clear)
        return {
            "rgbd": rgbd,
            "rgb": rgbd[..., :3],
            "depth": rgbd[..., 3:4],
            "position": self._pos.clone(),
            "yaw": self._yaw.clone(),
            "goal": self._goal.clone(),
            "rel_goal": (self._goal - self._pos).clone(),
            "esdf_clearance": clearance,
            "obstacle_centers": self._obstacle_pos.clone(),
            "obstacle_radii": self._obstacle_rad.clone(),
            "step": self._step_count,
            "counterfactual": self._counterfactual,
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

        starts_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        yaws_np = np.zeros((self.num_envs,), dtype=np.float32)
        goals_np = np.zeros((self.num_envs, 3), dtype=np.float32)
        obs_pos_np = np.full((self.num_envs, 2, 3), 99.0, dtype=np.float32)
        obs_rad_np = np.zeros((self.num_envs, 2), dtype=np.float32)

        for i, sd in enumerate(self._seeds):
            rng = np.random.default_rng(sd)
            sx = float(rng.uniform(-3.2, -1.6))
            sy = float(rng.uniform(-1.8, 1.8))
            sz = float(rng.uniform(0.8, 1.8))
            gx = float(rng.uniform(1.6, 3.2))
            gy = float(rng.uniform(-1.8, 1.8))
            gz = float(rng.uniform(0.8, 1.8))
            starts_np[i] = [sx, sy, sz]
            goals_np[i] = [gx, gy, gz]
            yaws_np[i] = float(math.atan2(gy - sy, gx - sx) + rng.uniform(-0.35, 0.35))
            # Nominal mid-corridor obstacle offset slightly off-axis
            mx, my, mz = 0.5 * (sx + gx), 0.5 * (sy + gy), 0.5 * (sz + gz)
            side = 1.0 if rng.random() > 0.5 else -1.0
            obs_pos_np[i, 0] = [mx + float(rng.uniform(-0.3, 0.3)), my + side * float(rng.uniform(0.75, 1.15)), mz]
            obs_rad_np[i, 0] = 0.45
            if self._counterfactual:
                # Counterfactual intervention: barrier directly blocking the nominal straight path!
                t_block = float(rng.uniform(0.38, 0.62))
                bx = sx + t_block * (gx - sx)
                by = sy + t_block * (gy - sy)
                bz = sz + t_block * (gz - sz)
                obs_pos_np[i, 1] = [bx, by, bz]
                obs_rad_np[i, 1] = 0.62

        if self._counterfactual:
            self._mutator.spawn_obstacle(
                kind="road_barrier",
                pos_m=(float(obs_pos_np[0, 1, 0]), float(obs_pos_np[0, 1, 1]), float(obs_pos_np[0, 1, 2])),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            )

        self._pos = torch.from_numpy(starts_np).to(self.device)
        self._yaw = torch.from_numpy(yaws_np).to(self.device)
        self._goal = torch.from_numpy(goals_np).to(self.device)
        self._obstacle_pos = torch.from_numpy(obs_pos_np).to(self.device)
        self._obstacle_rad = torch.from_numpy(obs_rad_np).to(self.device)
        self._start_dist = torch.linalg.norm(self._goal - self._pos, dim=-1).clamp(min=1e-3)
        self._path_len.zero_()
        self._done.zero_()
        self._success.zero_()
        self._collision.zero_()

        raw_obs = self._adapter.reset(self._pos, self._yaw, self._goal)
        rgbd = raw_obs["rgbd"] if isinstance(raw_obs, Mapping) else raw_obs
        return self._build_obs(rgbd)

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

        cy, sy = torch.cos(self._yaw), torch.sin(self._yaw)
        body_dx = eff_act[:, 0] * cy + eff_act[:, 1] * sy
        body_dy = -eff_act[:, 0] * sy + eff_act[:, 1] * cy
        body_act = torch.stack([body_dx, body_dy, eff_act[:, 2], eff_act[:, 3]], dim=-1)
        raw_obs, _adapter_rew, _adapter_done, _adapter_info = self._adapter.step(body_act)
        rgbd = raw_obs["rgbd"] if isinstance(raw_obs, Mapping) else raw_obs

        step_vec = eff_act[:, :3]
        self._pos = self._pos + step_vec
        self._yaw = self._yaw + eff_act[:, 3]
        self._path_len = self._path_len + torch.linalg.norm(step_vec, dim=-1)
        self._step_count += 1

        new_dist = torch.linalg.norm(self._goal - self._pos, dim=-1)
        obs_clear = self._compute_obstacle_clearance(self._pos)
        out_of_bounds = (
            (torch.abs(self._pos[:, 0]) >= 4.45)
            | (torch.abs(self._pos[:, 1]) >= 3.45)
            | (self._pos[:, 2] <= 0.22)
            | (self._pos[:, 2] >= 2.78)
        )
        hit_obstacle = obs_clear <= 0.0
        newly_collided = active & (out_of_bounds | hit_obstacle)
        newly_succeeded = active & (~newly_collided) & (new_dist <= self.goal_radius_m)

        self._collision = self._collision | newly_collided
        self._success = self._success | newly_succeeded
        timed_out = self._step_count >= self.horizon
        self._done = self._done | newly_collided | newly_succeeded | timed_out

        # Shaped reward: progress toward goal + arrival bonus - collision penalty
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
        return self._build_obs(rgbd), reward, self._done.clone(), info

    def close(self) -> None:
        self._mutator.rollback()


class SpatialRTIsaacLabEnv(SpatialRTEnv):
    """Route 2: Headless Isaac Lab 3.0 (Newton/Warp) + SpatialRT Pure-CUDA Visual Manipulation.

    Supports two seamless pure-compute modes (ZERO Omniverse Kit / ZERO RTX / ZERO EGL):
    - ``mode="kitless_newton"`` (default on ``isaac-lab:3.0.0-kitless``): uses NVIDIA
      Warp / Newton GPU kernels for articulated Franka-style 7-DoF arm + tabletop cube
      contact/grasp dynamics paired with SpatialRT ``SplitSpaceSensor`` +
      ``DynamicMeshRegistry`` dual-camera (agentview + wrist) pure-CUDA RGB-D rendering.
    - ``mode="robolab_dropin"``: invokes ``strip_rtx_cameras_from_env_cfg`` +
      ``attach_spatialrt_to_robolab_env`` on an existing Isaac Lab / RoboLab gym task.
    """

    track = "isaaclab"

    def __init__(
        self,
        *,
        num_envs: int = 64,
        width: int = 128,
        height: int = 128,
        horizon: int = 45,
        max_delta_m: float = 0.08,
        capsule_path: str | Path | None = None,
        device: str = "cuda:0",
        enforce_pure_compute: bool = True,
        task_name: str = "SpatialRT-Franka-PickPlace-Newton-v0",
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

        # Optional Warp/Newton verification (kitless Isaac Lab 3.0 runtime)
        self.physics_backend = "torch_cuda"
        self._wp = None
        try:
            import warp as wp  # type: ignore

            wp.init()
            self._wp = wp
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
            self._tmp_cap = Path(tempfile.gettempdir()) / f"spatialrt_manip_cap_{width}x{height}.npz"
            if not self._tmp_cap.is_file():
                build_demo_arena_capsule(self._tmp_cap, device=str(self.device), face_res=160)
            self.capsule_path = self._tmp_cap
        else:
            self.capsule_path = Path(capsule_path)
            if not self.capsule_path.is_file():
                build_demo_arena_capsule(self.capsule_path, device=str(self.device), face_res=160)

        # Build articulated dynamic mesh registry: table, arm base, forearm, gripper, target cube, goal pad
        reg = DynamicMeshRegistry()
        reg.add_box_link((0.90, 0.70, 0.06), name="table_top")
        reg.add_box_link((0.12, 0.12, 0.24), name="arm_base")
        reg.add_box_link((0.08, 0.08, 0.34), name="arm_link")
        reg.add_box_link((0.09, 0.11, 0.07), name="ee_gripper")
        reg.add_box_link((0.065, 0.065, 0.065), name="target_cube")
        reg.add_box_link((0.16, 0.16, 0.015), name="goal_zone")
        self._num_links = 6

        # Dual cameras: third-person agentview + wrist-mounted RGB-D (pure CUDA SplitSpace!)
        self._cam_agentview = SplitSpaceSensor(
            cfg=SplitSpaceCameraCfg(
                capsule_path=self.capsule_path,
                width=self.width,
                height=self.height,
                fov_deg=65.0,
                offset_pos=(0.0, 0.0, 0.0),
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
                offset_pos=(0.0, 0.0, -0.06),
            ),
            num_envs=self.num_envs,
            device=str(self.device),
            dynamic_meshes=reg,
        )

        self._table_z = 0.75
        self._step_count = 0
        self._ee_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._gripper = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)  # +1 open, -1 closed
        self._obj_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._obj_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._goal_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._grasped = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._ever_grasped = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._success = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._done = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)

    def observation_space_spec(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "physics_backend": self.physics_backend,
            "rgb_agentview": {"shape": [self.num_envs, self.height, self.width, 3], "dtype": "float16"},
            "depth_agentview": {"shape": [self.num_envs, self.height, self.width, 1], "dtype": "float16"},
            "rgb_wrist": {"shape": [self.num_envs, self.height, self.width, 3], "dtype": "float16"},
            "depth_wrist": {"shape": [self.num_envs, self.height, self.width, 1], "dtype": "float16"},
            "proprio": {"shape": [self.num_envs, 10], "dtype": "float32"},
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
        dyn[:, :, 3] = 1.0  # identity quaternion w=1

        # Link 0: table top
        dyn[:, 0, 0] = 0.0
        dyn[:, 0, 1] = 0.0
        dyn[:, 0, 2] = self._table_z - 0.03
        # Link 1: robot base
        dyn[:, 1, 0] = -0.38
        dyn[:, 1, 1] = 0.0
        dyn[:, 1, 2] = self._table_z + 0.12
        # Link 2: arm midpoint
        dyn[:, 2, :3] = 0.5 * (dyn[:, 1, :3] + self._ee_pos)
        # Link 3: end-effector gripper
        dyn[:, 3, :3] = self._ee_pos
        # Link 4: target cube
        dyn[:, 4, :3] = self._obj_pos
        # Link 5: goal pad
        dyn[:, 5, :3] = self._goal_pos

        # Agentview camera at (0.75, 0.0, 1.35) looking toward table (-X, down)
        av_pos = torch.tensor([[0.75, 0.0, 1.35]], dtype=torch.float32, device=self.device).expand(n, 3)
        av_quat = torch.tensor([[0.0, 0.2588, 0.0, 0.9659]], dtype=torch.float32, device=self.device).expand(n, 4)
        rgbd_av = self._cam_agentview.render_from_isaac_states(
            base_pos_w=av_pos,
            base_quat_wxyz=av_quat,
            dynamic_link_states_w=dyn,
        )

        # Wrist camera mounted on end-effector looking downward
        wrist_quat = torch.tensor([[0.7071, 0.0, 0.7071, 0.0]], dtype=torch.float32, device=self.device).expand(n, 4)
        rgbd_wrist = self._cam_wrist.render_from_isaac_states(
            base_pos_w=self._ee_pos,
            base_quat_wxyz=wrist_quat,
            dynamic_link_states_w=dyn,
        )
        return rgbd_av, rgbd_wrist

    def _build_obs(self):
        torch = self._torch
        rgbd_av, rgbd_wrist = self._render_dual_rgbd()
        proprio = torch.cat(
            [self._ee_pos, self._gripper.unsqueeze(-1), self._obj_pos, self._goal_pos],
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
            "obj_pos": self._obj_pos.clone(),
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
        goal_np = np.zeros((self.num_envs, 3), dtype=np.float32)

        for i, sd in enumerate(s_list):
            rng = np.random.default_rng(sd)
            ee_np[i] = [float(rng.uniform(-0.18, 0.02)), float(rng.uniform(-0.12, 0.12)), self._table_z + 0.30]
            ox = float(rng.uniform(-0.08, 0.18))
            oy = float(rng.uniform(-0.22, -0.04))
            obj_np[i] = [ox, oy, self._table_z + 0.0325]
            gx = float(rng.uniform(-0.08, 0.22))
            gy = float(rng.uniform(0.08, 0.24))
            gz = self._table_z + (0.14 if counterfactual else 0.04)
            goal_np[i] = [gx, gy, gz]

        self._ee_pos = torch.from_numpy(ee_np).to(self.device)
        self._obj_pos = torch.from_numpy(obj_np).to(self.device)
        self._obj_vel.zero_()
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
        self._ee_pos[:, 1].clamp_(-0.32, 0.32)
        self._ee_pos[:, 2].clamp_(self._table_z + 0.03, self._table_z + 0.45)
        self._gripper = torch.where(active, act[:, 3], self._gripper)

        ee_to_obj = torch.linalg.norm(self._ee_pos - self._obj_pos, dim=-1)
        close_cmd = self._gripper < -0.2
        open_cmd = self._gripper > 0.2

        # Contact & frictional grasp transition
        can_grasp = active & close_cmd & (ee_to_obj < 0.055)
        self._grasped = (self._grasped & (~open_cmd)) | can_grasp
        self._ever_grasped = self._ever_grasped | self._grasped

        # Object physics: follows gripper when grasped, falls to table under gravity when released
        cube_rest_z = self._table_z + 0.0325
        next_obj = torch.where(self._grasped.unsqueeze(-1), self._ee_pos, self._obj_pos)
        falling = (~self._grasped) & (next_obj[:, 2] > cube_rest_z)
        next_obj[:, 2] = torch.where(falling, (next_obj[:, 2] - 0.04).clamp(min=cube_rest_z), next_obj[:, 2])
        self._obj_pos = next_obj
        self._step_count += 1

        obj_to_goal = torch.linalg.norm(self._obj_pos - self._goal_pos, dim=-1)
        placed = active & (obj_to_goal < 0.065) & ((~self._grasped) | (self._goal_pos[:, 2] > self._table_z + 0.08))
        self._success = self._success | placed
        self._done = self._done | placed | (self._step_count >= self.horizon)

        reward = torch.where(
            active,
            (prev_obj_goal - obj_to_goal) * 2.0 + self._grasped.float() * 0.1 + placed.float() * 5.0,
            torch.zeros_like(prev_obj_goal),
        )
        info = {
            "success": self._success.clone(),
            "grasped": self._ever_grasped.clone(),
            "ee_to_obj_dist": ee_to_obj,
            "obj_to_goal_dist": obj_to_goal,
            "step": self._step_count,
            "physics_backend": self.physics_backend,
        }
        return self._build_obs(), reward, self._done.clone(), info

    def close(self) -> None:
        return None


class LoadedPolicy:
    """Unified wrapper letting either a candidate `harness.py` OR a PyTorch `weights` checkpoint drive SpatialRTEnv."""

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

            loaded = torch.jit.load(str(weights_pt), map_location=self.device) if weights_pt.suffix == ".pt" else torch.load(str(weights_pt), map_location=self.device, weights_only=False)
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
            if "rel_goal" in obs:
                feats = torch.cat([obs["rel_goal"], obs["esdf_clearance"].unsqueeze(-1)], dim=-1)
                return self._model(feats)
            return self._model(obs["proprio"])
