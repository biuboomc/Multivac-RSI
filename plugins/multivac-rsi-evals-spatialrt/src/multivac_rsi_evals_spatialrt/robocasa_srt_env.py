"""RoboCasa365 Pure-CPU MuJoCo Physics + Pure-CUDA SpatialRT Environment Wrapper.

Wraps real RoboCasa365 kitchen manipulation tasks with:
- Pure-CPU MuJoCo physics (``use_camera_obs=False``, ``has_renderer=False``,
  ``has_offscreen_renderer=False``, ``MUJOCO_GL=disabled`` -> ZERO EGL / ZERO Xid 109)
- Pure-CUDA SpatialRT rendering via :class:`MuJoCoSpatialRTBridge` on ``cuda:0``
- Strict split isolation: :func:`create_train_env` and default
  :class:`RoboCasaSpatialRTEnv` ONLY permit ``split="train"`` (pretrain kitchens &
  objects, NEVER ``dev`` / ``validation`` / ``test`` / ``target`` held-out kitchens).
- Exact ``SmolVLAPolicy`` observation & 12-dim action contract matching upstream
  LeRobot + RoboCasa365.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from .mujoco_srt_bridge import CAMERAS, MuJoCoSpatialRTBridge
from .safety import assert_pure_compute_environment

#: Upstream LeRobot's RoboCasa 16-dim proprioceptive state layout
STATE_KEYS: tuple[tuple[str, int], ...] = (
    ("state.base_position", 3),
    ("state.base_rotation", 4),
    ("state.end_effector_position_relative", 3),
    ("state.end_effector_rotation_relative", 4),
    ("state.gripper_qpos", 2),
)

_RAW_STATE_KEYS: tuple[tuple[str, str, int], ...] = (
    ("state.base_position", "robot0_base_pos", 3),
    ("state.base_rotation", "robot0_base_quat", 4),
    ("state.end_effector_position_relative", "robot0_base_to_eef_pos", 3),
    ("state.end_effector_rotation_relative", "robot0_base_to_eef_quat", 4),
    ("state.gripper_qpos", "robot0_gripper_qpos", 2),
)

ALLOWED_TRAIN_SPLITS: frozenset[str] = frozenset({"train"})
HELD_OUT_SPLITS: frozenset[str] = frozenset({"dev", "validation", "test", "target"})
ALL_KNOWN_SPLITS: frozenset[str] = frozenset({"train", "pretrain", "dev", "validation", "test", "target", "all"})
TARGET_KITCHENS: frozenset[tuple[int, int]] = frozenset((i, i) for i in range(1, 11))


def validate_split_access(
    split: str | None,
    *,
    allow_eval_splits: bool = False,
    object_split: str | None = None,
    layout_and_style_ids: Sequence[Sequence[int]] | None = None,
) -> str | None:
    """Enforce strict train vs held-out kitchen/object split isolation.

    By default (``allow_eval_splits=False``), ONLY ``split="train"`` is permitted,
    and ``object_split="target"`` or any held-out target kitchen ``(1,1)..(10,10)``
    is rejected immediately (without requiring GPU or RoboCasa assets).
    """
    norm_split = None if split is None else str(split).strip().lower()

    if not allow_eval_splits:
        if norm_split not in ALLOWED_TRAIN_SPLITS:
            raise ValueError(
                f"Split {split!r} is forbidden outside host evaluation; "
                f"held-out splits {sorted(HELD_OUT_SPLITS)} are isolated and only "
                f"{sorted(ALLOWED_TRAIN_SPLITS)} is permitted."
            )
        if object_split is not None and str(object_split).strip().lower() == "target":
            raise ValueError(
                "object_split='target' is forbidden in train environments; "
                "use object_split='pretrain' (default for split='train')."
            )
        if layout_and_style_ids is not None:
            for pair in layout_and_style_ids:
                l_id, s_id = int(pair[0]), int(pair[1])
                if (l_id, s_id) in TARGET_KITCHENS:
                    raise ValueError(
                        f"Held-out target kitchen {(l_id, s_id)} is forbidden in train environments."
                    )
        return norm_split

    if norm_split is not None and norm_split not in ALL_KNOWN_SPLITS:
        raise ValueError(
            f"Unknown split {split!r}; expected None or one of {sorted(ALL_KNOWN_SPLITS)}"
        )
    return norm_split


def flat_to_action_dict(action: Sequence[float] | np.ndarray) -> dict[str, np.ndarray]:
    """Convert flat 12-dim SmolVLA/LeRobot action vector into RoboCasa action dict.

    Layout: base_motion[0:4], control_mode[4:5], eef_pos[5:8], eef_rot[8:11], gripper_close[11:12].
    """
    arr = np.asarray(action, dtype=np.float64).reshape(-1)
    if arr.shape != (12,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected 12 finite action values, got shape={arr.shape}")
    clipped = np.clip(arr, -1.0, 1.0)
    return {
        "action.base_motion": clipped[0:4],
        "action.control_mode": clipped[4:5],
        "action.end_effector_position": clipped[5:8],
        "action.end_effector_rotation": clipped[8:11],
        "action.gripper_close": clipped[11:12],
    }


def extract_proprio_state(raw_obs: Mapping[str, Any]) -> np.ndarray:
    """Extract the exact 16-dim float32 proprioceptive state vector matching STATE_KEYS."""
    parts: list[np.ndarray] = []
    for state_key, raw_key, size in _RAW_STATE_KEYS:
        if state_key in raw_obs:
            val = raw_obs[state_key]
        elif raw_key in raw_obs:
            val = raw_obs[raw_key]
        else:
            raise KeyError(
                f"Missing proprio key {state_key!r} / {raw_key!r} in RoboCasa observation"
            )
        arr = np.asarray(val, dtype=np.float32).reshape(-1)
        if arr.size < size:
            raise ValueError(f"Proprio key {raw_key!r} expected >= {size} values, got {arr.size}")
        parts.append(arr[:size])
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


def _mirror_symlinks(source: Path, target: Path) -> None:
    """Create real directories and symlink leaf files so RoboCasa can write scratch MJCFs."""
    for folder, _dirs, files in os.walk(source):
        here = target / os.path.relpath(folder, source)
        here.mkdir(parents=True, exist_ok=True)
        for name in files:
            link = here / name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(Path(folder) / name)


def _overlay_symlinks(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        destination = target / entry.name
        if entry.is_dir() and destination.is_dir() and not destination.is_symlink():
            _overlay_symlinks(entry, destination)
            continue
        if destination.is_symlink() or destination.is_file():
            destination.unlink()
        elif destination.is_dir():
            shutil.rmtree(destination)
        if entry.is_dir():
            _mirror_symlinks(entry, destination)
        else:
            destination.symlink_to(entry)


def _prepend_sys_path(paths: Sequence[str | Path]) -> None:
    for p in reversed(paths):
        s = str(Path(p).resolve())
        if s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)


def stage_robocasa_runtime(
    robocasa_src: str | Path,
    robosuite_src: str | Path,
    asset_roots: Sequence[str | Path],
    work_dir: str | Path,
    *,
    add_to_sys_path: bool = True,
    reuse_existing: bool = True,
) -> Path:
    """Assemble a writable RoboCasa tree with read-only asset directories symlinked in.

    Reuses the clean symlink staging pattern from ``multivac_rsi_evals_robocasa.unit_eval``:
    RoboCasa writes scratch MJCF files next to loaded object models, so directories must
    be writable while the multi-GB asset files stay read-only on the shared volume.

    Args:
        robocasa_src: Path to read-only ``robocasa`` source root.
        robosuite_src: Path to read-only ``robosuite`` source root.
        asset_roots: Sequence of asset specs (either ``"/path/to/assets"`` or
            ``"/path/to/assets=relative/subdir"`` under ``robocasa/models/assets``).
        work_dir: Writable directory where ``robocasa/`` will be staged.
        add_to_sys_path: If True, prepend staged ``robocasa`` and ``robosuite_src`` to ``sys.path``.
        reuse_existing: If True and ``work_dir/robocasa`` matches the same source/asset
            manifest stamp, reuse it without re-walking all symlinks.

    Returns:
        Path to the staged ``robocasa`` tree.
    """
    rc_src = Path(robocasa_src).resolve()
    rs_src = Path(robosuite_src).resolve()
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    tree = work / "robocasa"
    stamp_file = tree / ".spatialrt_staged_manifest.json"

    norm_assets = [str(a) for a in asset_roots]
    manifest = {
        "robocasa_src": str(rc_src),
        "robosuite_src": str(rs_src),
        "asset_roots": norm_assets,
    }
    manifest_digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    if reuse_existing and tree.is_dir() and stamp_file.is_file():
        try:
            existing = json.loads(stamp_file.read_text(encoding="utf-8"))
            if existing.get("digest") == manifest_digest:
                if add_to_sys_path:
                    _prepend_sys_path([tree, rs_src])
                return tree
        except Exception:  # noqa: BLE001
            pass

    if tree.exists():
        shutil.rmtree(tree)
    shutil.copytree(rc_src, tree, symlinks=True)

    assets_target_root = tree / "robocasa" / "models" / "assets"
    assets_target_root.mkdir(parents=True, exist_ok=True)

    for spec in norm_assets:
        source_str, _, subdir = spec.partition("=")
        source_path = Path(source_str)
        target = assets_target_root / subdir if subdir else assets_target_root
        target.mkdir(parents=True, exist_ok=True)
        for entry in sorted(source_path.iterdir()):
            if entry.is_dir():
                holder = target / entry.name
                if holder.is_dir() and not holder.is_symlink():
                    _overlay_symlinks(entry, holder)
                else:
                    _mirror_symlinks(entry, holder)
            else:
                dest_file = target / entry.name
                if dest_file.is_symlink() or dest_file.is_file():
                    dest_file.unlink()
                dest_file.symlink_to(entry)

    stamp_file.write_text(
        json.dumps({"digest": manifest_digest, **manifest}, sort_keys=True),
        encoding="utf-8",
    )
    if add_to_sys_path:
        _prepend_sys_path([tree, rs_src])
    return tree


def _enforce_no_mujoco_gl_env() -> None:
    """Prevent robosuite/MuJoCo from ever opening EGL/OpenGL/OSMesa contexts."""
    os.environ["MUJOCO_GL"] = "disabled"
    os.environ.pop("PYOPENGL_PLATFORM", None)
    if not os.environ.get("NVIDIA_DRIVER_CAPABILITIES"):
        os.environ["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility"


def _pack_robosuite_action(env: Any, action_12d: Sequence[float] | np.ndarray) -> np.ndarray:
    """Map 12-dim SmolVLA action into robosuite composite controller vector (identical to RoboCasaGymEnv)."""
    from robosuite.controllers.composite.composite_controller import HybridMobileBase

    act_dict = flat_to_action_dict(action_12d)
    unmapped = {
        "robot0_right_gripper": -1.0 if float(act_dict["action.gripper_close"][0]) < 0.5 else 1.0,
        "robot0_right": np.concatenate(
            (act_dict["action.end_effector_position"], act_dict["action.end_effector_rotation"]),
            axis=-1,
        ),
        "robot0_base": act_dict["action.base_motion"][0:3],
        "robot0_torso": act_dict["action.base_motion"][3:4],
        "robot0_base_mode": -1.0 if float(act_dict["action.control_mode"][0]) < 0.5 else 1.0,
    }

    env_actions: list[np.ndarray] = []
    for robot in env.robots:
        cc = robot.composite_controller
        pf = robot.robot_model.naming_prefix
        arr = np.zeros(cc.action_limits[0].shape, dtype=np.float64)
        for part_name in cc.part_controllers:
            start_idx, end_idx = cc._action_split_indexes[part_name]
            arr[start_idx:end_idx] = unmapped.pop(f"{pf}{part_name}")
        if isinstance(cc, HybridMobileBase):
            arr[-1] = unmapped.pop(f"{pf}base_mode")
        env_actions.append(arr)

    if unmapped:
        raise RuntimeError(f"Unprocessed RoboCasa action keys: {sorted(unmapped)}")
    return np.concatenate(env_actions, axis=0)


class RoboCasaSpatialRTEnv:
    """Real RoboCasa365 kitchen task driven by pure-CPU MuJoCo + pure-CUDA SpatialRT rendering.

    Observation dictionary returned by :meth:`reset` and :meth:`step`:
    - ``images``: ``{cam_name: np.ndarray(H, W, 3, uint8)}`` for
      ``("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")``
    - ``state``: ``np.ndarray((16,), float32)`` matching RoboCasa ``STATE_KEYS``
    - ``instruction``: ``str`` (``env.get_ep_meta()["lang"]`` when ``instruction_mode="lang"``
      or ``env_name`` when ``instruction_mode="task_name"``)
    - ``step``: ``int``
    """

    def __init__(
        self,
        env_name: str,
        *,
        seed: int | None = None,
        split: str | None = "train",
        layout_id: int | None = None,
        style_id: int | None = None,
        layout_and_style_ids: Sequence[Sequence[int]] | None = None,
        object_split: str | None = None,
        obj_registries: Sequence[str] = ("objaverse", "lightwheel"),
        image_size: int = 256,
        width: int | None = None,
        height: int | None = None,
        camera_names: Sequence[str] = CAMERAS,
        horizon: int | None = None,
        instruction_mode: str = "lang",
        robots: str = "PandaOmron",
        device: str = "cuda:0",
        include_visual_groups: tuple[int, ...] = (1, 2),
        max_tris_per_mesh: int = 2000,
        enforce_pure_compute: bool = True,
        allow_eval_splits: bool = False,
        robocasa_tree: str | Path | None = None,
        robosuite_src: str | Path | None = None,
        **env_kwargs: Any,
    ) -> None:
        if layout_and_style_ids is None and layout_id is not None and style_id is not None:
            layout_and_style_ids = [(int(layout_id), int(style_id))]

        norm_split = validate_split_access(
            split,
            allow_eval_splits=allow_eval_splits,
            object_split=object_split,
            layout_and_style_ids=layout_and_style_ids,
        )

        if instruction_mode not in ("lang", "task_name"):
            raise ValueError(f"instruction_mode must be 'lang' or 'task_name', got {instruction_mode!r}")

        _enforce_no_mujoco_gl_env()
        if enforce_pure_compute:
            self.pure_compute_receipt = assert_pure_compute_environment()
        else:
            self.pure_compute_receipt = {"pure_compute_verified": False}

        if robocasa_tree is not None or robosuite_src is not None:
            extra_paths = [p for p in (robocasa_tree, robosuite_src) if p is not None]
            _prepend_sys_path(extra_paths)

        import robosuite
        import robosuite.macros as rs_macros

        rs_macros.MUJOCO_GPU_RENDERING = False
        import robocasa  # noqa: F401 -- registers RoboCasa environments in robosuite
        from robosuite.controllers import load_composite_controller_config

        self.env_name = str(env_name)
        self.split = norm_split
        self.seed = int(seed) if seed is not None else None
        self.width = int(width if width is not None else image_size)
        self.height = int(height if height is not None else image_size)
        self.camera_names = tuple(str(c) for c in camera_names)
        self.instruction_mode = instruction_mode
        self.device = str(device)
        self.enforce_pure_compute = bool(enforce_pure_compute)
        self.allow_eval_splits = bool(allow_eval_splits)

        # Resolve RoboCasa kitchen layout / style / object instance split
        resolved_obj_split = object_split
        resolved_layout_style = (
            [(int(pair[0]), int(pair[1])) for pair in layout_and_style_ids]
            if layout_and_style_ids is not None
            else None
        )
        resolved_layout_ids = env_kwargs.pop("layout_ids", None)
        resolved_style_ids = env_kwargs.pop("style_ids", None)

        if norm_split in ("train", "pretrain"):
            if resolved_obj_split is None:
                resolved_obj_split = "pretrain"
            if resolved_layout_style is None:
                if resolved_layout_ids is None:
                    resolved_layout_ids = -2  # RoboCasa pretrain layouts (disjoint from target 1..10)
                if resolved_style_ids is None:
                    resolved_style_ids = -2  # RoboCasa pretrain styles (disjoint from target 1..10)
        elif norm_split == "target":
            if resolved_obj_split is None:
                resolved_obj_split = "target"
            if resolved_layout_style is None:
                resolved_layout_style = [(i, i) for i in range(1, 11)]
        elif norm_split in ("dev", "validation", "test"):
            if resolved_obj_split is None:
                resolved_obj_split = "target"
            if resolved_layout_style is None:
                default_pools = {
                    "dev": [(1, 1), (2, 2), (3, 3)],
                    "validation": [(4, 4), (5, 5), (6, 6)],
                    "test": [(7, 7), (8, 8), (9, 9), (10, 10)],
                }
                resolved_layout_style = default_pools[norm_split]

        # Strip any graphics/renderer flags that a caller might pass in env_kwargs
        for forbidden in (
            "has_renderer",
            "has_offscreen_renderer",
            "use_camera_obs",
            "camera_depths",
            "render_onscreen",
        ):
            env_kwargs.pop(forbidden, None)

        controller_config = load_composite_controller_config(
            controller=None,
            robot=robots if isinstance(robots, str) else robots[0],
        )

        make_kwargs: dict[str, Any] = dict(
            env_name=self.env_name,
            robots=robots,
            controller_configs=controller_config,
            camera_names=list(self.camera_names),
            camera_widths=self.width,
            camera_heights=self.height,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            camera_depths=False,
            ignore_done=True,
            seed=self.seed,
            obj_instance_split=resolved_obj_split,
            obj_registries=tuple(obj_registries),
            layout_and_style_ids=resolved_layout_style,
            layout_ids=resolved_layout_ids,
            style_ids=resolved_style_ids,
            **env_kwargs,
        )
        if horizon is not None:
            make_kwargs["horizon"] = int(horizon)
        self.horizon = int(horizon) if horizon is not None else None

        self._env = robosuite.make(**make_kwargs)
        self._bridge: MuJoCoSpatialRTBridge | None = None
        self._bridge_kwargs = dict(
            camera_names=self.camera_names,
            width=self.width,
            height=self.height,
            device=self.device,
            include_visual_groups=include_visual_groups,
            max_tris_per_mesh=max_tris_per_mesh,
            enforce_pure_compute=self.enforce_pure_compute,
        )
        self._step_count = 0
        self._lang = ""
        self._instruction = self.env_name

    @property
    def env(self) -> Any:
        """Underlying pure-CPU robosuite/RoboCasa environment instance."""
        return self._env

    @property
    def sim(self) -> Any:
        """Underlying pure-CPU MuJoCo simulation handle."""
        return self._env.sim

    @property
    def bridge(self) -> MuJoCoSpatialRTBridge | None:
        """Attached pure-CUDA SpatialRT rendering bridge."""
        return self._bridge

    def _sync_bridge(self) -> None:
        if self._bridge is None:
            self._bridge = MuJoCoSpatialRTBridge(
                self._env.sim.model,
                self._env.sim.data,
                **self._bridge_kwargs,
            )
        else:
            self._bridge.sync_model(self._env.sim.model, self._env.sim.data)

    def _resolve_instruction(self) -> str:
        meta = self._env.get_ep_meta() if hasattr(self._env, "get_ep_meta") else {}
        self._lang = str(meta.get("lang", "") or "")
        if self.instruction_mode == "task_name":
            self._instruction = self.env_name
        else:
            self._instruction = self._lang if self._lang else self.env_name
        return self._instruction

    def _build_obs(self, raw_obs: Mapping[str, Any]) -> dict[str, Any]:
        if self._bridge is None:
            self._sync_bridge()
        assert self._bridge is not None
        images = self._bridge.render_cameras(self._env.sim.data)
        state = extract_proprio_state(raw_obs)
        return {
            "images": images,
            "state": state,
            "instruction": self._instruction,
            "step": int(self._step_count),
        }

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset kitchen physics on CPU, sync SpatialRT mesh buffers, and render initial RGB obs."""
        use_seed = self.seed if seed is None else int(seed)
        if use_seed is not None:
            self._env.rng = np.random.default_rng(use_seed)
        raw_obs = self._env.reset()
        self._step_count = 0
        self._resolve_instruction()
        self._sync_bridge()
        if self.enforce_pure_compute:
            self.pure_compute_receipt = assert_pure_compute_environment()
        return self._build_obs(raw_obs)

    def step(self, action_12d: Sequence[float] | np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Apply 12-dim SmolVLA action for one 20 Hz step; return (obs, reward, done, info)."""
        env_action = _pack_robosuite_action(self._env, action_12d)
        raw_obs, _raw_reward, raw_done, raw_info = self._env.step(env_action)
        self._step_count += 1

        success = bool(self._env._check_success())
        reward = 1.0 if success else 0.0
        horizon_hit = self.horizon is not None and self._step_count >= self.horizon
        done = bool(raw_done or success or horizon_hit)

        info: dict[str, Any] = dict(raw_info) if isinstance(raw_info, Mapping) else {}
        info["success"] = success
        info["step"] = int(self._step_count)
        info["lang"] = self._lang
        info["task_name"] = self.env_name

        obs = self._build_obs(raw_obs)
        return obs, reward, done, info

    def close(self) -> None:
        if self._bridge is not None:
            try:
                self._bridge.close()
            except Exception:  # noqa: BLE001
                pass
            self._bridge = None
        if self._env is not None:
            try:
                self._env.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> "RoboCasaSpatialRTEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def create_train_env(
    env_name: str,
    *,
    seed: int | None = None,
    split: str = "train",
    object_split: str = "pretrain",
    obj_registries: Sequence[str] = ("objaverse", "lightwheel"),
    layout_id: int | None = None,
    style_id: int | None = None,
    layout_and_style_ids: Sequence[Sequence[int]] | None = None,
    image_size: int = 256,
    width: int | None = None,
    height: int | None = None,
    camera_names: Sequence[str] = CAMERAS,
    horizon: int | None = None,
    instruction_mode: str = "lang",
    device: str = "cuda:0",
    enforce_pure_compute: bool = True,
    robocasa_tree: str | Path | None = None,
    robosuite_src: str | Path | None = None,
    **env_kwargs: Any,
) -> RoboCasaSpatialRTEnv:
    """Create a training-only RoboCasa365 + SpatialRT environment for Agent RL/DAgger/BC collection.

    Strictly permits ``split="train"`` and ``object_split="pretrain"`` only; held-out
    splits (``dev``, ``validation``, ``test``, ``target``) and target kitchens ``(1,1)..(10,10)``
    are unconditionally refused.
    """
    env_kwargs.pop("allow_eval_splits", None)
    return RoboCasaSpatialRTEnv(
        env_name,
        seed=seed,
        split=split,
        layout_id=layout_id,
        style_id=style_id,
        layout_and_style_ids=layout_and_style_ids,
        object_split=object_split,
        obj_registries=obj_registries,
        image_size=image_size,
        width=width,
        height=height,
        camera_names=camera_names,
        horizon=horizon,
        instruction_mode=instruction_mode,
        device=device,
        enforce_pure_compute=enforce_pure_compute,
        allow_eval_splits=False,
        robocasa_tree=robocasa_tree,
        robosuite_src=robosuite_src,
        **env_kwargs,
    )


__all__ = [
    "ALLOWED_TRAIN_SPLITS",
    "ALL_KNOWN_SPLITS",
    "CAMERAS",
    "HELD_OUT_SPLITS",
    "RoboCasaSpatialRTEnv",
    "STATE_KEYS",
    "TARGET_KITCHENS",
    "create_train_env",
    "extract_proprio_state",
    "flat_to_action_dict",
    "stage_robocasa_runtime",
    "validate_split_access",
]
