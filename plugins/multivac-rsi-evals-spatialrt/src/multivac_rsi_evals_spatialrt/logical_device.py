"""SpatialRT leased Logical Device Collection plugin (docs/RFC_LOGICAL_DEVICES.md §6 · PR 3B).

Exposes SpatialRT simulator tracks (``nav3d``, ``isaaclab``, ``robocasa_vla``) as a
multi-member Logical Device **Collection** in **leased** access mode only:

- Reuses existing ``PolicyGateway`` training leases, read-only SDKs, and ``lease.exec``;
  never allocates leases during discovery/binding and never wraps or exposes
  ``ComputeDeviceRuntime.call()``.
- Enforces explicit member selection (Collection cannot grant wildcard access across
  tracks) and explicit device selection when a run binds multiple simulators.
- Enforces BOTH split policy (``train`` only) AND physical mount isolation (rejects
  binding if any training mount overlaps or symlinks into forbidden eval/val/test
  paths — never relies solely on an SDK ``split`` argument).
- Requires explicit approval of isolated user-code execution inside the lease
  (``allow_user_code_in_lease=True``); fails closed otherwise.
- Declares factual, code-verified per-track observation, action, and offline export
  contracts (explicitly documenting that ``isaaclab`` offline ``save_frames``
  exports primary ``rgbd_agentview`` only).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from multivac_rsi.logical_devices.contracts import (
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    STATE_SCHEMA,
)
from multivac_rsi.logical_devices.registry import BoundDeviceSet

CAPABILITY_ID = "sim.collect"
ALLOWED_SPLITS: frozenset[str] = frozenset({"train"})
FORBIDDEN_SPLITS: frozenset[str] = frozenset({"dev", "val", "validation", "test", "target", "heldout", "eval", "all"})

#: Factual, code-verified track metadata matching env_api.py, collector.py, and robocasa_srt_env.py.
TRACK_SPECS: dict[str, dict[str, Any]] = {
    "nav3d": {
        "device_class": "simulator",
        "description": "SpatialRT batched pure-CUDA 3D drone navigation simulator (RGB-D, leased train split)",
        "sdk_module": "multivac_rsi_evals_spatialrt.env_api",
        "sdk_entrypoint": "SpatialRTNav3DEnv",
        "collector_entrypoint": "multivac_rsi_evals_spatialrt.collector:SpatialRTDataCollector",
        "observation_sources": ["nav3d_train_rgbd"],
        "observation_contract": {
            "pure_vision": True,
            "keys": {
                "rgbd": {"shape": ["N", "H", "W", 4], "dtype": "float16"},
                "rgb": {"shape": ["N", "H", "W", 3], "dtype": "float16"},
                "depth": {"shape": ["N", "H", "W", 1], "dtype": "float16"},
                "position": {"shape": ["N", 3], "dtype": "float32"},
                "yaw": {"shape": ["N"], "dtype": "float32"},
                "goal": {"shape": ["N", 3], "dtype": "float32"},
                "rel_goal": {"shape": ["N", 3], "dtype": "float32"},
                "step": {"shape": [], "dtype": "int"},
            },
        },
        "action_contract": {
            "dim": 4,
            "names": ["dx", "dy", "dz", "dyaw"],
        },
        "export_manifest_contract": {
            "schema_version": "multivac_rsi.spatialrt_collection.v1",
            "manifest_file": "collection_manifest.json",
            "episodes_file": "episodes.jsonl",
            "frames_format": "frames/ep_XXXXX.npz",
            "frames_views": ["rgbd"],
            "npz_keys": ["rgbd", "actions", "rewards"],
        },
    },
    "isaaclab": {
        "device_class": "simulator",
        "description": "SpatialRT batched pure-CUDA IsaacLab tabletop manipulation simulator (dual-view RGB-D, leased train split)",
        "sdk_module": "multivac_rsi_evals_spatialrt.env_api",
        "sdk_entrypoint": "SpatialRTIsaacLabEnv",
        "collector_entrypoint": "multivac_rsi_evals_spatialrt.collector:SpatialRTDataCollector",
        "observation_sources": ["isaaclab_train_rgbd"],
        "observation_contract": {
            "pure_vision": True,
            "keys": {
                "rgb_agentview": {"shape": ["N", "H", "W", 3], "dtype": "float16"},
                "depth_agentview": {"shape": ["N", "H", "W", 1], "dtype": "float16"},
                "rgb_wrist": {"shape": ["N", "H", "W", 3], "dtype": "float16"},
                "depth_wrist": {"shape": ["N", "H", "W", 1], "dtype": "float16"},
                "proprio": {"shape": ["N", 7], "dtype": "float32"},
                "ee_pos": {"shape": ["N", 3], "dtype": "float32"},
                "goal_pos": {"shape": ["N", 3], "dtype": "float32"},
                "gripper": {"shape": ["N"], "dtype": "float32"},
                "object_grasped": {"shape": ["N"], "dtype": "bool"},
            },
        },
        "action_contract": {
            "dim": 4,
            "names": ["dx", "dy", "dz", "gripper_cmd"],
        },
        "export_manifest_contract": {
            "schema_version": "multivac_rsi.spatialrt_collection.v1",
            "manifest_file": "collection_manifest.json",
            "episodes_file": "episodes.jsonl",
            "frames_format": "frames/ep_XXXXX.npz",
            "frames_views": ["rgbd_agentview"],
            "offline_export_note": (
                "Online obs provides dual-view RGB-D (agentview + wrist); offline collector save_frames "
                "exports primary rgbd_agentview only."
            ),
            "npz_keys": ["rgbd", "actions", "rewards"],
        },
    },
    "robocasa_vla": {
        "device_class": "simulator",
        "description": "SpatialRT pure-CPU MuJoCo + pure-CUDA SpatialRT RoboCasa365 VLA kitchen simulator (RGB + 16-dim proprio, leased train split)",
        "sdk_module": "multivac_rsi_evals_spatialrt.robocasa_srt_env",
        "sdk_entrypoint": "create_train_env",
        "collector_entrypoint": "multivac_rsi_evals_spatialrt.robocasa_srt_env:create_train_env",
        "observation_sources": ["robocasa_train_rgb_proprio"],
        "observation_contract": {
            "pure_vision": False,
            "cameras": ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"],
            "keys": {
                "images.robot0_agentview_left": {"shape": ["H", "W", 3], "dtype": "uint8"},
                "images.robot0_agentview_right": {"shape": ["H", "W", 3], "dtype": "uint8"},
                "images.robot0_eye_in_hand": {"shape": ["H", "W", 3], "dtype": "uint8"},
                "state": {"shape": [16], "dtype": "float32"},
                "instruction": {"shape": [], "dtype": "str"},
                "step": {"shape": [], "dtype": "int"},
            },
            "state_layout": [
                "state.base_position(3)",
                "state.base_rotation(4)",
                "state.end_effector_position_relative(3)",
                "state.end_effector_rotation_relative(4)",
                "state.gripper_qpos(2)",
            ],
        },
        "action_contract": {
            "dim": 12,
            "layout": "SmolVLAPolicy 12-dim RoboCasa action vector",
        },
        "export_manifest_contract": {
            "schema_version": "multivac_rsi.spatialrt_robocasa_collection.v1",
            "modality": "rgb_and_proprio_16d",
            "heldout_kitchens_excluded": "TARGET_KITCHENS (i,i) for i in 1..10",
            "pure_compute_env": {"MUJOCO_GL": "disabled"},
        },
    },
}


def _paths_overlap(a: Path, b: Path) -> bool:
    """Return True if resolved path a is equal to, inside, or an ancestor of resolved path b."""
    ra = a.resolve()
    rb = b.resolve()
    try:
        ra.relative_to(rb)
        return True
    except ValueError:
        pass
    try:
        rb.relative_to(ra)
        return True
    except ValueError:
        return False


def verify_train_mount_isolation(
    mounted_paths: Sequence[str | Path],
    forbidden_eval_paths: Sequence[str | Path],
) -> None:
    """Prove no training mount exposes or symlinks into held-out/validation/test materials (RFC §6)."""
    if not forbidden_eval_paths:
        return
    forbidden = [Path(p) for p in forbidden_eval_paths if str(p).strip()]
    for raw in mounted_paths:
        if not str(raw).strip():
            continue
        p = Path(raw)
        for fb in forbidden:
            if _paths_overlap(p, fb):
                raise DeviceConfigError(
                    "training lease mount overlaps forbidden evaluation/held-out material; binding refused",
                    code="eval_mount_isolation_violation",
                )
            # Also check direct child symlinks inside mounted directory if it exists
            if p.is_dir():
                for child in p.iterdir():
                    if child.is_symlink() and _paths_overlap(child, fb):
                        raise DeviceConfigError(
                            "training lease mount contains symlink into forbidden evaluation/held-out material",
                            code="eval_mount_isolation_violation",
                        )


def select_lease_env(bound_set: BoundDeviceSet, *, device_id: str) -> dict[str, str]:
    """Explicitly select ONE bound SpatialRT simulator device for a training lease request (RFC §6).

    When a run binds multiple simulator devices, callers must explicitly name ``device_id``;
    never auto-selects a wider scope or mixes tracks.
    """
    if not isinstance(device_id, str) or not device_id.strip():
        raise DeviceAccessError("explicit device_id is required to bind a simulator lease", code="missing_device_id")
    bound = bound_set.get(device_id)
    if bound is None or not isinstance(bound.device, SpatialRTLogicalDevice):
        raise DeviceAccessError("device or capability is not available", code="not_available")
    grant = bound.find_grant(CAPABILITY_ID, audience="outer_agent")
    if grant is None or grant.mode != "leased" or grant.split not in ALLOWED_SPLITS:
        raise DeviceAccessError("device or capability is not available", code="not_available")
    return {
        "MULTIVAC_SIM_DEVICE_ID": bound.device_id,
        "MULTIVAC_SIM_TRACK": bound.device.track,
        "MULTIVAC_SIM_SPLIT": grant.split,
        "MUJOCO_GL": "disabled",
    }


class SpatialRTLogicalDevice:
    """Leased-only LogicalDevice representing one SpatialRT simulator track.

    Intentionally does NOT implement :class:`ManagedOperations`: all simulation
    ``reset/step`` and batch collection run inside an approved training compute
    lease via ``lease.request`` / ``lease.exec`` / ``lease.release``.
    """

    def __init__(
        self,
        *,
        device_id: str,
        track: str,
        gateway: Any | None = None,
        max_gpus: int = 1,
        max_wall_s: int = 3600,
    ) -> None:
        if track not in TRACK_SPECS:
            raise DeviceConfigError(f"unsupported SpatialRT track {track!r}", code="unknown_member")
        self._device_id = str(device_id)
        self.track = track
        self._spec = TRACK_SPECS[track]
        self._gateway = gateway
        self._max_gpus = max(1, int(max_gpus))
        self._max_wall_s = max(60, int(max_wall_s))

    def describe(self) -> Mapping[str, Any]:
        leased_entry: dict[str, Any] = {
            "operations": ["lease.request", "lease.exec", "lease.release"],
            "gate_ops": ["lease.request", "lease.exec", "lease.release"],
            "lease_role": "train",
            "selected_device_id": self._device_id,
            "selected_member": self.track,
            "sdk_module": self._spec["sdk_module"],
            "sdk_entrypoint": self._spec["sdk_entrypoint"],
            "collector_entrypoint": self._spec["collector_entrypoint"],
            "allowed_splits": ["train"],
            "observation_contract": self._spec["observation_contract"],
            "action_contract": self._spec["action_contract"],
            "export_manifest_contract": self._spec["export_manifest_contract"],
            "pure_compute_env": {"MUJOCO_GL": "disabled"},
            "note": (
                "Use existing train compute lease entrypoints with this selected device_id; "
                "device.call does not accept leased capabilities."
            ),
        }
        return {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self._device_id,
            "device_class": self._spec["device_class"],
            "capabilities": [
                {
                    "capability_id": CAPABILITY_ID,
                    "version": "1",
                    "family": "collect",
                    "access_modes": ["leased"],
                    "audiences": ["outer_agent"],
                    "splits": ["train"],
                    "limits": {
                        "max_gpus": self._max_gpus,
                        "max_wall_s": self._max_wall_s,
                    },
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {},
                    },
                    "result_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {},
                    },
                    "completion_criteria": (
                        "Executed inside an approved train compute lease via lease.request/lease.exec/lease.release; "
                        "tensors remain local to the lease unless explicitly exported under workspace policy."
                    ),
                    "cancellation_supported": False,
                    "observation_sources": list(self._spec["observation_sources"]),
                    "leased_entry": leased_entry,
                }
            ],
        }

    def state(self) -> Mapping[str, Any]:
        active_train_leases = 0
        if self._gateway is not None and hasattr(self._gateway, "monitor_snapshot"):
            try:
                snap = self._gateway.monitor_snapshot()
                active_train_leases = sum(
                    1
                    for item in snap
                    if str(item.get("role", "") if isinstance(item, Mapping) else getattr(item, "role", "")).lower().endswith("train")
                    and str(item.get("state", "") if isinstance(item, Mapping) else getattr(item, "state", "")).upper()
                    not in {"RELEASED", "EXPIRED", "FAILED", "CANCELLED"}
                )
            except Exception:
                active_train_leases = 0
        return {
            "schema_version": STATE_SCHEMA,
            "device_id": self._device_id,
            "status": "ready",
            "track": self.track,
            "access_mode": "leased",
            "allowed_splits": ["train"],
            "active_train_leases": active_train_leases,
        }

    def close(self) -> None:
        """Idempotent no-op: shared PolicyGateway lifecycle stays owned by Host."""
        return None


class SpatialRTLogicalDeviceProvider:
    """Multi-member Collection provider for SpatialRT simulator tracks (nav3d, isaaclab, robocasa_vla)."""

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            track: {
                "device_class": spec["device_class"],
                "description": spec["description"],
                "access_modes": ["leased"],
                "allowed_splits": ["train"],
            }
            for track, spec in TRACK_SPECS.items()
        }

    def open(self, member: str, options: Mapping[str, Any]) -> SpatialRTLogicalDevice:
        if member not in TRACK_SPECS:
            raise DeviceConfigError(
                f"unknown SpatialRT track member {member!r}; expected one of {sorted(TRACK_SPECS)}",
                code="unknown_member",
            )

        # RFC §6: Leased user-code execution in the isolated environment must be explicitly approved
        if not bool(options.get("allow_user_code_in_lease", False)):
            raise DeviceConfigError(
                "SpatialRT leased sim.collect requires explicit allow_user_code_in_lease=True approval",
                code="user_code_not_approved",
            )

        # RFC §6: Verify physical mount isolation (never rely solely on SDK split="train")
        mounted = options.get("mounted_paths", ())
        forbidden = options.get("forbidden_eval_paths", ())
        if isinstance(mounted, (str, Path)) or isinstance(forbidden, (str, Path)):
            raise DeviceConfigError("mounted_paths and forbidden_eval_paths must be sequences", code="invalid_config")
        verify_train_mount_isolation(mounted, forbidden)

        # Reject any attempt to configure forbidden splits
        raw_splits = options.get("allowed_splits", ("train",))
        if isinstance(raw_splits, str) or not isinstance(raw_splits, (list, tuple)) or not raw_splits:
            raise DeviceConfigError("allowed_splits must be a non-empty list", code="invalid_config")
        bad_splits = set(str(s) for s in raw_splits) - ALLOWED_SPLITS
        if bad_splits:
            raise DeviceConfigError(
                f"SpatialRT collection forbids non-train splits: {sorted(bad_splits)}",
                code="forbidden_split",
            )

        services = options.get("_host_services") or options.get("host_services") or {}
        gateway = services.get("gateway") if isinstance(services, Mapping) else None
        device_id = str(options.get("device_id") or f"sim_{member}")
        return SpatialRTLogicalDevice(
            device_id=device_id,
            track=member,
            gateway=gateway,
            max_gpus=int(options.get("max_gpus", 1)),
            max_wall_s=int(options.get("max_wall_s", 3600)),
        )
