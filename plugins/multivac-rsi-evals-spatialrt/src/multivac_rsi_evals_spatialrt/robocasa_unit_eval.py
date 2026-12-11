"""In-unit frozen-inference-shell weights-only SmolVLA evaluator on RoboCasa365 + SpatialRT.

Runs inside a leased ``Role.HEVAL`` H200 pure-CUDA GPU unit::

    /opt/robocasa-env/bin/python -m multivac_rsi_evals_spatialrt.robocasa_unit_eval /job/unit_spec.json

Security and scientific guarantees:
- Pure-CUDA compute ONLY: enforces ``NVIDIA_DRIVER_CAPABILITIES=compute,utility`` and calls
  ``assert_pure_compute_environment()`` before and after evaluation (``loaded_graphics_libs == []``).
- STRICT weights-only candidates: ``validate_vla_weights_candidate()`` hard-rejects any Python
  files (``.py``, ``.pyc``, ``.pyo``, ``__pycache__``) or symlinks inside the candidate directory
  so an Agent can never bypass VLA training by submitting rule-based Python control code.
- Frozen inference shell: ``FrozenSmolVLARunner`` executes the exact baseline SmolVLA open-loop
  chunk loop (``predict_chunk(images, state, instruction)`` -> execute ``n_action_steps`` actions
  -> repeat), loading either full SmolVLA checkpoints, merged PEFT/LoRA adapters on top of the
  base ``smolvla_robocasa`` checkpoint, or the Host-bound base checkpoint for reference runs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Mapping, Sequence

from multivac_rsi_evals_spatialrt.safety import assert_pure_compute_environment

CAMERAS: tuple[str, ...] = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)

ATOMIC_SEEN_DEV_TASKS: tuple[str, ...] = (
    "CloseFridge",
    "OpenDrawer",
    "TurnOnMicrowave",
    "PickPlaceCounterToCabinet",
    "NavigateKitchen",
    "CoffeeSetupMug",
)

ATOMIC_SEEN_TEST_TASKS: tuple[str, ...] = (
    "CloseBlenderLid",
    "CloseToasterOvenDoor",
    "OpenCabinet",
    "OpenStandMixerHead",
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
    "SlideDishwasherRack",
    "TurnOffStove",
    "TurnOnElectricKettle",
    "TurnOnSinkFaucet",
)

ATOMIC_SEEN_12_TASKS: tuple[str, ...] = ATOMIC_SEEN_TEST_TASKS

ATOMIC_SEEN_HORIZONS: dict[str, int] = {
    "CloseBlenderLid": 900,
    "CloseFridge": 900,
    "CloseToasterOvenDoor": 450,
    "CoffeeSetupMug": 600,
    "NavigateKitchen": 450,
    "OpenCabinet": 1050,
    "OpenDrawer": 750,
    "OpenStandMixerHead": 450,
    "PickPlaceCounterToCabinet": 750,
    "PickPlaceCounterToStove": 600,
    "PickPlaceDrawerToCounter": 750,
    "PickPlaceSinkToCounter": 900,
    "PickPlaceToasterToCounter": 600,
    "SlideDishwasherRack": 450,
    "TurnOffStove": 750,
    "TurnOnElectricKettle": 450,
    "TurnOnMicrowave": 450,
    "TurnOnSinkFaucet": 600,
}

ATOMIC_SEEN_KITCHEN_EXCLUSIONS: dict[str, list[list[int]]] = {
    "CloseBlenderLid": [[4, 4], [9, 9]],
}

DEFAULT_SPLIT_KITCHENS: dict[str, list[list[int]]] = {
    "dev": [[1, 1], [2, 2], [3, 3]],
    "validation": [[4, 4], [5, 5], [6, 6]],
    "test": [[7, 7], [8, 8], [9, 9], [10, 10]],
}

DEFAULT_SPLIT_SEED_BASES: dict[str, int] = {
    "dev": 100000,
    "validation": 200000,
    "test": 300000,
}

FORBIDDEN_PYTHON_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".pyc", ".pyo", ".pyd", ".pyi", ".pyw"}
)
FULL_WEIGHT_FILENAMES: tuple[str, ...] = ("model.safetensors", "pytorch_model.bin")
LORA_WEIGHT_FILENAMES: tuple[str, ...] = ("adapter_model.safetensors", "adapter_model.bin")
BASELINE_DESCRIPTOR_FILENAME = "baseline_weights.json"
DEFAULT_MAX_WEIGHTS_BYTES = 4 * 1024 * 1024 * 1024


def validate_vla_weights_candidate(
    path: str | Path,
    *,
    reference: bool = False,
    max_bytes: int = DEFAULT_MAX_WEIGHTS_BYTES,
) -> str:
    """Validate a strict weights-only SmolVLA candidate directory.

    Returns one of ``"full"``, ``"lora"``, or ``"baseline_reference"``.
    Hard-rejects any Python files (``.py``/``.pyc``/``.pyo``/``__pycache__``) or symlinks.
    """
    root = Path(path)
    if not root.exists():
        raise ValueError(f"VLA weights candidate path does not exist: {root}")
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"VLA weights candidate must be a directory: {root}")

    total_bytes = 0
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink():
            raise ValueError(f"VLA weights candidate must not contain symlinks: {entry.name}")
        if entry.is_dir():
            if entry.name == "__pycache__":
                raise ValueError(
                    "weights candidate must not contain Python code; inference shell is frozen"
                )
            continue
        if entry.suffix.lower() in FORBIDDEN_PYTHON_SUFFIXES:
            raise ValueError(
                "weights candidate must not contain Python code; inference shell is frozen"
            )
        total_bytes += entry.stat().st_size

    if total_bytes > max_bytes:
        raise ValueError(
            f"VLA weights candidate exceeds size limit ({total_bytes} > {max_bytes})"
        )

    has_full_weights = any((root / name).is_file() for name in FULL_WEIGHT_FILENAMES)
    has_full_config = (root / "config.json").is_file()
    if has_full_weights and has_full_config:
        try:
            cfg_obj = json.loads((root / "config.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"invalid config.json in VLA weights candidate: {exc}") from None
        if not isinstance(cfg_obj, dict):
            raise ValueError("config.json in VLA weights candidate must be a JSON object")
        return "full"

    has_lora_weights = any((root / name).is_file() for name in LORA_WEIGHT_FILENAMES)
    has_lora_config = (root / "adapter_config.json").is_file()
    if has_lora_weights and has_lora_config:
        try:
            adapter_cfg = json.loads(
                (root / "adapter_config.json").read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise ValueError(
                f"invalid adapter_config.json in VLA weights candidate: {exc}"
            ) from None
        if not isinstance(adapter_cfg, dict):
            raise ValueError(
                "adapter_config.json in VLA weights candidate must be a JSON object"
            )
        return "lora"

    baseline_desc = root / BASELINE_DESCRIPTOR_FILENAME
    if baseline_desc.is_file():
        if not reference:
            raise ValueError(
                "baseline_weights.json is only accepted when reference=True; "
                "submit a trained LoRA adapter or full SmolVLA checkpoint"
            )
        try:
            desc_obj = json.loads(baseline_desc.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"invalid baseline_weights.json descriptor: {exc}") from None
        if not isinstance(desc_obj, dict):
            raise ValueError("baseline_weights.json must be a JSON object")
        return "baseline_reference"

    raise ValueError(
        "VLA weights candidate must contain either full SmolVLA weights "
        "(model.safetensors/pytorch_model.bin + config.json) or a PEFT/LoRA adapter "
        "(adapter_model.safetensors/adapter_model.bin + adapter_config.json)"
    )


def _parse_power_csv(path_str: str | None) -> dict[str, Any] | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    body = lines[2:] if len(lines) > 4 else lines
    powers: list[float] = []
    utils: list[float] = []
    for line in body:
        parts = [c.strip() for c in line.split(",")]
        if len(parts) >= 3:
            try:
                powers.append(float(parts[1]))
                utils.append(float(parts[2]))
            except ValueError:
                continue
    if not powers:
        return None
    return {
        "samples": len(powers),
        "avg_w": round(statistics.mean(powers), 2),
        "min_w": round(min(powers), 2),
        "max_w": round(max(powers), 2),
        "avg_util_pct": round(statistics.mean(utils), 1) if utils else 0.0,
    }


def _detect_lora_target_on_inner_model(candidate_root: Path) -> bool:
    """Return True if adapter weight keys appear to target ``policy.model`` rather than ``policy``."""
    st_path = candidate_root / "adapter_model.safetensors"
    if not st_path.is_file():
        return False
    try:
        from safetensors import safe_open

        with safe_open(str(st_path), framework="pt", device="cpu") as fh:
            keys = list(fh.keys())
    except Exception:  # noqa: BLE001
        return False
    if not keys:
        return False
    # SmolVLAPolicy wraps inner architecture under `.model.` (`base_model.model.model.*`).
    # If adapter keys do NOT start with `base_model.model.model.` but do start with
    # `base_model.model.` (e.g., `base_model.model.vlm_with_expert.*`), the adapter was
    # trained on `policy.model`.
    has_outer = any(k.startswith("base_model.model.model.") for k in keys)
    has_inner_only = any(
        k.startswith("base_model.model.") and not k.startswith("base_model.model.model.")
        for k in keys
    )
    return has_inner_only and not has_outer


class FrozenSmolVLARunner:
    """100% frozen SmolVLA inference shell for weights-only evaluation.

    Matches baseline RoboCasa365 SmolVLA open-loop chunk execution:
    ``predict_chunk(images, state, instruction)`` -> execute ``n_action_steps`` actions -> repeat.
    """

    def __init__(
        self,
        candidate_path: str | Path,
        *,
        base_checkpoint: str | Path,
        vlm_config: str | Path,
        device: str = "cuda:0",
        n_action_steps: int | None = None,
        reference: bool = False,
    ) -> None:
        self.candidate_path = Path(candidate_path)
        self.base_checkpoint = Path(base_checkpoint)
        self.vlm_config = Path(vlm_config)
        self.device = str(device)
        self.reference = bool(reference)
        self.candidate_kind = validate_vla_weights_candidate(
            self.candidate_path, reference=self.reference
        )

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.processor.factory import load_pretrained_policy_processors

        self.torch = torch

        if self.candidate_kind == "full":
            weights_source = str(self.candidate_path)
        else:
            weights_source = str(self.base_checkpoint)

        config = PreTrainedConfig.from_pretrained(weights_source)
        config.vlm_model_name = str(self.vlm_config)
        config.load_vlm_weights = False
        config.device = self.device

        policy = SmolVLAPolicy.from_pretrained(weights_source, config=config)

        if self.candidate_kind == "lora":
            from peft import PeftModel

            target_inner = _detect_lora_target_on_inner_model(self.candidate_path)
            if target_inner and hasattr(policy, "model"):
                merged_inner = PeftModel.from_pretrained(
                    policy.model, str(self.candidate_path)
                ).merge_and_unload()
                policy.model = merged_inner
            else:
                try:
                    peft_model = PeftModel.from_pretrained(policy, str(self.candidate_path))
                    policy = peft_model.merge_and_unload()
                except Exception as first_exc:  # noqa: BLE001
                    if hasattr(policy, "model"):
                        try:
                            merged_inner = PeftModel.from_pretrained(
                                policy.model, str(self.candidate_path)
                            ).merge_and_unload()
                            policy.model = merged_inner
                        except Exception:  # noqa: BLE001
                            raise first_exc from None
                    else:
                        raise

        policy.to(self.device)
        policy.eval()
        self.policy = policy

        has_cand_processors = (
            (self.candidate_path / "policy_preprocessor.json").is_file()
            and (self.candidate_path / "policy_postprocessor.json").is_file()
        )
        proc_source = str(self.candidate_path) if has_cand_processors else str(self.base_checkpoint)
        self.preprocessor, self.postprocessor = load_pretrained_policy_processors(
            proc_source,
            preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": str(self.vlm_config)},
                "device_processor": {"device": self.device},
            },
        )

        self.chunk_size = int(getattr(config, "chunk_size", 50))
        default_steps = int(getattr(config, "n_action_steps", self.chunk_size))
        self.n_action_steps = max(
            1,
            min(
                self.chunk_size,
                int(n_action_steps if n_action_steps is not None else default_steps),
            ),
        )
        self._queue: list[Any] = []
        self._instruction: str = ""
        self.policy_calls: int = 0

    def reset(self, instruction: str = "") -> None:
        self._queue.clear()
        self._instruction = str(instruction)

    def predict_chunk(
        self,
        images: Mapping[str, Any],
        state: Any,
        instruction: str,
    ):
        """Return one unnormalised action chunk ``(chunk_size, 12)`` as a numpy array."""
        import numpy as np

        torch = self.torch
        observation: dict[str, Any] = {}
        for camera in CAMERAS:
            arr = np.asarray(images[camera], dtype=np.uint8)
            tensor = (
                torch.from_numpy(arr[None, ...])
                .permute(0, 3, 1, 2)
                .contiguous()
                .float()
                / 255.0
            )
            observation["observation.images." + camera] = tensor
        state_arr = np.asarray(state, dtype=np.float32).reshape(1, -1)
        observation["observation.state"] = torch.from_numpy(state_arr)
        observation["task"] = [str(instruction)]

        observation = self.preprocessor(observation)
        with torch.inference_mode():
            normalized = self.policy.predict_action_chunk(observation)
        size, steps, dims = normalized.shape
        actions = self.postprocessor(normalized.reshape(size * steps, dims).float().cpu())
        actions = actions.reshape(size, steps, -1).float().cpu().numpy()
        self.policy_calls += 1
        return actions[0]

    def act(self, obs: Mapping[str, Any], instruction: str | None = None):
        """Return the next 12-dim action using frozen open-loop chunk execution."""
        import numpy as np

        if not self._queue:
            instr = str(instruction if instruction is not None else self._instruction or obs.get("instruction", ""))
            chunk = self.predict_chunk(obs["images"], obs["state"], instr)
            n_take = min(self.n_action_steps, int(chunk.shape[0]))
            self._queue.extend(
                np.asarray(chunk[i], dtype=np.float64).reshape(-1) for i in range(n_take)
            )
        return self._queue.pop(0)


def build_episode_plan(
    *,
    split: str,
    tasks: Sequence[str] | None = None,
    kitchens: Sequence[Sequence[int]] | None = None,
    episodes_per_task: int = 2,
    seed_base: int | None = None,
    horizons: Mapping[str, int] | None = None,
    kitchen_exclusions: Mapping[str, Sequence[Sequence[int]]] | None = None,
    max_steps: int | None = None,
    seed_offset: int = 0,
) -> list[dict[str, Any]]:
    """Build deterministic episode list for held-out RoboCasa365 splits."""
    task_list = list(tasks) if tasks else list(ATOMIC_SEEN_12_TASKS)
    kitchen_pool = (
        [[int(k[0]), int(k[1])] for k in kitchens]
        if kitchens
        else list(DEFAULT_SPLIT_KITCHENS.get(split, DEFAULT_SPLIT_KITCHENS["test"]))
    )
    base_seed = int(
        seed_base
        if seed_base is not None
        else DEFAULT_SPLIT_SEED_BASES.get(split, 300000)
    )
    horizon_map = dict(ATOMIC_SEEN_HORIZONS)
    if horizons:
        for k, v in horizons.items():
            horizon_map[str(k)] = int(v)
    exclusions = (
        {str(k): [list(x) for x in v] for k, v in kitchen_exclusions.items()}
        if kitchen_exclusions is not None
        else {k: [list(x) for x in v] for k, v in ATOMIC_SEEN_KITCHEN_EXCLUSIONS.items()}
    )

    plan: list[dict[str, Any]] = []
    for task_index, task in enumerate(task_list):
        excluded = exclusions.get(task, [])
        valid_kitchens = [k for k in kitchen_pool if list(k) not in excluded]
        if not valid_kitchens:
            raise ValueError(
                f"RoboCasa task {task!r} has no buildable kitchen in split {split!r}"
            )
        raw_horizon = int(horizon_map.get(task, 600))
        eff_horizon = (
            min(raw_horizon, int(max_steps)) if max_steps is not None else raw_horizon
        )
        for ep_idx in range(int(episodes_per_task)):
            layout, style = valid_kitchens[ep_idx % len(valid_kitchens)]
            seed = base_seed + 1000 * task_index + ep_idx + int(seed_offset)
            plan.append(
                {
                    "id": f"{split}-{task}-{ep_idx:03d}",
                    "task": str(task),
                    "layout": int(layout),
                    "style": int(style),
                    "seed": int(seed),
                    "horizon": int(eff_horizon),
                }
            )
    return plan


def evaluate_robocasa_vla_unit(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Run frozen SmolVLA evaluation on RoboCasa365 + SpatialRT inside the GPU unit."""
    os.environ["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility"
    os.environ.pop("PYOPENGL_PLATFORM", None)
    if os.environ.get("MUJOCO_GL", "").lower() in ("egl", "glfw", "osmesa"):
        os.environ["MUJOCO_GL"] = "disabled"

    pure_compute_pre = assert_pure_compute_environment()

    split = str(spec.get("split", "dev"))
    device = str(spec.get("device", "cuda:0"))
    candidate_path = Path(spec["candidate_path"])
    base_checkpoint = Path(spec["base_checkpoint"])
    vlm_config = Path(spec["vlm_config"])
    reference = bool(spec.get("reference", False))
    n_action_steps = (
        int(spec["n_action_steps"]) if spec.get("n_action_steps") is not None else None
    )
    instruction_mode = str(spec.get("instruction", "task_name"))
    if instruction_mode not in ("task_name", "lang"):
        raise ValueError(f"instruction must be task_name or lang, got {instruction_mode!r}")

    image_size = int(spec.get("image_size", 256))
    object_split = str(spec.get("object_split", "target"))
    obj_registries = tuple(spec.get("obj_registries") or ("objaverse", "lightwheel"))
    max_steps = int(spec["max_steps"]) if spec.get("max_steps") is not None else None

    # Validate candidate weights before staging or loading anything.
    candidate_kind_detected = validate_vla_weights_candidate(
        candidate_path, reference=reference
    )

    # Build or read episode plan.
    if spec.get("episodes"):
        plan = [dict(ep) for ep in spec["episodes"]]
        if max_steps is not None:
            for ep in plan:
                ep["horizon"] = min(int(ep["horizon"]), max_steps)
    else:
        plan = build_episode_plan(
            split=split,
            tasks=spec.get("tasks"),
            kitchens=spec.get("kitchens"),
            episodes_per_task=int(spec.get("episodes_per_task", 2)),
            seed_base=spec.get("seed_base"),
            horizons=spec.get("horizons"),
            kitchen_exclusions=spec.get("kitchen_exclusions"),
            max_steps=max_steps,
            seed_offset=int(spec.get("seed_offset", 0)),
        )

    from multivac_rsi_evals_spatialrt.robocasa_srt_env import (
        RoboCasaSpatialRTEnv,
        stage_robocasa_runtime,
    )

    staged: dict[str, str] = {}
    if spec.get("robocasa_src") and spec.get("robosuite_src"):
        work_dir = Path(spec.get("work_dir") or "/tmp/spatialrt_robocasa_work")
        staged_raw = stage_robocasa_runtime(
            spec["robocasa_src"],
            spec["robosuite_src"],
            list(spec.get("assets") or ()),
            work_dir,
        )
        if isinstance(staged_raw, Mapping):
            staged = {str(k): str(v) for k, v in staged_raw.items()}
        else:
            staged = {
                "robocasa_tree": str(staged_raw),
                "robosuite_src": str(spec["robosuite_src"]),
            }

    t_load0 = time.perf_counter()
    runner = FrozenSmolVLARunner(
        candidate_path,
        base_checkpoint=base_checkpoint,
        vlm_config=vlm_config,
        device=device,
        n_action_steps=n_action_steps,
        reference=reference,
    )
    load_s = round(time.perf_counter() - t_load0, 3)

    rows: list[dict[str, Any]] = []
    t_eval0 = time.perf_counter()

    for ep in plan:
        task_name = str(ep["task"])
        layout = int(ep["layout"])
        style = int(ep["style"])
        seed = int(ep["seed"])
        horizon = int(ep["horizon"])
        ep_t0 = time.perf_counter()
        success = False
        steps_taken = 0
        error_msg: str | None = None
        env = None
        try:
            env = RoboCasaSpatialRTEnv(
                task_name,
                seed=seed,
                split=split,
                object_split=object_split,
                obj_registries=obj_registries,
                layout_and_style_ids=[(layout, style)],
                camera_names=CAMERAS,
                width=image_size,
                height=image_size,
                horizon=horizon,
                instruction_mode=instruction_mode,
                device=device,
                enforce_pure_compute=True,
                allow_eval_splits=True,
                robocasa_tree=staged.get("robocasa_tree"),
                robosuite_src=staged.get("robosuite_src"),
            )
            obs = env.reset(seed=seed)
            instr = (
                task_name
                if instruction_mode == "task_name"
                else str(obs.get("instruction") or task_name)
            )
            runner.reset(instr)

            for _ in range(horizon):
                action = runner.act(obs, instr)
                obs, _reward, done, info = env.step(action)
                steps_taken += 1
                if bool(info.get("success")):
                    success = True
                    break
                if bool(done):
                    break
        except Exception as exc:  # noqa: BLE001
            error_msg = (type(exc).__name__ + ": " + str(exc))[:240]
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass

        ep_wall = round(time.perf_counter() - ep_t0, 3)
        rows.append(
            {
                "id": str(ep["id"]),
                "task": task_name,
                "layout": layout,
                "style": style,
                "seed": seed,
                "horizon": horizon,
                "success": bool(success),
                "steps": int(steps_taken),
                "wall_s": float(ep_wall),
                "error": error_msg,
            }
        )

    total_wall_s = round(time.perf_counter() - t_eval0, 3)
    pure_compute_post = assert_pure_compute_environment()

    by_task: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = by_task.setdefault(
            row["task"],
            {"episodes": 0, "successes": 0, "errors": 0, "steps": 0, "wall_s": 0.0},
        )
        entry["episodes"] += 1
        entry["successes"] += int(bool(row["success"]))
        entry["errors"] += int(row["error"] is not None)
        entry["steps"] += int(row["steps"])
        entry["wall_s"] += float(row["wall_s"])

    per_task: dict[str, dict[str, Any]] = {}
    task_rates: list[float] = []
    for task_name in sorted(by_task):
        entry = by_task[task_name]
        n = max(1, int(entry["episodes"]))
        ok = int(entry["successes"])
        err = int(entry["errors"])
        sr = ok / float(n)
        entry["success_rate"] = round(sr, 6)
        task_rates.append(sr)
        note = f"succ={ok}/{n} err={err}"
        per_task[task_name] = {
            "measured_value": round(sr, 6),
            "seconds": round(float(entry["wall_s"]) / float(n), 3),
            "note": note[:128],
        }

    total_eps = max(1, len(rows))
    total_errors = sum(1 for r in rows if r["error"] is not None)
    total_steps = sum(int(r["steps"]) for r in rows)

    metrics = {
        "success_rate": round(
            sum(task_rates) / float(len(task_rates)) if task_rates else 0.0, 6
        ),
        "episode_error_rate": round(total_errors / float(total_eps), 6),
        "avg_episode_steps": round(total_steps / float(total_eps), 3),
    }

    result: dict[str, Any] = {
        "schema_version": "multivac_rsi.spatialrt_robocasa_vla_unit_result.v1",
        "track": "robocasa_vla",
        "split": split,
        "pure_vision": True,
        "frozen_inference_shell": True,
        "candidate_kind_detected": candidate_kind_detected,
        "physics_backend": "mujoco_cpu_spatialrt_cuda",
        "metrics": metrics,
        "per_task": per_task,
        "by_task": by_task,
        "rows": rows,
        "episodes": len(rows),
        "policy_calls": int(runner.policy_calls),
        "load_s": load_s,
        "wall_s": total_wall_s,
        "pure_compute_pre": pure_compute_pre,
        "pure_compute_post": pure_compute_post,
    }
    power_stats = _parse_power_csv(spec.get("power_samples_path"))
    if power_stats is not None:
        result["power_telemetry"] = power_stats
    return result


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit(
            "usage: python -m multivac_rsi_evals_spatialrt.robocasa_unit_eval SPEC.json"
        )
    spec_path = Path(args[0])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    result = evaluate_robocasa_vla_unit(spec)
    out_path = spec.get("output_path")
    if out_path:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "rows"}
    print(json.dumps(summary, sort_keys=True))
    return 0


__all__ = [
    "ATOMIC_SEEN_12_TASKS",
    "ATOMIC_SEEN_DEV_TASKS",
    "ATOMIC_SEEN_HORIZONS",
    "ATOMIC_SEEN_KITCHEN_EXCLUSIONS",
    "ATOMIC_SEEN_TEST_TASKS",
    "BASELINE_DESCRIPTOR_FILENAME",
    "CAMERAS",
    "DEFAULT_MAX_WEIGHTS_BYTES",
    "DEFAULT_SPLIT_KITCHENS",
    "DEFAULT_SPLIT_SEED_BASES",
    "FORBIDDEN_PYTHON_SUFFIXES",
    "FULL_WEIGHT_FILENAMES",
    "FrozenSmolVLARunner",
    "LORA_WEIGHT_FILENAMES",
    "build_episode_plan",
    "evaluate_robocasa_vla_unit",
    "main",
    "validate_vla_weights_candidate",
]

if __name__ == "__main__":
    raise SystemExit(main())
