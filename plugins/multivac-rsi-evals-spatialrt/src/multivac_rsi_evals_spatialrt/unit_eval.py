"""In-unit pure-CUDA SpatialRT evaluator executed inside a compute GPU lease (zero EGL / zero Xid 109)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from multivac_rsi_evals_spatialrt.env_api import (
    LoadedPolicy,
    SpatialRTIsaacLabEnv,
    SpatialRTNav3DEnv,
    split_seed,
)
from multivac_rsi_evals_spatialrt.safety import assert_pure_compute_environment


def _parse_power_csv(path_str: str | None) -> dict[str, Any] | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    # Skip up to 2 warmup lines if we have enough samples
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


def evaluate_unit(spec: dict[str, Any]) -> dict[str, Any]:
    os.environ["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility"
    pure_compute_pre = assert_pure_compute_environment()

    track = str(spec["track"])
    split = str(spec["split"])
    num_episodes = int(spec.get("num_episodes", 128))
    num_envs = min(int(spec.get("num_envs", 128)), max(1, num_episodes))
    width = int(spec.get("width", 128))
    height = int(spec.get("height", 128))
    horizon = int(spec.get("horizon", 45 if track == "nav3d" else 50))
    device = str(spec.get("device", "cuda:0"))
    candidate_path = Path(spec["candidate_path"])
    capsule_path = spec.get("capsule_path")

    if track == "nav3d":
        env = SpatialRTNav3DEnv(
            num_envs=num_envs,
            width=width,
            height=height,
            horizon=horizon,
            capsule_path=capsule_path,
            device=device,
            enforce_pure_compute=True,
        )
    elif track == "isaaclab":
        env = SpatialRTIsaacLabEnv(
            num_envs=num_envs,
            width=width,
            height=height,
            horizon=horizon,
            capsule_path=capsule_path,
            device=device,
            enforce_pure_compute=True,
        )
    else:
        raise ValueError(f"unsupported SpatialRT track: {track!r}")

    import torch

    policy = LoadedPolicy(candidate_path, device=device)

    def _run_pass(*, counterfactual: bool, seed_offset: int) -> dict[str, Any]:
        total = 0
        succ = 0
        coll = 0
        grasped = 0
        spl_sum = 0.0
        steps_total = 0
        errors = 0
        last_err: str | None = None
        t0 = time.perf_counter()

        while total < num_episodes:
            take = min(num_envs, num_episodes - total)
            seeds = [split_seed(split, seed_offset + total + i) for i in range(num_envs)]
            try:
                obs = env.reset(seeds=seeds, counterfactual=counterfactual)
                policy.reset(
                    {
                        "split": split,
                        "track": track,
                        "counterfactual": counterfactual,
                        "seeds": seeds,
                    }
                )
                last_info: dict[str, Any] = {}
                for _ in range(horizon):
                    act = policy.act(obs)
                    obs, _rew, done, last_info = env.step(act)
                    steps_total += num_envs
                    if bool(torch.all(done)):
                        break
                s_np = last_info["success"].detach().cpu().numpy()[:take]
                succ += int(s_np.sum())
                if "collision" in last_info:
                    coll += int(last_info["collision"].detach().cpu().numpy()[:take].sum())
                if "grasped" in last_info:
                    grasped += int(last_info["grasped"].detach().cpu().numpy()[:take].sum())
                if "spl" in last_info:
                    spl_sum += float(last_info["spl"].detach().cpu().numpy()[:take].sum())
                else:
                    spl_sum += float(s_np.sum())
            except Exception as exc:  # noqa: BLE001
                errors += take
                last_err = f"{type(exc).__name__}: {exc}"
            total += take

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        out = {
            "episodes": total,
            "success_rate": succ / max(total, 1),
            "spl": spl_sum / max(total, 1),
            "collision_rate": coll / max(total, 1),
            "grasp_rate": grasped / max(total, 1),
            "episode_error_rate": errors / max(total, 1),
            "fps": steps_total / elapsed,
            "wall_s": round(elapsed, 3),
        }
        if last_err:
            out["last_error"] = last_err
        return out

    try:
        nominal = _run_pass(counterfactual=False, seed_offset=0)
        cf_enabled = bool(spec.get("evaluate_counterfactual", True))
        counterfactual = _run_pass(counterfactual=True, seed_offset=10_000) if cf_enabled else None
    finally:
        env.close()

    pure_compute_post = assert_pure_compute_environment()

    if track == "nav3d":
        cf_sr = counterfactual["success_rate"] if counterfactual else nominal["success_rate"]
        combined_sr = 0.5 * (nominal["success_rate"] + cf_sr)
        metrics = {
            "success_rate": round(combined_sr, 6),
            "nominal_success_rate": round(nominal["success_rate"], 6),
            "counterfactual_sr": round(cf_sr, 6),
            "spl": round(
                0.5 * (nominal["spl"] + (counterfactual["spl"] if counterfactual else nominal["spl"])),
                6,
            ),
            "collision_rate": round(
                0.5 * (nominal["collision_rate"] + (counterfactual["collision_rate"] if counterfactual else nominal["collision_rate"])),
                6,
            ),
            "episode_error_rate": round(
                max(nominal["episode_error_rate"], counterfactual["episode_error_rate"] if counterfactual else 0.0),
                6,
            ),
        }
    else:
        cf_sr = counterfactual["success_rate"] if counterfactual else nominal["success_rate"]
        combined_sr = 0.5 * (nominal["success_rate"] + cf_sr)
        metrics = {
            "success_rate": round(combined_sr, 6),
            "nominal_success_rate": round(nominal["success_rate"], 6),
            "elevated_goal_sr": round(cf_sr, 6),
            "grasp_rate": round(
                0.5 * (nominal["grasp_rate"] + (counterfactual["grasp_rate"] if counterfactual else nominal["grasp_rate"])),
                6,
            ),
            "episode_error_rate": round(
                max(nominal["episode_error_rate"], counterfactual["episode_error_rate"] if counterfactual else 0.0),
                6,
            ),
        }

    result: dict[str, Any] = {
        "schema_version": "multivac_rsi.spatialrt_unit_result.v1",
        "track": track,
        "split": split,
        "pure_vision": True,
        "metrics": metrics,
        "nominal": nominal,
        "counterfactual": counterfactual,
        "physics_backend": getattr(env, "physics_backend", "spatialrt_cuda"),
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
        raise SystemExit("usage: python -m multivac_rsi_evals_spatialrt.unit_eval SPEC.json")
    spec_path = Path(args[0])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    result = evaluate_unit(spec)
    out_path = spec.get("output_path")
    if out_path:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
