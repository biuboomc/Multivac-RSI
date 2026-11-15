"""RoboCasa365 headless render smoke, run inside an rjob-gpu-render unit (C7 step 1).

No policy and no model: build one atomic kitchen task, take random actions,
render the three policy cameras at 256x256 through EGL, save the last frame as
a PNG and every frame as an mp4, decode the mp4 back, and call the
simulator's own ``_check_success``. One JSON line on stdout says what happened.

    /opt/robocasa-env/bin/python render_smoke.py \
        --robocasa-src DIR --robosuite-src DIR --asset ROOT [--asset ROOT ...] \
        --work DIR --out DIR [--task CloseFridge] [--steps 50] [--seed 0]

Upstream code and assets are mounted read-only. The robocasa package expects
its assets inside its own tree, so a private copy of the (small) source tree is
made under ``--work`` and every unpacked asset tree is linked into it; nothing
is written to the mounts.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time


def overlay(source: Path, target: Path) -> int:
    """Link ``source``'s entries into ``target``, merging directories that already exist; returns links made."""
    made = 0
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        destination = target / entry.name
        if entry.is_dir() and destination.is_dir() and not destination.is_symlink():
            made += overlay(entry, destination)
            continue
        if destination.exists() or destination.is_symlink():
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
            else:
                destination.unlink()
        destination.symlink_to(entry)
        made += 1
    return made


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robocasa-src", required=True)
    parser.add_argument("--robosuite-src", required=True)
    parser.add_argument("--asset", action="append", default=[],
                        help="ROOT[=SUBDIR]: an unpacked asset root and where under models/assets its top "
                             "directories belong (e.g. .../objs_lw/unpacked=objects)")
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", default="CloseFridge")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    facts: dict = {"task": args.task, "steps": args.steps, "seed": args.seed,
                   "env": {k: os.environ.get(k) for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM",
                                                          "NVIDIA_DRIVER_CAPABILITIES")}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        work = Path(args.work)
        tree = work / "robocasa"
        if tree.exists():
            shutil.rmtree(tree)
        shutil.copytree(args.robocasa_src, tree, symlinks=True)
        assets = tree / "robocasa" / "models" / "assets"
        links = 0
        for spec in args.asset:
            # ROOT=SUBDIR: the unpacked zip's top directories go into models/assets/SUBDIR
            # (download_kitchen_assets extracts each zip into its destination's parent).
            root, _, subdir = spec.partition("=")
            target = assets / subdir if subdir else assets
            for entry in sorted(Path(root).iterdir()):
                if entry.is_dir():
                    holder = target / entry.name
                    if holder.is_dir() and not holder.is_symlink():
                        links += overlay(entry, holder)
                    else:
                        target.mkdir(parents=True, exist_ok=True)
                        holder.symlink_to(entry)
                        links += 1
        facts["asset_links"] = links
        for name, value in (("MUJOCO_GL", "egl"), ("PYOPENGL_PLATFORM", "egl")):
            os.environ.setdefault(name, value)
        facts["env_used"] = {k: os.environ.get(k) for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM")}
        sys.path[:0] = [str(tree), str(Path(args.robosuite_src))]
        facts["copy_s"] = round(time.monotonic() - started, 2)

        import numpy as np
        import imageio.v2 as imageio
        from PIL import Image
        from robocasa.utils.env_utils import create_env

        cameras = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
        t0 = time.monotonic()
        env = create_env(args.task, camera_names=cameras, camera_widths=256, camera_heights=256,
                         seed=args.seed, split="pretrain", obj_registries=("lightwheel",))
        obs = env.reset()
        facts["reset_s"] = round(time.monotonic() - t0, 2)
        facts["layout_style"] = [getattr(env, "layout_id", None), getattr(env, "style_id", None)]
        facts["language"] = (env.get_ep_meta() or {}).get("lang") if hasattr(env, "get_ep_meta") else None
        facts["obs_keys"] = sorted(k for k in obs if k.endswith("_image") or "proprio" in k)
        low, high = env.action_spec
        facts["action_dim"] = int(np.asarray(low).shape[0])
        rng = np.random.default_rng(args.seed)
        frames = []
        t0 = time.monotonic()
        for _ in range(args.steps):
            obs, _reward, _done, _info = env.step(rng.uniform(low, high))
            # robosuite returns OpenGL-convention images (bottom row first).
            frames.append(np.concatenate([obs[c + "_image"][::-1] for c in cameras], axis=1))
        facts["step_s_mean"] = round((time.monotonic() - t0) / max(1, args.steps), 4)
        success = env._check_success()
        facts["check_success"] = success if isinstance(success, bool) else repr(success)
        facts["check_success_is_bool"] = isinstance(success, (bool, np.bool_))
        facts["check_success_type"] = type(success).__name__
        last = frames[-1]
        Image.fromarray(last).save(out / "last_frame.png")
        facts["frame_shape"] = list(last.shape)
        facts["frame_mean"] = float(last.mean())
        facts["frame_std"] = float(last.std())
        facts["frame_max"] = int(last.max())
        facts["png_not_black"] = bool(last.max() > 16 and last.std() > 2.0)
        imageio.mimwrite(out / "rollout.mp4", frames, fps=20, codec="libx264", quality=7, macro_block_size=8)
        decoded = imageio.mimread(out / "rollout.mp4", memtest=False)
        facts["mp4_bytes"] = (out / "rollout.mp4").stat().st_size
        facts["mp4_frames_decoded"] = len(decoded)
        facts["mp4_decodes"] = len(decoded) == len(frames) and tuple(decoded[0].shape) == tuple(frames[0].shape)
        env.close()
        facts["ok"] = bool(facts["png_not_black"] and facts["mp4_decodes"] and facts["check_success_is_bool"])
    except Exception as error:  # noqa: BLE001 -- the smoke reports any failure as a fact
        import traceback
        facts["ok"] = False
        facts["error"] = repr(error)[:500]
        facts["traceback"] = traceback.format_exc()[-3000:]
    facts["total_s"] = round(time.monotonic() - started, 2)
    print(json.dumps(facts, sort_keys=True, default=str))
    return 0 if facts.get("ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
