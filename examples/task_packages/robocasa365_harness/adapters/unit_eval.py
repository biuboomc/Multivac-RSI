"""RoboCasa365 evaluation inside one GPU-render unit: K simulator processes, one policy process.

Runs in the unit with the environment image's interpreter, never on the control host::

    /opt/robocasa-env/bin/python -I unit_eval.py SPEC.json

The spec (written by ``evaluation.py``) names the RoboCasa and robosuite sources,
the asset directories, the frozen checkpoint, the candidate harness and the
episodes. Three kinds of process take part:

- **this process** (evaluator): assembles the RoboCasa tree, samples the GPU,
  hands episodes out and is the only one that ever holds a result;
- **K simulator workers** (evaluator): build one kitchen per episode through
  upstream's ``RoboCasaGymEnv``, judge every step with ``_check_success`` and
  report to this process alone;
- **one policy process** (``policy_server.py``): the frozen smolvla and the
  candidate harness. It receives policy observations only -- three camera
  images, the 16-dim proprio state and the instruction -- and answers with one
  12-dim action. It never sees the simulator, a reward or a success flag; the
  only thing it can learn about an episode's end is that the next one starts.
  When the unit runs as root it runs as ``nobody``, so it cannot read this
  process's memory or the results directory either.

An episode ends on success or at the task's registered horizon (upstream's
LeRobot evaluation ends on success too).
"""
from __future__ import annotations

import json
import multiprocessing as mp
from multiprocessing.connection import Client
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
#: upstream LeRobot's RoboCasa state layout (lerobot.sim.integrations.robocasa._format_raw_obs)
STATE_KEYS = (("state.base_position", 3), ("state.base_rotation", 4),
              ("state.end_effector_position_relative", 3), ("state.end_effector_rotation_relative", 4),
              ("state.gripper_qpos", 2))
NOBODY = 65534

SAMPLER = r'''
import subprocess, sys, time
out = open(sys.argv[1], "a", buffering=1)
period = float(sys.argv[2])
while True:
    t = time.time()
    r = subprocess.run(["/usr/bin/nvidia-smi", "--query-gpu=power.draw,utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    line = r.stdout.strip().splitlines()[0] if r.stdout.strip() else "nan, nan, nan"
    out.write("%.3f, %s\n" % (t, line))
    time.sleep(max(0.0, period - (time.time() - t)))
'''


def mirror(source: Path, target: Path) -> None:
    """Real directories, files linked: RoboCasa writes a scratch MJCF next to each model it
    loads (robocasa/models/objects/objects.py), so every asset directory must be writable
    while the staged files themselves stay read-only on the shared volume."""
    for folder, dirs, files in os.walk(source):
        here = target / os.path.relpath(folder, source)
        here.mkdir(parents=True, exist_ok=True)
        for name in files:
            link = here / name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(Path(folder) / name)


def overlay(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        destination = target / entry.name
        if entry.is_dir() and destination.is_dir() and not destination.is_symlink():
            overlay(entry, destination)
            continue
        if destination.is_symlink() or destination.is_file():
            destination.unlink()
        elif destination.is_dir():
            shutil.rmtree(destination)
        if entry.is_dir():
            mirror(entry, destination)
        else:
            destination.symlink_to(entry)


def assemble(robocasa_src: str, assets: list[str], work: Path) -> Path:
    """A private RoboCasa tree with the asset directories linked into models/assets."""
    tree = work / "robocasa"
    if tree.exists():
        shutil.rmtree(tree)
    shutil.copytree(robocasa_src, tree, symlinks=True)
    root = tree / "robocasa" / "models" / "assets"
    for spec in assets:
        source, _, subdir = spec.partition("=")
        target = root / subdir if subdir else root
        for entry in sorted(Path(source).iterdir()):
            if entry.is_dir():
                holder = target / entry.name
                if holder.is_dir() and not holder.is_symlink():
                    overlay(entry, holder)
                else:
                    mirror(entry, holder)
    return tree


def flat_to_action_dict(action):
    """upstream LeRobot's 12-dim layout: base_motion 4, control_mode 1, eef pos 3, eef rot 3, gripper 1."""
    return {"action.base_motion": action[0:4], "action.control_mode": action[4:5],
            "action.end_effector_position": action[5:8], "action.end_effector_rotation": action[8:11],
            "action.gripper_close": action[11:12]}


def policy_observation(raw, step: int) -> dict:
    """What the policy process may see: images (HWC uint8, upright), the 16-dim state, the step index."""
    import numpy as np
    state = np.concatenate([np.asarray(raw[key], dtype=np.float32).reshape(-1)[:size] for key, size in STATE_KEYS])
    return {"images": {camera: np.ascontiguousarray(raw["video." + camera]) for camera in CAMERAS},
            "state": state.astype(np.float32), "step": step}


def simulator_worker(index: int, spec: dict, jobs, results) -> None:
    sys.path[:0] = [spec["robocasa_tree"], spec["robosuite_src"]]
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import numpy as np
    from robocasa.wrappers.gym_wrapper import RoboCasaGymEnv

    connection = None
    for _ in range(600):
        try:
            connection = Client(spec["socket"], authkey=bytes.fromhex(spec["authkey"]))
            break
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(1)
    if connection is None:
        results.put({"worker": index, "fatal": "policy process never listened"})
        return
    connection.send(("hello", index))
    timeout = float(spec["step_timeout_s"])
    while True:
        episode = jobs.get()
        if episode is None:
            break
        row = {"id": episode["id"], "task": episode["task"], "layout": episode["layout"],
               "style": episode["style"], "seed": episode["seed"], "worker": index, "success": False,
               "steps": 0, "error": None}
        started = time.monotonic()
        env = None
        try:
            env = RoboCasaGymEnv(env_name=episode["task"], camera_widths=256, camera_heights=256, split=None,
                                 seed=episode["seed"], obj_instance_split=spec["object_split"],
                                 obj_registries=tuple(spec["obj_registries"]),
                                 layout_and_style_ids=[(episode["layout"], episode["style"])])
            raw, _info = env.reset(seed=episode["seed"])
            instruction = (episode["task"] if spec.get("instruction", "lang") == "task_name"
                           else str(env.env.get_ep_meta().get("lang", "")))
            row["reset_s"] = round(time.monotonic() - started, 2)
            connection.send(("reset", instruction))
            reply = connection.recv() if connection.poll(timeout) else ("error", "harness reset timed out")
            if reply[0] != "ok":
                raise HarnessFault(str(reply[1]))
            rollout_started = time.monotonic()
            for step in range(int(episode["horizon"])):
                connection.send(("act", policy_observation(raw, step)))
                if not connection.poll(timeout):
                    raise HarnessFault("no action within %ss" % timeout)
                kind, payload = connection.recv()
                if kind != "action":
                    raise HarnessFault(str(payload))
                action = np.asarray(payload, dtype=np.float64).reshape(-1)
                if action.shape != (12,) or not np.all(np.isfinite(action)):
                    raise HarnessFault("action must be 12 finite numbers")
                raw, _reward, _done, _truncated, info = env.step(flat_to_action_dict(np.clip(action, -1.0, 1.0)))
                row["steps"] = step + 1
                if bool(info.get("success", False)):
                    row["success"] = True
                    break
            row["rollout_s"] = round(time.monotonic() - rollout_started, 2)
        except HarnessFault as fault:
            row["error"] = "harness: " + str(fault)[:300]
        except Exception as error:  # noqa: BLE001 -- a simulator fault is recorded, not raised
            import traceback
            frame = traceback.extract_tb(error.__traceback__)[-1] if error.__traceback__ else None
            where = " at %s:%s" % (Path(frame.filename).name, frame.lineno) if frame else ""
            row["error"] = ("simulator: " + repr(error)[:240] + where + (" " + str(getattr(error, "filename", "") or ""))[:120]).strip()
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
        row["wall_s"] = round(time.monotonic() - started, 2)
        results.put(row)
    connection.send(("bye", index))
    connection.close()


class HarnessFault(Exception):
    """The policy process answered with something other than a valid action."""


CAP_CHOWN, CAP_SETGID, CAP_SETUID = 0, 6, 7


def holds_capabilities(*bits: int) -> bool:
    """Whether this process's effective capability set holds every given bit (Linux CapEff)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("CapEff:"):
                effective = int(line.split()[1], 16)
                return all(effective >> bit & 1 for bit in bits)
    except (OSError, ValueError):
        pass
    return False


def rows_digest(rows: list) -> str:
    """SHA-256 of the episode rows, as the evaluator's own stdout states it beside results.json."""
    import hashlib
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def gpu_summary(path: Path, start: float, end: float) -> dict:
    rows = []
    for line in path.read_text().splitlines() if path.is_file() else ():
        try:
            stamp, power, util, memory = (float(x) for x in line.split(","))
        except ValueError:
            continue
        if start <= stamp <= end:
            rows.append((power, util, memory))
    if not rows:
        return {"samples": 0}
    n = len(rows)
    util = sorted(u for _, u, _ in rows)
    return {"samples": n, "power_w_mean": round(sum(p for p, _, _ in rows) / n, 1),
            "power_w_max": round(max(p for p, _, _ in rows), 1),
            "util_pct_mean": round(sum(util) / n, 1), "util_pct_p50": util[n // 2], "util_pct_max": util[-1],
            "util_pct_ge50_share": round(sum(1 for u in util if u >= 50) / n, 3),
            "memory_mib_max": max(m for _, _, m in rows)}


def main() -> int:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    root = os.geteuid() == 0
    if root:
        os.chmod(out, 0o700)
    tree = assemble(spec["robocasa_src"], spec["assets"], Path(spec["work"]))
    spec["robocasa_tree"] = str(tree)
    spec["authkey"] = os.urandom(16).hex()
    # The policy process's socket and home live on the unit's own filesystem, not under
    # ``work``: on the platform ``work`` sits on the shared run mount, where root cannot
    # chown (c7-harness-20261116g: "Operation not permitted" handing the home to nobody).
    rendezvous = Path(tempfile.mkdtemp(prefix="robocasa-policy-", dir=spec.get("local_tmp") or "/tmp"))
    os.chmod(rendezvous, 0o777)
    spec["socket"] = str(rendezvous / "policy.sock")
    server_spec = {key: spec[key] for key in ("checkpoint", "vlm_config", "harness", "socket", "authkey",
                                              "workers", "batch_window_ms", "device")}
    can_drop = root and holds_capabilities(CAP_CHOWN, CAP_SETGID, CAP_SETUID)
    server_spec["drop_to"] = NOBODY if can_drop and spec.get("drop_privileges", True) else None
    server_spec["home"] = str(rendezvous / "home")
    server_spec_path = rendezvous / "server_spec.json"
    server_spec_path.write_text(json.dumps(server_spec), encoding="utf-8")
    os.chmod(server_spec_path, 0o644)

    samples = out / "gpu_samples.csv"
    sampler = subprocess.Popen([sys.executable, "-I", "-c", SAMPLER, str(samples), str(spec.get("gpu_sample_s", 1.0))])
    server_log = open(out / "policy_server.log", "w")
    server = subprocess.Popen([sys.executable, "-I", str(Path(__file__).with_name("policy_server.py")),
                               str(server_spec_path)], stdout=server_log, stderr=subprocess.STDOUT,
                              cwd=str(rendezvous))
    context = mp.get_context("spawn")
    jobs, results = context.Queue(), context.Queue()
    workers = [context.Process(target=simulator_worker, args=(i, spec, jobs, results))
               for i in range(int(spec["workers"]))]
    started = time.time()
    rows, fatal = [], []
    try:
        for worker in workers:
            worker.start()
        for episode in spec["episodes"]:
            jobs.put(episode)
        for _ in workers:
            jobs.put(None)
        deadline = time.monotonic() + float(spec["wall_s"])
        while len(rows) < len(spec["episodes"]) and time.monotonic() < deadline:
            if server.poll() is not None:
                fatal.append("policy process exited with %s" % server.returncode)
                break
            try:
                row = results.get(timeout=5)
            except Exception:  # noqa: BLE001 -- queue.Empty; keep waiting within the wall budget
                if not any(worker.is_alive() for worker in workers):
                    fatal.append("every simulator worker exited")
                    break
                continue
            if "fatal" in row:
                fatal.append(row["fatal"])
            else:
                rows.append(row)
        if len(rows) < len(spec["episodes"]) and not fatal:
            fatal.append("wall budget spent")
    finally:
        ended = time.time()
        for worker in workers:
            worker.join(timeout=30)
            if worker.is_alive():
                worker.kill()
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        sampler.terminate()
        sampler.wait(timeout=10)
        server_log.close()
    by_task: dict[str, dict] = {}
    for row in rows:
        entry = by_task.setdefault(row["task"], {"episodes": 0, "successes": 0, "errors": 0})
        entry["episodes"] += 1
        entry["successes"] += int(row["success"])
        entry["errors"] += int(row["error"] is not None)
    for entry in by_task.values():
        entry["success_rate"] = round(entry["successes"] / entry["episodes"], 4)
    steps = sum(row["steps"] for row in rows)
    report = {"schema": "robocasa365.unit_eval.v1", "ok": not fatal and len(rows) == len(spec["episodes"]),
              "fatal": fatal, "episodes": len(spec["episodes"]), "completed": len(rows),
              "workers": int(spec["workers"]), "wall_s": round(ended - started, 1),
              "env_steps": steps, "env_steps_per_s": round(steps / max(1e-9, ended - started), 1),
              "isolation": {"policy_process_uid": server_spec["drop_to"] if server_spec["drop_to"] else os.geteuid(),
                            "evaluator_uid": os.geteuid(),
                            "privilege_drop": "nobody" if server_spec["drop_to"] else (
                                "unavailable: the unit holds no CAP_CHOWN/SETUID/SETGID" if root and not can_drop
                                else "not requested" if root else "unit not root")},
              "gpu": gpu_summary(samples, started, ended), "by_task": by_task, "rows": rows,
              "rows_sha256": rows_digest(rows)}
    (out / "results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "rows"}, sort_keys=True))
    return 0 if report["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
