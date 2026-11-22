#!/usr/bin/env python3
"""Release a GPU that an rjob lease is holding without doing any work.

The failure this exists for: in run ``opus5-20261101c`` a replay pod started, its
login shell wedged, and the controller's ssh sat in ``subprocess.run`` for 4h24m.
The pod stayed RUNNING on an H200, its sshd answered every keepalive, no
``ok=false`` was recorded on any ``layer.*`` event, and no process anywhere
reported a failure. The operator's rule is that a GPU job must draw more than
40 W, so that hold is a policy violation and not merely waste.

Two observations have to agree before anything is deleted, because either alone
has a legitimate explanation:

* **The device is doing nothing.** ``utilization.gpu`` is 0 in every sample of
  the window. ``power.draw`` cannot carry this signal on this hardware: an
  *idle* H200 here reads ~123 W against a 700 W limit and a loaded one ~494 W,
  so a 40 W test passes an idle card. Power is sampled and recorded for the
  operator's rule; utilisation is what discriminates.
* **The run is writing nothing.** No heartbeat file under the run tree has been
  touched during the window. A legitimate long step -- a model load, a
  checkpoint write, a four-hour score -- keeps at least one of these moving, or
  keeps the device busy, or both.

A probe that cannot answer counts as no evidence of work, so a pod that is
RUNNING but can no longer complete even a trivial non-login command is caught by
the same rule. Whether a lease holds a device at all is read from the run's own
``compute_device.jsonl`` rather than from the probe, so a pod wedged past ssh is
still actionable and a 0-GPU worker is never a candidate.

Only jobs named by a matched run's ``compute_device.jsonl`` are ever touched, so
a watchdog pointed at one run cannot reach another run's jobs.

    python3 scripts/gpu_lease_watchdog.py --site examples/sites/<site>.json \\
        --match 'ai4ai-arm-*' --window-s 1200
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ``rjob get`` prints one job line and one line per replica.
JOB_LINE = re.compile(r"rjob\s+(?P<name>[A-Za-z0-9._-]+)\s*:\s*(?P<state>[A-Za-z]+)")
REPLICA_LINE = re.compile(r"replica\s+(?P<name>[A-Za-z0-9._-]+)\s*:\s*(?P<state>[A-Za-z]+)")
# Heartbeat files, relative to a run directory. Stat calls only: the run tree
# also holds model copies, and walking those every cycle would cost more than
# the hold it is meant to catch.
HEARTBEATS = (
    "ledger.jsonl", "monitor_trajectory.jsonl", "gate_audit.jsonl", "compute_device.jsonl",
    "agent_process/stdout.log", "agent_process/stderr.log",
    "formal_host/ledger.jsonl", "formal_host/compute_device.jsonl",
    "formal_host/monitor_trajectory.jsonl",
)
SMI_PATHS = ("nvidia-smi", "/usr/bin/nvidia-smi", "/bin/nvidia-smi",
             "/usr/local/nvidia/bin/nvidia-smi")
SMI_QUERY = "--query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits"


def login_shell(argv: list[str], profile: str) -> list[str]:
    """Run one command with the site's controller profile sourced.

    ``rjob`` needs what that profile exports and this process does not inherit
    it, but a full login shell would also drag in the proxy banners that wedged
    the pod in the first place, so source exactly that one file and exec.
    """
    script = 'source "$1" >/dev/null 2>&1 || true; shift; exec "$@"'
    return ["bash", "-c", script, "_", profile, *argv]


def run_dirs(root: Path) -> list[Path]:
    """A run directory and every child run under it."""
    found = [root]
    children = root / "children"
    if children.is_dir():
        for child in sorted(children.iterdir()):
            inner = child / "run"
            if inner.is_dir():
                found.append(inner)
    return found


def gpu_handles(directory: Path) -> dict[str, dict]:
    """Jobs this directory's device journals say it still holds with a device.

    ``data`` events carry the rjob job name and the release flag; the capability
    ``record`` events carry the lease's requested ``spec``. Joining them on the
    lease id is what makes "does this job hold a GPU" answerable without ssh.
    """
    holders: dict[str, dict] = {}
    for journal in (directory / "compute_device.jsonl",
                    directory / "formal_host/compute_device.jsonl"):
        if not journal.is_file():
            continue
        lease_gpu: dict[str, float] = {}
        lease_role: dict[str, str] = {}
        latest: dict[str, dict] = {}
        try:
            lines = journal.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            record = event.get("record")
            if isinstance(record, dict):
                arguments = record.get("effective_arguments") or {}
                spec = arguments.get("spec") or {}
                lease = arguments.get("lease_id")
                if isinstance(lease, str) and isinstance(spec, dict):
                    try:
                        lease_gpu[lease] = max(lease_gpu.get(lease, 0.0), float(spec.get("gpu") or 0))
                    except (TypeError, ValueError):
                        pass
                    if isinstance(spec.get("role"), str):
                        lease_role[lease] = spec["role"]
                continue
            name = event.get("handle")
            data = event.get("data")
            if not isinstance(name, str) or not name or not isinstance(data, dict):
                continue
            latest[name] = data
        for name, data in latest.items():
            if data.get("released"):
                continue
            lease = data.get("lease_id")
            if not isinstance(lease, str) or lease_gpu.get(lease, 0.0) <= 0:
                continue  # a 0-GPU worker holds no device, so there is nothing to release
            holders[name] = {"lease_id": lease, "gpu": lease_gpu[lease],
                             "role": data.get("role") or lease_role.get(lease, ""),
                             "journal": str(journal)}
    return holders


def heartbeat(run: Path) -> float:
    """The newest heartbeat mtime anywhere in this run tree, or 0.0."""
    newest = 0.0
    for directory in run_dirs(run):
        for name in HEARTBEATS:
            try:
                newest = max(newest, (directory / name).stat().st_mtime)
            except OSError:
                pass
    return newest


def job_state(name: str, profile: str, timeout_s: int = 120) -> tuple[str, str, str]:
    """``(job state, replica name, replica state)`` for one job; '' when unknown."""
    try:
        done = subprocess.run(login_shell(["rjob", "get", name], profile),
                              capture_output=True, text=True, timeout=timeout_s,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return "", "", ""
    text = (done.stdout or "") + (done.stderr or "")
    job = ""
    for match in JOB_LINE.finditer(text):
        if match.group("name") == name:
            job = match.group("state").upper()
    replica = replica_state = ""
    for match in REPLICA_LINE.finditer(text):
        if match.group("name").startswith(name):
            replica, replica_state = match.group("name"), match.group("state").upper()
    return job, replica, replica_state


def device_sample(replica: str, site: dict, identity: Path, timeout_s: int = 45):
    """``(power_w, utilisation_pct, memory_mib)`` from inside the pod, or None.

    Deliberately *not* a login shell: the hang this guards against happened
    during login, and ``/usr/bin/nvidia-smi`` is on the default non-login PATH of
    the lease image anyway.
    """
    user = f"{replica}.{site['rjob_ssh_cluster_user']}+root.{site['rjob_ssh_namespace']}.pod"
    probe = "; ".join(f"{path} {SMI_QUERY} 2>/dev/null && exit 0" for path in SMI_PATHS)
    argv = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
            "-o", f"ConnectTimeout={max(5, timeout_s // 3)}",
            "-i", str(identity), f"{user}@{site['rjob_ssh_gateway']}", f"{probe}; exit 1"]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    for line in (done.stdout or "").splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            continue
        try:  # '[N/A]' appears on a card that does not report a reading
            return float(fields[0]), float(fields[1]), float(fields[2])
        except ValueError:
            continue
    return None


class Watchdog:
    def __init__(self, args, site: dict) -> None:
        self.args = args
        self.site = site
        self.profile = site.get("controller_profile") or "/dev/null"
        self.identity = Path(args.identity).expanduser()
        self.state_dir = Path(args.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.journal = self.state_dir / "watchdog.jsonl"
        self.quiet_since: dict[str, float] = {}
        self.last: dict[str, dict] = {}

    def record(self, event: dict) -> None:
        event = {"ts": round(time.time(), 3), "iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **event}
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
        print(json.dumps(event, sort_keys=True), flush=True)

    def targets(self) -> list[Path]:
        root = Path(self.site["runs_root"])
        named = [root / name for name in self.args.run]
        for pattern in self.args.match:
            named.extend(sorted(path for path in root.glob(pattern) if path.is_dir()))
        return [path for path in dict.fromkeys(named) if path.is_dir()]

    def cycle(self) -> None:
        window = float(self.args.window_s)
        now = time.monotonic()
        seen: set[str] = set()
        for run in self.targets():
            beat = heartbeat(run)
            beat_age = (time.time() - beat) if beat else float("inf")
            holders: dict[str, dict] = {}
            for directory in run_dirs(run):
                holders.update(gpu_handles(directory))
            for name, holder in holders.items():
                seen.add(name)
                job, replica, replica_state = job_state(name, self.profile)
                if replica_state != "RUNNING":
                    # Not running: it holds no device, and a job the scheduler has
                    # already ended is not this watchdog's business.
                    self.quiet_since.pop(name, None)
                    self.last[name] = {"run": str(run), "job_state": job,
                                       "replica_state": replica_state or "unknown", **holder}
                    continue
                sample = device_sample(replica, self.site, self.identity)
                status = {"run": str(run), "replica": replica, "job_state": job,
                          "replica_state": replica_state,
                          "power_w": sample[0] if sample else None,
                          "utilisation_pct": sample[1] if sample else None,
                          "memory_mib": sample[2] if sample else None,
                          "probe": "ok" if sample else "unanswered",
                          "heartbeat_age_s": round(beat_age, 1), **holder}
                self.last[name] = status
                if (sample is not None and sample[1] > 0) or beat_age < window:
                    if name in self.quiet_since:
                        self.record({"event": "cleared", "job": name, **status})
                    self.quiet_since.pop(name, None)
                    continue
                started = self.quiet_since.setdefault(name, now)
                quiet_s = now - started
                status["quiet_s"] = round(quiet_s, 1)
                if quiet_s < window:
                    self.record({"event": "watching", "job": name, "window_s": window, **status})
                    continue
                self.record({"event": "wedged", "job": name, "window_s": window,
                             "action": "would-delete" if self.args.dry_run else "delete",
                             **status})
                if not self.args.dry_run:
                    try:
                        done = subprocess.run(login_shell(["rjob", "delete", name], self.profile),
                                              capture_output=True, text=True, timeout=300,
                                              stdin=subprocess.DEVNULL)
                        self.record({"event": "deleted", "job": name,
                                     "returncode": done.returncode,
                                     "output": ((done.stdout or "") + (done.stderr or ""))[-400:]})
                    except (OSError, subprocess.TimeoutExpired) as error:
                        self.record({"event": "delete_failed", "job": name,
                                     "error": f"{type(error).__name__}: {error}"})
                        continue  # keep the clock, so the next cycle tries again
                self.quiet_since.pop(name, None)
        for name in list(self.quiet_since):
            if name not in seen:
                self.quiet_since.pop(name, None)
        (self.state_dir / "state.json").write_text(
            json.dumps({"updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "window_s": self.args.window_s, "sample_s": self.args.sample_s,
                        "dry_run": bool(self.args.dry_run),
                        "runs": [str(path) for path in self.targets()],
                        "leases": self.last}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--run", action="append", default=[],
                        help="run id under the site's runs_root; repeatable")
    parser.add_argument("--match", action="append", default=[],
                        help="glob of run ids under the site's runs_root; repeatable")
    parser.add_argument("--window-s", type=int, default=1200,
                        help="seconds of zero utilisation AND no heartbeat before a lease is "
                             "called wedged (default 1200)")
    parser.add_argument("--sample-s", type=int, default=60, help="seconds between cycles")
    parser.add_argument("--identity", default="~/.ssh/id_ed25519")
    parser.add_argument("--state-dir", default="/var/tmp/rsi-gpu-watchdog")
    parser.add_argument("--once", action="store_true", help="one cycle, then exit")
    parser.add_argument("--dry-run", action="store_true", help="report but never delete")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from multivac_rsi.site_profile import load_site
    site = load_site(args.site)
    if not args.run and not args.match:
        parser.error("name at least one --run or --match; a watchdog with no target does nothing")
    watchdog = Watchdog(args, site)
    watchdog.record({"event": "started", "pid": os.getpid(), "window_s": args.window_s,
                     "sample_s": args.sample_s, "dry_run": bool(args.dry_run),
                     "runs": args.run, "match": args.match})
    while True:
        try:
            watchdog.cycle()
        except Exception as error:  # a watchdog that dies on one bad cycle is worse than none
            watchdog.record({"event": "cycle_error", "error": f"{type(error).__name__}: {error}"})
        if args.once:
            return 0
        time.sleep(max(5, int(args.sample_s)))


if __name__ == "__main__":
    sys.exit(main())
