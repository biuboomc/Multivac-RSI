#!/usr/bin/env python3
"""Report what this machine can offer a run, and which compute backend fits.

    python3 -I probe_environment.py [--repo <checkout>] [--runs-root <dir>]

It only reads: no package is installed, no image pulled, no network request
made beyond one TCP connect when ``--egress-probe`` is given. Everything it
prints is an observation plus, at the end, a recommendation that is only a
recommendation -- a backend is chosen by what it can honestly enforce, and this
script cannot see your scheduler's policy.

Fields worth knowing:

``python``        the interpreter a controller would use; 3.10 or newer.
``cpu``/``memory``  what one controller has to share. One controller per layer.
``docker``        whether ``docker info`` answers. A sibling-container backend
                  needs that, not just the client binary.
``gpu``           whether ``nvidia-smi`` answers, and how many devices.
``harnesses``     which of the five Agent harness binaries are on PATH here.
                  This only decides a controller-local Agent
                  (``agent.transport: local_process``); a containerised Agent
                  gets its harness from the image, so false here does not rule
                  one out for ``compute_worker``.
``site_profile``  whether this machine already has ``~/.config/multivac-rsi/site.json``.
``repo``          whether the checkout is usable: ``src/multivac_rsi`` present and the
                  distribution metadata generated.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

# All five harnesses the platform ships, with the binary each one's unit must
# carry (``python3 -m multivac_rsi.harness_engine`` is where this comes from). All
# five are listed even where the answer is false, because a table missing one of
# them reads as "that harness does not exist here" -- which is how an earlier
# version of this script, by leaving ``dsh`` out, made a reader conclude the
# platform ships four.
HARNESS_BINARIES = {"claude-code": "claude", "codex": "codex", "dsh": "dsh",
                    "opencode": "opencode", "pi": "pi"}
PROBE_HOST, PROBE_PORT = "pypi.org", 443


def command(argv, timeout=20, *, expects_output=True):
    """Run a probe command; never raise, and never let it wait forever.

    A zero exit status is not enough. ``docker info --format {{.ServerVersion}}``
    exits 0 while printing its error to stderr and nothing to stdout, so a probe
    that reads only the status reports a working daemon on a machine whose
    daemon refuses the connection -- which is what this script hit on the first
    machine it ran on. So when output is expected, output is what decides.
    """
    if shutil.which(argv[0]) is None:
        return {"available": False, "reason": "not on PATH"}
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"available": False, "reason": "timed out after %ds" % timeout}
    except OSError as error:
        return {"available": False, "reason": type(error).__name__}
    if done.returncode != 0:
        return {"available": False, "reason": "exit %d" % done.returncode,
                "stderr_tail": done.stderr.strip()[-200:]}
    if expects_output and not done.stdout.strip():
        return {"available": False, "reason": "exit 0 but printed nothing",
                "stderr_tail": done.stderr.strip()[-200:]}
    return {"available": True, "stdout": done.stdout.strip(),
            "stderr_tail": done.stderr.strip()[-200:]}


def memory_mib():
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def free_gib(path):
    try:
        usage = shutil.disk_usage(str(path))
    except OSError:
        return None
    return round(usage.free / (1024 ** 3), 1)


def gpu():
    probe = command(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if not probe.get("available"):
        return {"present": False, "reason": probe.get("reason")}
    names = [line.strip() for line in probe["stdout"].splitlines() if line.strip()]
    return {"present": bool(names), "count": len(names)}


def docker():
    """Whether a daemon answers -- not whether the client binary exists."""
    probe = command(["docker", "info", "--format", "{{.ServerVersion}}"])
    if probe.get("available"):
        return {"usable": True, "server_version": probe["stdout"]}
    return {"usable": False, "reason": probe.get("reason"),
            "stderr_tail": probe.get("stderr_tail")}


def egress(enabled):
    if not enabled:
        return {"checked": False, "reason": "pass --egress-probe to try one TCP connect"}
    proxies = {name: bool(os.environ.get(name))
               for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
    try:
        with socket.create_connection((PROBE_HOST, PROBE_PORT), timeout=8):
            reachable = True
            reason = None
    except OSError as error:
        reachable, reason = False, type(error).__name__
    return {"checked": True, "target": "%s:%d" % (PROBE_HOST, PROBE_PORT),
            "reachable": reachable, "reason": reason, "proxy_variables_set": proxies}


def repository(repo):
    if repo is None:
        return {"checked": False}
    root = Path(repo).resolve()
    package = root / "src" / "multivac_rsi"
    metadata = root / "src" / "multivac_rsi.egg-info" / "entry_points.txt"
    return {
        "checked": True, "path": str(root), "is_checkout": package.is_dir(),
        "metadata_generated": metadata.is_file(),
        "fix": None if metadata.is_file() else
               "PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata .  (run once per fresh checkout;"
               " without it every entry point resolves to zero and the test suite errors at collection)",
    }


def recommend(observed):
    """Which backend to start from. A recommendation, not a capability claim."""
    if observed["docker"]["usable"]:
        return {"backend": "docker",
                "why": "docker answers, so a candidate can be scored in a container of its own",
                "caveat": "declare only the isolation your daemon actually enforces"}
    return {"backend": "local",
            "why": "no container runtime answered, so the only built-in backend left runs processes"
                   " beside the controller",
            "caveat": "the local backend shares the controller's filesystem and offers no offline"
                      " isolation: fine for development, never for private evaluation data."
                      " A run on it must set the evaluation plugin's require_offline to false,"
                      " and that line must not travel to a backend that can isolate"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=None, help="a Multivac-RSI checkout to inspect")
    parser.add_argument("--runs-root", default=None,
                        help="the directory run directories would be written to")
    parser.add_argument("--egress-probe", action="store_true",
                        help="make one outbound TCP connection to see whether this host reaches"
                             " the public internet")
    args = parser.parse_args(argv)

    observed = {
        "python": {"version": "%d.%d.%d" % sys.version_info[:3], "executable": sys.executable,
                   "supported": sys.version_info[:2] >= (3, 10)},
        "cpu": {"count": os.cpu_count()},
        "memory": {"available_mib": memory_mib()},
        "disk": {"runs_root": args.runs_root,
                 "free_gib": free_gib(args.runs_root or Path.cwd())},
        "docker": docker(),
        "gpu": gpu(),
        "harnesses": {name: shutil.which(binary) is not None
                      for name, binary in sorted(HARNESS_BINARIES.items())},
        "site_profile": {"path": str(Path(
            os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "multivac-rsi" / "site.json")},
        "egress": egress(args.egress_probe),
        "repo": repository(args.repo),
    }
    observed["site_profile"]["present"] = Path(observed["site_profile"]["path"]).is_file()
    observed["recommendation"] = recommend(observed)
    print(json.dumps(observed, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
