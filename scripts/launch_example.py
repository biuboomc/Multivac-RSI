"""Launch an example run config on a site described by a site profile.

Usage:
    python scripts/launch_example.py --site examples/sites/pjlab_h_cluster.json \
        EXAMPLE_NAME RUN_ID [--check-only]

Task behaviour comes only from ``examples/run_configs/EXAMPLE_NAME.json``. The
site profile supplies what differs per deployment: the control host workers
dial back to, run and record directories, the rjob charged group, credential
files and the controller's network and temporary-directory environment.

The committed HEAD is archived into an immutable snapshot, so a running
controller never sees later edits. Credentials are read from their files into
the controller's environment only; they never enter argv, the launch config,
logs or this script's output.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLACEHOLDERS = ("REPLACE_WITH_CONTROL_HOST", "NEW_RUN_ID")
SITE_FIELDS = {"schema_version", "description", "control_host", "snapshots_root", "runs_root",
               "records_root", "python", "rjob_charged_group", "credential_files",
               "controller_profile", "no_proxy", "tmp_root"}


def load_site(path: Path) -> dict:
    site = json.loads(path.read_text(encoding="utf-8"))
    if site.get("schema_version") != "rsiplat.site.v1" or not set(site) <= SITE_FIELDS:
        raise ValueError("site profile must be rsiplat.site.v1 with known fields only")
    for name in ("control_host", "snapshots_root", "runs_root", "records_root", "python", "tmp_root"):
        if not isinstance(site.get(name), str) or not site[name]:
            raise ValueError(f"site profile requires {name}")
    return site


def snapshot(site: dict) -> tuple[Path, str]:
    """Archive committed HEAD once per commit and make it read-only."""
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    target = Path(site["snapshots_root"]) / f"platform-snapshot-{commit}"
    if not target.exists():
        target.mkdir(parents=True)
        archive = subprocess.Popen(["git", "-C", str(REPO), "archive", "HEAD"], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(target)], stdin=archive.stdout, check=True)
        if archive.wait() != 0:
            raise RuntimeError("git archive failed")
        subprocess.run(["chmod", "-R", "a-w", str(target)], check=True)
    return target, commit


def _bind_rjob(section: dict, group: str | None) -> None:
    if group:
        section.setdefault("options", {}).setdefault("charged_group", group)


def _walk_compute(value, group):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("evaluator_compute", "compute") and isinstance(item, dict) and item.get("backend") == "rjob":
                _bind_rjob(item, group)
            _walk_compute(item, group)
    elif isinstance(value, list):
        for item in value:
            _walk_compute(item, group)


def derive_launch(site: dict, snap: Path, example_name: str, run_id: str) -> dict:
    example = snap / "examples/run_configs" / f"{example_name}.json"
    text = example.read_text(encoding="utf-8").replace("{config_dir}", str(example.parent))
    for placeholder, value in zip(PLACEHOLDERS, (site["control_host"], run_id)):
        text = text.replace(placeholder, value)
    config = json.loads(text)
    config["package"] = str((example.parent / config["package"]).resolve())
    run_dir = Path(site["runs_root"]) / run_id
    if run_dir.exists():
        raise FileExistsError(f"run directory exists: {run_dir}")
    config["run_dir"] = str(run_dir)
    group = site.get("rjob_charged_group")
    if config["compute"].get("backend") == "rjob":
        _bind_rjob(config["compute"], group)
    _walk_compute(config.get("task_setup", {}), group)
    agent = config["agent"]
    agent["session_id"] = run_id
    agent["worker"]["runtime_source_root"] = str(snap)
    leftover = [p for p in PLACEHOLDERS if p in json.dumps(config)]
    if leftover:
        raise ValueError(f"unbound placeholders: {leftover}")
    return config


def controller_env(site: dict, snap: Path, run_id: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(snap / "src")
    hosts = ",".join(site.get("no_proxy", []))
    if hosts:
        for name in ("no_proxy", "NO_PROXY"):
            env[name] = f"{env[name]},{hosts}" if env.get(name) else hosts
    tmp = Path(site["tmp_root"]) / f"rsi-{run_id}"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp)
    for name, path in site.get("credential_files", {}).items():
        env[name] = Path(path).expanduser().read_text(encoding="utf-8").strip()
    return env


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("example")
    parser.add_argument("run_id")
    parser.add_argument("--check-only", action="store_true",
                        help="write launch.json and run --check-plugins without starting the controller")
    args = parser.parse_args(argv)
    site = load_site(args.site)
    snap, commit = snapshot(site)
    config = derive_launch(site, snap, args.example, args.run_id)
    launch_dir = Path(site["records_root"]) / args.run_id
    launch_dir.mkdir(parents=True, exist_ok=False)
    (launch_dir / "launch.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    env = controller_env(site, snap, args.run_id)
    profile = site.get("controller_profile") or "/dev/null"
    shell = ['bash', '-c', 'source "$1" >/dev/null 2>&1 || true; shift; exec "$@"', '_', profile]
    command = [site["python"], "-m", "rsiplat.run_config", "launch.json"]
    with (launch_dir / "check.log").open("w", encoding="utf-8") as log:
        checked = subprocess.run(shell + command + ["--check-plugins"], cwd=launch_dir, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    summary = {"run_id": args.run_id, "example": args.example, "commit": commit, "snapshot": str(snap),
               "launch": str(launch_dir / "launch.json"), "check_ok": checked.returncode == 0}
    if checked.returncode != 0 or args.check_only:
        print(json.dumps(summary))
        return 0 if checked.returncode == 0 else 1
    with (launch_dir / "controller.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(shell + command, cwd=launch_dir, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    record = {"pid": process.pid, "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "commit": commit, "snapshot": str(snap)}
    (launch_dir / "controller.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "pid": process.pid}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
