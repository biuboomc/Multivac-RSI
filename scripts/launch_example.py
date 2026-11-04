"""Launch an example run config on a site described by a site profile.

Usage:
    python scripts/launch_example.py --site examples/sites/SITE.json \
        EXAMPLE_NAME RUN_ID [--check-only] [--parent-run PARENT_RUN_ID] [--patch FRAGMENT ...] \
        [--from-node SOURCE_RUN_ID[:NODE]]

Task behaviour comes only from ``examples/run_configs/EXAMPLE_NAME.json`` and
the merge patches ``examples/config_fragments/FRAGMENT.json`` applied in order
(for example an access preset); the bound result is recorded in launch.json. The
site profile supplies what differs per deployment: the control host workers
dial back to, run and record directories, the rjob deployment values (charged
group, image, SSH gateway/namespace/user, GPFS mapping), credential files, the
controller's network and temporary-directory environment, the egress proxy
a fragment may give workers, and named ``values`` such as the storage root, model
gateway and image registries. Examples and fragments name site values only
through the placeholders below and ``{site:NAME}``; a placeholder whose site
field or value is absent is an error. Site profiles stay local (git-ignored);
``examples/sites/example.json`` shows the fields.

A ``child_config`` (a multi-layer run's lower layer) names another example and is
bound the same way, inline, so each child starts from the snapshot.

A self-iteration run advances its generations itself (``self_iteration.generations``).
``--parent-run`` only continues from a finished run, or one of its generations
(``RUN_ID/generations/gen<k>``), under the site's runs root; that run's promotion
decision selects the model or harness this run begins from.

``--from-node`` starts the new run from a recorded node of an earlier run under
the site's runs root (``startup`` by default; see ``rsiplat.run_nodes``). The
example, fragments and snapshot must be the ones that run used; only the run
id differs. The site's ``storage`` limits are added to the run config, and a
launch is refused while the runs volume has less free space than its floor.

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
sys.path.insert(0, str(REPO / "src"))

from rsiplat.site_profile import bind_values, load_site, rjob_options  # noqa: E402

# Placeholder -> site field it is bound to (None: the run id).
PLACEHOLDERS = {"REPLACE_WITH_CONTROL_HOST": "control_host", "REPLACE_WITH_EGRESS_PROXY": "egress_proxy",
                "NEW_RUN_ID": None}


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


def _bind_rjob(section: dict, site: dict) -> None:
    options = section.setdefault("options", {})
    for name, value in rjob_options(site).items():
        options.setdefault(name, value)


def _walk_compute(value, site):
    """Bind every rjob section: the run compute and any task-setup evaluator compute."""
    if isinstance(value, dict):
        if value.get("backend") == "rjob":
            _bind_rjob(value, site)
        for item in value.values():
            _walk_compute(item, site)
    elif isinstance(value, list):
        for item in value:
            _walk_compute(item, site)


def _bind_text(text: str, site: dict, run_id: str) -> str:
    for placeholder, field in PLACEHOLDERS.items():
        if placeholder not in text:
            continue
        value = run_id if field is None else site.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{placeholder} needs the site profile's {field}")
        text = text.replace(placeholder, value)
    return bind_values(text, site)


def _bind_config(site: dict, snap: Path, example: Path, run_id: str) -> dict:
    """An example config with its site values, placeholders and paths bound."""
    text = example.read_text(encoding="utf-8").replace("{config_dir}", str(example.parent))
    config = json.loads(_bind_text(text, site, run_id))
    config["package"] = str((example.parent / config["package"]).resolve())
    initial = (config.get("self_iteration") or {}).get("initial", {})
    if isinstance(initial.get("harness"), str):
        # launch.json lives in the records directory; keep paths relative to the example.
        initial["harness"] = str((example.parent / initial["harness"]).resolve())
    elif isinstance(initial.get("harness"), dict) and isinstance(initial["harness"].get("path"), str):
        # A structured harness descriptor still names its artifact relative to
        # the example.  This includes target-Agent runtimes such as OpenClaw.
        initial["harness"]["path"] = str((example.parent / initial["harness"]["path"]).resolve())
    agent = config["agent"]
    if isinstance(agent.get("harness_profile"), str):
        agent["harness_profile"] = str((example.parent / agent["harness_profile"]).resolve())
    _walk_compute(config, site)
    if "storage" in site:
        # Every run the launch starts, a layer stack's base run included, gets the site's disk limits.
        config.setdefault("storage", dict(site["storage"]))
    agent["session_id"] = run_id
    if "worker" in agent:
        # An agent that runs as a local process has no worker to give a source to.
        agent["worker"]["runtime_source_root"] = str(snap)
    _bind_children(config, site, snap, run_id, example.parent)
    leftover = [p for p in PLACEHOLDERS if p in json.dumps(config)]
    if leftover:
        raise ValueError(f"unbound placeholders: {leftover}")
    if "{site:" in json.dumps(config):
        # A literal {site: is valid in no field of a bound configuration, and a
        # run that carries one fails far from its cause: the backend reports an
        # unparseable value and the controller only sees a lease reach FAILED.
        raise ValueError("configuration still carries an unbound {site:...} placeholder")
    return config


def _bind_children(value, site: dict, snap: Path, run_id: str, config_dir: Path) -> None:
    """Bind a layer stack's lower layer: its ``base_config`` and its ``base_patch``.

    Replace each ``base_config`` path (a layer stack's base task) with that config
    bound for this site. The lowest layer run starts from that object with its
    parent's overlay (its run directory and harness); the base config file is
    never re-read.

    A ``base_patch`` file is bound here for the same reason, and it has to be:
    the layer plugin reads such a path while the controller runs from the
    snapshot, and the site profile is git-ignored by design, so it is not in that
    archive and there is nothing there to bind against. A ``{site:NAME}`` left in
    a patch reaches the compute backend literally, which arrives as an
    unparseable image rather than as a configuration error. Binding it here also
    makes the patch the stack records -- ``prepare()`` hashes it into the layer
    fingerprint -- the patch it ran with, which a path never was.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "base_config" and isinstance(item, str):
                path = Path(item).resolve()
                if not path.is_relative_to(snap / "examples/run_configs") or path.suffix != ".json":
                    raise ValueError(f"base_config must name an example run config: {item}")
                child = _bind_config(site, snap, path, run_id + "-base")
                # The layer above sets the run directory of the run it starts.
                child["run_dir"] = str(Path(site["runs_root"]) / run_id / "children" / "unbound")
                value[key] = child
            elif key == "base_patch":
                value[key] = _bind_patch(item, site, snap, run_id, config_dir)
            else:
                _bind_children(item, site, snap, run_id, config_dir)
    elif isinstance(value, list):
        for item in value:
            _bind_children(item, site, snap, run_id, config_dir)


def _bind_patch(patch, site: dict, snap: Path, run_id: str, config_dir: Path):
    """Each ``base_patch`` item: a file read and bound, or an object left alone.

    ``{config_dir}`` in such a file is the example's folder, as it is in a
    ``--patch`` fragment and in the example itself.
    """
    items = patch if isinstance(patch, list) else [patch]
    bound = []
    for item in items:
        if not isinstance(item, str):
            bound.append(item)
            continue
        path = Path(item).resolve()
        if not path.is_relative_to(snap / "examples") or path.suffix != ".json":
            raise ValueError(f"a base_patch file must name an example JSON patch: {item}")
        text = path.read_text(encoding="utf-8").replace("{config_dir}", str(config_dir))
        bound.append(json.loads(_bind_text(text, site, run_id)))
    return bound if isinstance(patch, list) else bound[0]


def derive_launch(site: dict, snap: Path, example_name: str, run_id: str, parent_run: str | None = None,
                  patches=(), from_node: str | None = None) -> dict:
    from rsiplat.child_runs import merge_overlay
    example = snap / "examples/run_configs" / f"{example_name}.json"
    config = _bind_config(site, snap, example, run_id)
    for name in patches:
        fragment = snap / "examples/config_fragments" / f"{name}.json"
        if not fragment.is_file():
            raise ValueError(f"unknown config fragment: {name}")
        # {config_dir} is the example's folder, as in the example itself.
        text = fragment.read_text(encoding="utf-8").replace("{config_dir}", str(example.parent))
        config = merge_overlay(config, json.loads(_bind_text(text, site, run_id)))
    run_dir = Path(site["runs_root"]) / run_id
    if run_dir.exists():
        raise FileExistsError(f"run directory exists: {run_dir}")
    config["run_dir"] = str(run_dir)
    iteration = config.get("self_iteration")
    if iteration is not None:
        if parent_run is not None:
            parent = Path(site["runs_root"]) / parent_run
            if not (parent / "control/self_iteration/promotion.json").is_file():
                raise ValueError(f"parent run has no promotion decision: {parent}")
            iteration["parent"] = str(parent)
    elif parent_run is not None:
        raise ValueError("--parent-run requires an example with a self_iteration section")
    if from_node is not None:
        source, _, node = from_node.partition(":")
        source_dir = Path(site["runs_root"]) / source
        if not source or "/" in source or not (source_dir / "control/nodes" / (node or "startup") / "node.json").is_file():
            raise ValueError(f"run has no recorded node to start from: {from_node}")
        config["fork"] = {"source_run": str(source_dir), "node": node or "startup"}
    return config


def storage_check(site: dict) -> dict:
    """Refuse a launch below the site's free-space floor; report it below the warning level."""
    if "storage" not in site:
        return {}
    from rsiplat.storage import free_bytes, parse_storage
    limits = parse_storage(site["storage"])
    free = free_bytes(site["runs_root"])
    if limits["min_free_bytes"] is not None and free < limits["min_free_bytes"]:
        raise SystemExit(f"runs volume has {free} free bytes, below the site floor {limits['min_free_bytes']}; "
                         "free space first (python -m rsiplat.storage status)")
    if limits["warn_free_bytes"] is not None and free < limits["warn_free_bytes"]:
        return {"storage_warning": f"runs volume has {free} free bytes, below {limits['warn_free_bytes']}"}
    return {}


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
    parser.add_argument("--parent-run", help="run id of the finished generation this run continues")
    parser.add_argument("--patch", action="append", default=[],
                        help="examples/config_fragments/<name>.json merged into the config, in order; "
                             "{config_dir} in a fragment is the example's folder")
    parser.add_argument("--from-node", help="SOURCE_RUN_ID[:NODE]: start from a recorded node of that run")
    args = parser.parse_args(argv)
    site = load_site(args.site)
    storage = storage_check(site)
    snap, commit = snapshot(site)
    config = derive_launch(site, snap, args.example, args.run_id, args.parent_run, args.patch, args.from_node)
    launch_dir = Path(site["records_root"]) / args.run_id
    launch_dir.mkdir(parents=True, exist_ok=False)
    (launch_dir / "launch.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    # What this launch was given, so the run can be repeated. The bound config
    # beside it is the result, not the inputs: until this was written down, the
    # example name and fragments went to stdout and a finished run could not say
    # what produced it.
    (launch_dir / "launch_inputs.json").write_text(json.dumps({
        "schema_version": "rsiplat.launch_inputs.v1", "run_id": args.run_id,
        "example": args.example, "patches": list(args.patch), "parent_run": args.parent_run,
        "from_node": args.from_node, "commit": commit, "snapshot": str(snap),
        "site": str(args.site),
    }, indent=2) + "\n", encoding="utf-8")
    env = controller_env(site, snap, args.run_id)
    profile = site.get("controller_profile") or "/dev/null"
    shell = ['bash', '-c', 'source "$1" >/dev/null 2>&1 || true; shift; exec "$@"', '_', profile]
    command = [site["python"], "-m", "rsiplat.run_config", "launch.json"]
    with (launch_dir / "check.log").open("w", encoding="utf-8") as log:
        checked = subprocess.run(shell + command + ["--check-plugins"], cwd=launch_dir, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    summary = {"run_id": args.run_id, "example": args.example, "commit": commit, "snapshot": str(snap),
               "launch": str(launch_dir / "launch.json"), "check_ok": checked.returncode == 0,
               "parent_run": args.parent_run, "patches": args.patch, "from_node": args.from_node, **storage}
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
