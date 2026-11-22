"""Submit one algorithm package as a CPU rjob, with no site value written down.

Why this exists rather than a pasted ``rjob submit`` line: every value that
differs per deployment -- the charged group, the namespace, the GPFS mount URI,
the worker image -- lives in the site profile or in the task's own run config,
and a committed file may not carry any of them. So this reads them at submit
time, which also means the submit command and the platform's own runs agree on
the image by construction instead of by a copied digest.

The image is the one ``examples/run_configs/epfl_lut6_synthesis_configured.json``
pins for its evaluator workers. That is deliberate: it is the image the task's
own evaluation is known to run in, so a candidate scored here is scored by the
same ABC build as a candidate scored by a platform run.

Usage::

    PYTHONPATH=src python3 examples/algorithm_packages/submit_rjob.py \
        examples/algorithm_packages/rsihub_hill_climb.json \
        --name algopkg-rsihub-hillclimb-20261102a \
        --site examples/sites/<profile>.json \
        -- --rounds 12

Pass ``--dry-run`` to print the argv and submit nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent

#: The run config whose evaluator image this borrows.
TASK_RUN_CONFIG = "examples/run_configs/epfl_lut6_synthesis_configured.json"

#: At most four CPUs per job is a standing limit on this deployment: the CPU
#: pool is shared with the live task runs, and one ABC process per instance
#: is sequential anyway -- the objective evaluates a split instance by instance.
MAX_CPU = 4


def site_values(site_path: Path) -> tuple[dict, dict]:
    sys.path.insert(0, str(REPO / "src"))
    from multivac_rsi.site_profile import load_site
    site = load_site(site_path)
    return site, dict(site.get("values") or {})


def worker_image(site: dict, values: dict) -> str:
    """The image the task's own evaluator workers use."""
    from multivac_rsi.site_profile import bind_values
    text = (REPO / TASK_RUN_CONFIG).read_text(encoding="utf-8")
    config = json.loads(bind_values(text, site))
    found = _first_image(config)
    if found:
        return found
    image = site.get("rjob_image")
    if not image:
        raise SystemExit("no image in %s and no rjob_image in the site profile"
                         % TASK_RUN_CONFIG)
    return image


def _first_image(node):
    if isinstance(node, dict):
        value = node.get("image")
        if isinstance(value, str) and value:
            return value
        for child in node.values():
            found = _first_image(child)
            if found:
                return found
    elif isinstance(node, list):
        for child in node:
            found = _first_image(child)
            if found:
                return found
    return None


def mount_uri(site: dict) -> tuple[str, str]:
    """``gpfs://...:/host/path`` for the filesystem the checkout lives on.

    The same host path inside the worker as outside, so a run directory written
    by the worker is readable from the control host at the path it was given.
    """
    host_base = Path(str(site["rjob_gpfs_host_base"])).resolve()
    uri_base = str(site["rjob_gpfs_uri_base"]).rstrip("/")
    if not str(REPO).startswith(str(host_base)):
        raise SystemExit("the checkout at %s is not under the site's "
                         "rjob_gpfs_host_base; this submitter cannot mount it"
                         % REPO)
    return "%s:%s" % (uri_base, host_base), str(host_base)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="an algorithm package config")
    parser.add_argument("--name", required=True, help="the rjob job name")
    parser.add_argument("--run-dir", default=None,
                        help="default: <runs_root>/algorithm_packages/<name>")
    parser.add_argument("--site", default=os.environ.get("RSI_SITE_PROFILE"),
                        required=False)
    parser.add_argument("--cpu", type=int, default=MAX_CPU)
    parser.add_argument("--memory", type=int, default=16000)
    parser.add_argument("--dry-run", action="store_true")
    # Anything this parser does not know is passed to run_algorithm.py. An
    # argparse.REMAINDER positional cannot do this job here: it would swallow
    # --name as well, because it collects everything after the first
    # positional rather than everything after a literal --.
    args, passthrough = parser.parse_known_args(argv)

    if not args.site:
        raise SystemExit("pass --site or set RSI_SITE_PROFILE")
    if args.cpu > MAX_CPU:
        raise SystemExit("at most %d CPUs per job on this deployment" % MAX_CPU)

    site_path = Path(args.site).resolve()
    site, values = site_values(site_path)
    image = worker_image(site, values)
    mount, host_base = mount_uri(site)
    run_dir = args.run_dir or str(
        Path(str(site["runs_root"])) / "algorithm_packages" / args.name)
    passthrough = [a for a in passthrough if a != "--"]

    # Quoted element by element: rjob takes the worker command as one string
    # for bash -lc, so an unquoted empty argument would simply disappear --
    # which is how --final-split '' (meaning "skip the held-out split")
    # silently became "no such option" the first time this ran.
    body = shlex.join([
        "sh", str(REPO / "examples/algorithm_packages/run_in_worker.sh"),
        str(REPO), str(Path(args.config).resolve()), run_dir, *passthrough])

    argv_out = [
        "rjob", "submit",
        "--name=" + args.name,
        "--gpu=0",
        "--cpu=%d" % args.cpu,
        "--memory=%d" % args.memory,
        # All three are required together for a CPU job on this deployment.
        "--charged-group=" + values["cpu_charged_group"],
        "--namespace=" + values["cpu_namespace"],
        "--private-machine=group",
        "--preemptible=no",
        "--auto-restart=false",
        "--image=" + image,
        "--mount=" + mount,
        "--custom-resources", "brainpp.cn/fuse=1",
        "-e", "RSI_SITE_PROFILE=" + str(site_path),
        "--", "bash", "-lc", body,
    ]

    # The run directory is created from here, not in the worker: a worker that
    # cannot write it should fail on the write and not on the mkdir, which is
    # how a mount that did not land is told apart from a full filesystem.
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "submit.json").write_text(json.dumps(
        {"name": args.name, "config": args.config, "run_dir": run_dir,
         "cpu": args.cpu, "memory_mb": args.memory,
         "passthrough": passthrough,
         "namespace": values["cpu_namespace"]}, indent=2, sort_keys=True),
        encoding="utf-8")

    if args.dry_run:
        print(json.dumps({"run_dir": run_dir, "argv_length": len(argv_out),
                          "body": body}, indent=2))
        return 0
    print("run_dir:", run_dir)
    completed = subprocess.run(argv_out, text=True)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
