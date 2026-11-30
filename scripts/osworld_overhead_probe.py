"""What one OSWorld task costs before a model is involved, on this cluster.

A run configuration has to name an ``execution_timeout_s``, a budget and a
concurrency degree, and every one of those is a multiple of the time one task
takes. On this evaluator a task is a nested virtual desktop: boot the VM,
restore the task's snapshot, run the task's setup, take a screenshot, act, and
run the task's own checker. Only the acting needs a model. Everything else is
fixed overhead, it dominates a short task, and it is a property of the cluster
and the images -- not something to be guessed from another deployment's
numbers.

This probe measures it without a card and without a model. It leases one
container device, runs two or three tasks with ``max_steps=1`` and a scripted
action in place of a model, and writes the per-task ``timings`` the runner
records: ``vm_ready_s``, ``reset_s``, ``actions_s`` (here one screenshot and
one keystroke) and ``evaluated_s``. A configuration's timeout is then that
total times the step count it allows, plus a margin, rather than a number
somebody remembered.

It reads an existing run configuration so the images, the container device and
the VM shape are the ones the real run uses; the only things it changes are the
step count and the absence of a model. Nothing is promoted, nothing is scored,
and the lease is released whatever happens -- its id is printed for an
``rjob get`` check afterwards.

    python3 scripts/osworld_overhead_probe.py \\
        --config examples/run_configs/self_osworld_weights_27b.json \\
        --site <profile> --run-root <dir> --receipt <file>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def _compute_resolver(entries):
    """A resolver holding exactly the compute factories this run configuration selects.

    The container device is a configured plugin ("name = module:Class"), not a
    builtin, so a probe that did not load it would be refused by the resolver
    the way any other unselected backend is.
    """
    import importlib

    from multivac_rsi.compute.resolver import ComputeBackendResolver

    factories = {}
    for entry in entries or ():
        name, _, reference = str(entry).partition("=")
        module, _, attribute = reference.strip().partition(":")
        factories[name.strip()] = getattr(importlib.import_module(module), attribute)
    return ComputeBackendResolver(factories)


def _adapters(root: Path):
    """The OSWorld adapters, imported as the package the run config names."""
    sys.path.insert(0, str(root))
    import importlib

    package = "examples.task_packages.osworld_harness.adapters"
    return (importlib.import_module(package + ".evaluation"),
            importlib.import_module(package + ".runner"),
            importlib.import_module(package + ".target_serving"))


#: One step's worth of scripted model: a keystroke that changes no document.
#: The point is the screenshot and the round trip into the VM, not the effect.
PROBE_ACTIONS = ({"action": "press", "key": "escape"},)

#: Keys of the evaluation options that are ``RunnerSettings`` fields. The
#: configuration is the source of truth for all of them; this probe overrides
#: only ``max_steps``.
_SETTING_KEYS = (
    "vm_image", "env_image", "path_to_vm", "provider_name", "screen_width", "screen_height",
    "max_steps", "task_timeout_s", "model_timeout_s", "model_max_tokens", "action_pause_s",
    "enable_proxy", "vm_cpus", "vm_ram_gb", "vm_mem_gb", "vm_disk_size_gb", "vm_ready_timeout_s",
    "env_cpus", "env_mem_gb", "network", "relay_port", "max_invalid_replies", "egress",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True,
                        help="the run configuration whose images and container device to use")
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="the checkout the task package is read from")
    parser.add_argument("--source", type=Path,
                        help="the OSWorld source tree; by default the one the config names")
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="resolve the configuration and print what would be leased, then stop")
    arguments = parser.parse_args()
    if arguments.tasks < 1 or arguments.max_steps < 1:
        parser.error("a probe runs at least one task of at least one step")

    from multivac_rsi.compute.lease import Role
    from multivac_rsi.host import Host
    from multivac_rsi.site_profile import bind_values, load_site
    from multivac_rsi.spec import (BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec,
                              dev_open_role_table)

    evaluation, runner_module, serving = _adapters(arguments.root.resolve())

    site = load_site(arguments.site)
    # ``{run_dir}`` is the launcher's substitution, and the container device's
    # own root is written in terms of it. The probe's run root takes its place,
    # which is why that root has to be on the shared filesystem the device
    # mounts -- the backend says so itself if it is not.
    text = bind_values(arguments.config.read_text(encoding="utf-8"), site)
    config = json.loads(text.replace("{run_dir}", str(arguments.run_root.resolve())))
    options = dict(config["task_setup"]["options"]["evaluation"]["options"])
    split = str(options["split"])
    source = arguments.source
    if source is None:
        sources = config["task_setup"]["options"].get("sources") or {}
        named = sources[str(options["source"])]["path"]
        source = Path(str(named).replace("{config_dir}", str(arguments.config.parent.resolve())))
    source = Path(source).resolve()

    settings = runner_module.RunnerSettings(
        **{**{key: options[key] for key in _SETTING_KEYS if key in options},
           "max_steps": arguments.max_steps,
           # A scripted action cannot be an invalid reply, and the
           # configured bound is written against a real step count.
           "max_invalid_replies": None})
    settings = evaluation.pin_runner_images(settings)
    device, unit = evaluation.container_device_config(
        options["container_compute"], options["container_unit"], settings=settings)

    sets = serving.TaskSets.load(tuple(options.get("task_profiles") or (split,)), gate=split)
    sets.parse(source)
    tasks = list(sets.of(split))[:arguments.tasks]
    if not tasks:
        raise SystemExit("the configured split holds no task")

    roles = dict(dev_open_role_table())
    from dataclasses import replace

    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=evaluation.REQUIRED_DEVICES)
    wall_s = int(unit["wall_s"])
    task = TaskSpec(
        task_id="osworld-overhead-probe", run_id="osworld-overhead-probe",
        goal="Measure what one OSWorld task costs with no model and no card",
        domain="platform-probe", feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=wall_s, gpu_s=0.0, llm_tokens=0, lease_count=2,
                          max_concurrent_leases=1, max_gpu_per_lease=0, max_concurrent_gpus=0),
        roles=roles, isolation_label="dev-open")

    receipt: dict[str, object] = {
        "config": str(arguments.config), "split": split, "tasks": len(tasks),
        "max_steps": arguments.max_steps, "scripted_actions": list(PROBE_ACTIONS),
        "unit": {key: unit[key] for key in ("cpu", "mem_gb", "wall_s")},
        "vm": {"cpus": settings.vm_cpus, "mem_gb": settings.vm_mem_gb},
        "task_ids": [item.task_id for item in tasks],
        "vm_image": settings.vm_image, "env_image": settings.env_image,
        "container_backend": device["backend"],
    }
    # Created before the dry run returns: this is where a device that offers no
    # containers or no KVM is refused, which is the thing most worth learning
    # without waiting for a queue.
    # The launcher merges the site's own rjob_* fields into every rjob
    # backend's options; a probe that skipped that step would build a device
    # with no GPFS base and no charged group. The configuration's own options
    # still win, since that is where this run says which quota group and which
    # image the device uses.
    from multivac_rsi.site_profile import backend_site_options

    device = {**device, "options": {**backend_site_options("rjob", site), **dict(device["options"])}}
    resolver = _compute_resolver((config.get('plugins') or {}).get('compute') or ())
    backend = evaluation.create_container_backend(resolver, device)
    receipt["device_name"] = backend.capabilities().name
    if arguments.dry_run:
        # Everything a lease depends on is resolved by here: the site values,
        # the images by digest, the device's capabilities and the task set.
        # Stopping before ``Host.create`` leaves no run directory behind: the
        # run authority refuses a directory that already exists, so a dry run
        # that made one would have blocked the real probe that followed it.
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
        return 0

    arguments.run_root.mkdir(parents=True, exist_ok=True)
    host = Host.create(task, backend, arguments.run_root / "run")
    started = time.time()
    try:
        with evaluation.container_lease(host, unit, label="osworld-probe") as (compute, lease, boxes):
            receipt["lease_id"] = str(lease)
            print("LEASE " + str(lease), flush=True)
            receipt["lease_ready_s"] = round(time.time() - started, 1)
            one = runner_module.OsWorldUnitRunner(settings, source_root=source, containers=boxes)
            records = arguments.run_root / "records"
            with one.loop(None) as loop:
                for index, item in enumerate(tasks, start=1):
                    began = time.time()
                    result = one.run_task(
                        loop, item, harness="Press escape. Answer with one JSON action.",
                        scripted_actions=PROBE_ACTIONS,
                        record_dir=records / runner_module.task_record_dirname(item),
                        screenshot_to=(arguments.run_root / ("screenshot-%d.png" % index)
                                       if index == 1 else None))
                    print("TASK %d %s steps=%d scored=%s error=%s %.1fs"
                          % (index, item.task_id, result.steps, result.scored, result.error,
                             time.time() - began), flush=True)
            receipt["timings"] = list(one.timings)
            receipt["records_written"] = one.records_written
    finally:
        receipt["elapsed_s"] = round(time.time() - started, 1)
        arguments.receipt.parent.mkdir(parents=True, exist_ok=True)
        arguments.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
        print("RECEIPT " + str(arguments.receipt), flush=True)
    timings = receipt.get("timings") or []
    if timings:
        for name in ("vm_ready_s", "reset_s", "actions_s", "evaluated_s", "task_s"):
            values = [float(item[name]) for item in timings if name in item]
            if values:
                print("%-12s mean %6.1fs  min %6.1fs  max %6.1fs"
                      % (name, sum(values) / len(values), min(values), max(values)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
