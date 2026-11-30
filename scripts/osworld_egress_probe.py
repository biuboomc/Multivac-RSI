"""Whether an OSWorld loop container can actually fetch the files its tasks' setups download.

Fourteen of the forty tasks these configurations evaluate declare a
``download`` setup action, and upstream performs that download in the process
that drives the desktop -- the loop container -- not inside the guest. With no
route out, each of those tasks hangs for its setup bound and ends as an agent
error; four of ten in the gate split is above the round-validity ceiling, so a
run configured that way can never promote anything. ``assert_egress_for_tasks``
refuses that configuration at preparation, which leaves one question that only
a measurement answers: through this site's declared proxy, from a real loop
container on a real container device, do those files actually arrive?

This probe answers it without a card, without a model and without booting the
guest VM. It leases one container device, starts the loop container exactly as
a round does -- same image, same ``egress`` plumbing, same bypass list -- and
from inside it connects to the proxy and asks for the first kilobyte of one
real URL per download task. It reports how many arrived.

The proxy's address is a site value: the probe reads it from the site profile
and never prints it, and the lease is released whatever happens, with its id
printed for an ``rjob get`` check afterwards.

    python3 scripts/osworld_egress_probe.py \\
        --config examples/run_configs/self_osworld_weights_27b.json \\
        --site <profile> --run-root <dir> --receipt <file>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

#: Run inside the loop container. Reads the proxy from the environment the
#: container lease set -- that the variables are there at all is half of what
#: is being tested -- connects to it, then fetches one range request per URL.
#: It prints no address: the proxy is a site value and this output is read in
#: transcripts and receipts.
PROBE_SOURCE = r'''
import json, os, socket, sys, time, urllib.error, urllib.request
from urllib.parse import urlsplit

urls = json.loads(sys.argv[1])
report = {"variables": sorted(name for name in os.environ
                              if name.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"))}
proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or ""
parts = urlsplit(proxy)
report["proxy_scheme"] = parts.scheme
report["proxy_port"] = parts.port
report["no_proxy_entries"] = len([x for x in (os.environ.get("no_proxy") or "").split(",") if x])
began = time.monotonic()
try:
    with socket.create_connection((parts.hostname, parts.port), timeout=10):
        report["tcp_connect"] = "ok"
except Exception as error:
    report["tcp_connect"] = type(error).__name__ + ": " + str(error)[:120]
report["tcp_connect_s"] = round(time.monotonic() - began, 2)
# getproxies() reads exactly the variables the lease set, which is the path
# upstream's own requests.get takes.
opener = urllib.request.build_opener(urllib.request.ProxyHandler(urllib.request.getproxies()))
fetched = []
for url in urls:
    request = urllib.request.Request(url, headers={"Range": "bytes=0-1023", "User-Agent": "curl/8"})
    began = time.monotonic()
    try:
        with opener.open(request, timeout=60) as response:
            size = len(response.read(4096))
        fetched.append({"url": url, "status": response.status, "bytes": size,
                        "seconds": round(time.monotonic() - began, 2)})
    except urllib.error.HTTPError as error:
        fetched.append({"url": url, "status": error.code, "bytes": 0,
                        "seconds": round(time.monotonic() - began, 2)})
    except Exception as error:
        fetched.append({"url": url, "error": type(error).__name__ + ": " + str(error)[:120],
                        "seconds": round(time.monotonic() - began, 2)})
report["fetched"] = fetched
report["succeeded"] = sum(1 for item in fetched if item.get("bytes"))
print("RSI_EGRESS_PROBE " + json.dumps(report))
'''


def _compute_resolver(entries):
    """A resolver holding exactly the compute factories this run configuration selects."""
    import importlib

    from multivac_rsi.compute.resolver import ComputeBackendResolver

    factories = {}
    for entry in entries or ():
        name, _, reference = str(entry).partition("=")
        module, _, attribute = reference.strip().partition(":")
        factories[name.strip()] = getattr(importlib.import_module(module), attribute)
    return ComputeBackendResolver(factories)


def _adapters(root: Path):
    sys.path.insert(0, str(root))
    import importlib

    package = "examples.task_packages.osworld_harness.adapters"
    return (importlib.import_module(package + ".evaluation"),
            importlib.import_module(package + ".runner"),
            importlib.import_module(package + ".target_serving"))


_SETTING_KEYS = (
    "vm_image", "env_image", "path_to_vm", "provider_name", "screen_width", "screen_height",
    "max_steps", "task_timeout_s", "model_timeout_s", "model_max_tokens", "action_pause_s",
    "enable_proxy", "vm_cpus", "vm_ram_gb", "vm_mem_gb", "vm_disk_size_gb", "vm_ready_timeout_s",
    "env_cpus", "env_mem_gb", "network", "relay_port", "max_invalid_replies", "egress",
)


def download_urls(package: Path, source: Path, profiles, runner_module) -> list[dict]:
    """One URL per task whose setup downloads, across the profiles, in profile order."""
    out, seen = [], set()
    for name in profiles:
        profile = json.loads((package / "eval" / name).read_text(encoding="utf-8"))
        for entry in profile["selection"]:
            task = runner_module.parse_task(source, entry)
            if "download" not in task.setup_kinds or task.task_id in seen:
                continue
            seen.add(task.task_id)
            body = json.loads((source / entry["task_path"]).read_text(encoding="utf-8"))
            for action in body.get("config") or ():
                if action.get("type") != "download":
                    continue
                for item in (action.get("parameters") or {}).get("files") or ():
                    if item.get("url"):
                        out.append({"task_id": task.task_id, "profile": name, "url": item["url"]})
                        break
                break
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--profiles", default="profile_practice_n1_v1.json,profile_domains_n3_v1.json",
                        help="the eval profiles whose download tasks to probe, in order")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()

    from multivac_rsi.compute.lease import Role
    from multivac_rsi.host import Host
    from multivac_rsi.site_profile import backend_site_options, bind_values, load_site
    from multivac_rsi.spec import (BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec,
                              dev_open_role_table)

    evaluation, runner_module, serving = _adapters(arguments.root.resolve())

    site = load_site(arguments.site)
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

    # The site's declared proxy, whatever the configuration says today: the
    # question is whether a container can use it, and the answer has to be in
    # hand before a configuration is changed to depend on it.
    proxy = bind_values("{site:egress_proxy}", site)
    egress = {"proxy": proxy, "no_proxy": list(site.get("no_proxy") or ())}
    settings = runner_module.RunnerSettings(
        **{**{key: options[key] for key in _SETTING_KEYS if key in options},
           "max_steps": 1, "max_invalid_replies": None, "egress": egress})
    settings = evaluation.pin_runner_images(settings)
    device, unit = evaluation.container_device_config(
        options["container_compute"], options["container_unit"], settings=settings)

    package = arguments.root.resolve() / "examples/task_packages/osworld_harness"
    profiles = [name.strip() for name in str(arguments.profiles).split(",") if name.strip()]
    targets = download_urls(package, source, profiles, runner_module)
    if not targets:
        raise SystemExit("no task in these profiles declares a download")

    roles = dict(dev_open_role_table())
    from dataclasses import replace

    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=evaluation.REQUIRED_DEVICES)
    task = TaskSpec(
        task_id="osworld-egress-probe", run_id="osworld-egress-probe",
        goal="Whether a loop container can fetch what the tasks' setups download",
        domain="platform-probe", feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=int(unit["wall_s"]), gpu_s=0.0, llm_tokens=0, lease_count=2,
                          max_concurrent_leases=1, max_gpu_per_lease=0, max_concurrent_gpus=0),
        roles=roles, isolation_label="dev-open")

    receipt: dict[str, object] = {
        "config": str(arguments.config), "split": split, "profiles": profiles,
        "unit": {key: unit[key] for key in ("cpu", "mem_gb", "wall_s")},
        "env_container": {"cpus": settings.env_cpus, "mem_gb": settings.env_mem_gb,
                          "network": settings.network},
        # The address is a site value; what is recorded is that it is declared.
        "egress": settings.protocol()["egress"],
        "tasks": [item["task_id"] for item in targets],
        "env_image": settings.env_image,
    }
    device = {**device, "options": {**backend_site_options("rjob", site), **dict(device["options"])}}
    resolver = _compute_resolver((config.get("plugins") or {}).get("compute") or ())
    backend = evaluation.create_container_backend(resolver, device)
    receipt["device_name"] = backend.capabilities().name
    if arguments.dry_run:
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
        return 0

    arguments.run_root.mkdir(parents=True, exist_ok=True)
    host = Host.create(task, backend, arguments.run_root / "run")
    started = time.time()
    try:
        with evaluation.container_lease(host, unit, label="osworld-egress") as (compute, lease, boxes):
            receipt["lease_id"] = str(lease)
            print("LEASE " + str(lease), flush=True)
            receipt["lease_ready_s"] = round(time.time() - started, 1)
            one = runner_module.OsWorldUnitRunner(settings, source_root=source, containers=boxes)
            # The loop container, started the way a round starts it: this is
            # where ``egress`` becomes environment inside the container.
            with one.loop(None) as container:
                payload = json.dumps([item["url"] for item in targets], separators=(",", ":"))
                completed = boxes.exec(container, ["python3", "-c", PROBE_SOURCE, payload],
                                       timeout_s=120 + 60 * len(targets), check=False)
                output = str(getattr(completed, "stdout", "") or "")
                receipt["probe_returncode"] = getattr(completed, "returncode", None)
                marker = "RSI_EGRESS_PROBE "
                if marker in output:
                    inside = json.loads(output[output.index(marker) + len(marker):].splitlines()[0])
                    by_url = {item["url"]: item for item in inside.pop("fetched", ())}
                    inside["per_task"] = [{"task_id": item["task_id"], "profile": item["profile"],
                                           **{key: value for key, value in
                                              by_url.get(item["url"], {}).items() if key != "url"}}
                                          for item in targets]
                    receipt["inside_container"] = inside
                else:
                    receipt["inside_container"] = {"output_tail": output[-800:],
                                                  "stderr_tail": str(getattr(completed, "stderr", ""))[-800:]}
    finally:
        receipt["elapsed_s"] = round(time.time() - started, 1)
        arguments.receipt.parent.mkdir(parents=True, exist_ok=True)
        arguments.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
        print("RECEIPT " + str(arguments.receipt), flush=True)
    inside = receipt.get("inside_container") or {}
    if "succeeded" in inside:
        print("PROXY_VARIABLES %s  TCP %s (%.1fs)  NO_PROXY %d entries"
              % (",".join(inside.get("variables") or ()), inside.get("tcp_connect"),
                 float(inside.get("tcp_connect_s") or 0.0), int(inside.get("no_proxy_entries") or 0)),
              flush=True)
        for item in inside.get("per_task") or ():
            print("%-40s %-28s %s" % (item["task_id"], item["profile"].replace("profile_", "")[:26],
                                      ("%d %dB %.1fs" % (item.get("status") or 0, item.get("bytes") or 0,
                                                         item.get("seconds") or 0.0))
                                      if item.get("bytes") else item.get("error", "no bytes")), flush=True)
        print("SUCCEEDED %d/%d" % (int(inside["succeeded"]), len(inside.get("per_task") or ())), flush=True)
        return 0 if int(inside["succeeded"]) == len(inside.get("per_task") or ()) else 1
    print("NO PROBE OUTPUT -- see the receipt", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
