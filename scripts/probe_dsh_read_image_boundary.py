"""Run ``probe_dsh_read_image_lease.py`` in one real 0-card rjob lease, under the lease boundary.

Control-host side: one CPU worker lease (agent-runner image, the site's CPU
quota group, its avoided nodes excluded, a placeholder bounded below an hour),
this checkout's ``src/`` and the lease-side probe copied in, the probe run
through the backend's confined exec, the lease released and its state checked.
Site values are read from the site profile and never printed.

    python3 scripts/probe_dsh_read_image_boundary.py OUT_DIR [--site PATH]

``--agent-like`` runs the lease probe's Agent-like session instead (several
turns of read_image and bash in ``shell_with_read``, then the native trace
export) with its harness surface in a folder the host creates in the lease's
shared mount, as it does for a real Agent. ``--before REF`` runs the same
session first on ``src/multivac_rsi`` at that git ref, so one lease shows the
failure and its absence.
"""
import argparse
import io
import json
import os
import subprocess
from pathlib import Path
import tarfile
import time
import traceback

from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.host import Host
from multivac_rsi.site_profile import backend_site_options, bind_values, load_site
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--site", type=Path, default=Path.home() / ".config/multivac-rsi/site.json")
parser.add_argument("--lease-timeout-s", type=int, default=3000)
parser.add_argument("--agent-like", action="store_true")
parser.add_argument("--escalation-fields", default="disabled", choices=("disabled", "native"),
                    help="RSI_DSH_ESCALATION_FIELDS of the Agent-like session (the configured Agent: disabled)")
parser.add_argument("--before", help="git ref whose src/multivac_rsi runs the Agent-like session first")
args = parser.parse_args()
out = args.directory.resolve()
out.mkdir(parents=True, exist_ok=False)
site = load_site(args.site)
chosen = json.loads(bind_values(json.dumps({
    "charged_group": "{site:cpu_charged_group}", "namespace": "{site:cpu_namespace}",
    "ssh_namespace": "{site:cpu_namespace}", "image": "{site:agent_runner_image}",
    "extra_submit_args": ["--negative-tags={site:rjob_avoid_nodes}"]}), site))
image = chosen.pop("image")
backend = RjobRlaunchBackend(**{**backend_site_options("rjob", site), **chosen, "image": image}, rsi_host_root=site["runs_root"],
                             automount_service_account_token=False, control_python="/usr/bin/python3",
                             workspace_mode=0o777, ready_timeout_s=1800, job_prefix="dsh-image-probe",
                             max_gpu_per_lease=0)
task = TaskSpec(task_id="dsh-read-image-boundary", run_id=time.strftime("%Y%m%d-%H%M%S"),
                goal="Infrastructure probe: DSH read_image under the lease boundary; scripted loopback driver only",
                domain="infrastructure", feedback=FeedbackGranularity.AGGREGATE,
                compute_mode=ComputeMode.INTERACTIVE_WORKER,
                budget=BudgetSpec(wall_s=3600, gpu_s=0, llm_tokens=0, lease_count=1, max_concurrent_leases=1),
                roles=dev_open_role_table(train_gpu=0), default_image=image, isolation_label="dev-open")
host = Host.create(task, backend, out / "run")
compute = host.host_compute()
receipt = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cpu": 2, "gpu": 0,
           "lease_timeout_s": args.lease_timeout_s, "ok": False}
bundle = out / "probe.tgz"
with tarfile.open(bundle, "w:gz") as tar:
    tar.add(ROOT / "src/multivac_rsi", "src/multivac_rsi", filter=lambda m: None if "__pycache__" in m.name else m)
    tar.add(ROOT / "scripts/probe_dsh_read_image_lease.py", "probe_dsh_read_image_lease.py")
    if args.before:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", args.before, "src/multivac_rsi"],
                                 check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as before:
            for member in before.getmembers():
                member.name = "before/" + member.name
                tar.addfile(member, before.extractfile(member) if member.isfile() else None)
        receipt["before"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", args.before],
                                           check=True, capture_output=True, text=True).stdout.strip()
receipt["after"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  check=True, capture_output=True, text=True).stdout.strip()
lease = None
try:
    lease = compute.request_ready(LeaseSpec(role=Role.WORKER, image=image, timeout_s=args.lease_timeout_s,
                                            cpu=2, mem_gb=8, disk_gb=20, label="dsh-read-image-probe"),
                                  timeout_s=1800, retries=0)
    receipt["lease"] = str(lease)
    jobs = list(backend._jobs.values())
    receipt["jobs"] = [{"job": job.job_name, "node": job.node} for job in jobs]
    compute.put(lease, str(bundle), "/job/probe.tgz")
    unpack = compute.exec(lease, ["bash", "-c", "mkdir -p /job/p && tar -xzf /job/probe.tgz -C /job/p"], 120)
    receipt["unpack_exit"] = unpack.exit_code
    marker = "PROBE_RECEIPT "

    def probe(key, argv, pythonpath, timeout_s):
        run = compute.exec(lease, ["python3", "/job/p/probe_dsh_read_image_lease.py", *argv], timeout_s,
                           {"PYTHONPATH": pythonpath})
        receipt[key + "_exit"] = run.exit_code
        lines = [line for line in run.stdout.splitlines() if line.startswith(marker)]
        if lines:
            receipt[key] = json.loads(lines[-1][len(marker):])
        else:
            receipt[key + "_stdout_tail"] = run.stdout[-3000:]
            receipt[key + "_stderr_tail"] = run.stderr[-3000:]

    if args.agent_like:
        # The host creates the Agent's harness surface, so the profile's owner is
        # the host uid, not the lease's root -- as for aisle-pka-smoke-20261117b.
        shared, agent_side = compute.host_mount_path(lease), compute.agent_mount_path(lease)
        for label, pythonpath in ((("before", "/job/p/before/src"),) if args.before else ()) + (("after", "/job/p/src"),):
            folder = shared / ("agent-like-" + label)
            for level in (folder, folder / "harness", folder / "harness/dsh", folder / "harness/dsh/profile"):
                level.mkdir()
                os.chmod(level, 0o777)
            probe("probe_" + label, ["/workspace/dsh-agent-like-" + label, "--agent-like",
                                     agent_side + "/agent-like-" + label, args.escalation_fields], pythonpath, 900)
    else:
        probe("probe", ["/workspace/dsh-image-probe"], "/job/p/src", 1500)
    receipt["jobs"] = [{"job": job.job_name, "node": job.node} for job in jobs]
except Exception as error:
    receipt["error"] = "%s: %s" % (type(error).__name__, error)
    receipt["traceback"] = traceback.format_exc()[-3000:]
finally:
    if lease is not None:
        try:
            receipt["release"] = str(compute.release(lease))[:500]
        except Exception as error:
            receipt["release_error"] = repr(error)[:500]
    host.close()
    states = []
    for job in backend._jobs.values():
        try:
            states.append({"job": job.job_name, "state": backend._refresh(job).value})
        except Exception as error:
            states.append({"job": job.job_name, "refresh_error": repr(error)[:300]})
    receipt["after_release"] = states
    modes = {m.get("mode"): m for m in (receipt.get("probe") or {}).get("modes", [])}
    receipt["ok"] = bool(modes) and bool(modes.get("shell_with_read", {}).get("image_reached_model"))
    if args.agent_like:
        after = (receipt.get("probe_after") or {}).get("agent_like") or {}
        receipt["ok"] = (bool(after.get("turns")) and all(t.get("status") == "ok" and t.get("image_parts")
                                                          and t["sessions_openable"].get("ok")
                                                          and not {"write", "edit"} & set(t.get("tools") or ())
                                                          for t in after["turns"])
                         and bool((after.get("trace_export") or {}).get("ok")))
    (out / "probe_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt.get(k) for k in ("ok", "lease", "jobs", "after_release", "error")}))
