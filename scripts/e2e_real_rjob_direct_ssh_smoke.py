#!/usr/bin/env python3
"""Real rjob direct-ssh smoke — run on the control plane.

gpu=0, zero mounts, image and charged group from the site profile (``--image``
overrides). The worker role gets ``direct_ssh``; the smoke generates the lease key
the way an Agent does (``ssh_setup``), runs a command and copies a file through
the Host gate, releases the lease and checks the revoke record in the ledger.

    python scripts/e2e_real_rjob_direct_ssh_smoke.py --site examples/sites/SITE.json \
        --out /var/tmp/direct-ssh-smoke
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", help="worker image (default: site rjob_image)")
    ap.add_argument("--worker-python", help="absolute python in the worker image for the relay")
    ap.add_argument("--ready-timeout", type=float, default=900.0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root / "src"), os.environ.get("PYTHONPATH")]))

    from multivac_rsi.agent_cli import ssh_setup
    from multivac_rsi.agent_gate import AGENT_GATE_ENV, call_gate
    from multivac_rsi.budget import LedgerKind
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.host import Host
    from multivac_rsi.site_profile import backend_site_options, load_site
    from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
    from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table

    site = load_site(args.site)
    rjob = backend_site_options("rjob", site)
    if "direct_ssh_port" not in rjob:
        raise SystemExit("site profile has no rjob_direct_ssh_port")
    image = args.image or rjob["image"]
    out = args.out
    if out.exists():
        raise SystemExit(f"{out} exists; pass a new --out")
    out.mkdir(parents=True)
    os.environ["MULTIVAC_RSI_SSH_DIR"] = str(out / "agent-ssh")
    evidence: dict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "image": image, "gpu": 0,
                      "mounts": [], "direct_ssh_port": rjob["direct_ssh_port"], "ok": False}

    options = dict(rjob, image=image)
    if args.worker_python:
        options["worker_python"] = args.worker_python
    backend = RjobRlaunchBackend(**options, rsi_host_root=site["runs_root"], ready_timeout_s=args.ready_timeout,
                                 max_gpu_per_lease=0, job_prefix="direct-ssh-smoke")
    roles = dev_open_role_table(train_gpu=0)
    roles[Role.WORKER] = replace(roles[Role.WORKER], direct_ssh=True)
    task = TaskSpec(task_id="real-rjob-direct-ssh-smoke", run_id=time.strftime("%Y%m%d-%H%M%S"),
                    goal="real rjob direct ssh smoke", domain="smoke", feedback=FeedbackGranularity.BIT,
                    compute_mode=ComputeMode.INTERACTIVE_WORKER,
                    budget=BudgetSpec(wall_s=3600, gpu_s=0, llm_tokens=0, lease_count=2, max_concurrent_leases=1),
                    roles=roles, default_image=image, isolation_label="dev-open-rjob-direct-ssh")
    host = Host.create(task, backend, out / "run")
    sock = host.start_agent_gate()
    os.environ[AGENT_GATE_ENV] = str(sock)
    lid = None
    released = False
    try:
        lid = call_gate(sock, {"op": "lease.request", "role": "worker", "image": image, "gpu": 0,
                               "timeout_s": 1800})["result"]["id"]
        evidence["lease_id"] = lid
        wait = call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": args.ready_timeout},
                         timeout_s=args.ready_timeout + 60)
        if not wait.get("ok"):
            raise RuntimeError(f"lease wait failed: {wait.get('error')}")
        cfg = ssh_setup(lid)
        target = f"rsi-{lid}"

        def ssh(command, **kw):
            return subprocess.run(["ssh", "-F", str(cfg), target, command], capture_output=True, timeout=180, **kw)

        run = ssh("echo hello-$((40+2)); hostname; id -un", text=True)
        evidence["echo"] = {"rc": run.returncode, "stdout": run.stdout, "stderr": run.stderr[-800:]}
        if run.returncode != 0 or run.stdout.splitlines()[:1] != ["hello-42"]:
            raise RuntimeError("ssh command failed")

        payload = out / "blob.bin"
        payload.write_bytes(os.urandom(1_000_000))
        digest = hashlib.sha256(payload.read_bytes()).hexdigest()
        scp = subprocess.run(["scp", "-F", str(cfg), str(payload), f"{target}:/tmp/multivac-rsi-direct-ssh.bin"],
                             capture_output=True, text=True, timeout=180)
        check = ssh("sha256sum /tmp/multivac-rsi-direct-ssh.bin", text=True)
        evidence["scp"] = {"rc": scp.returncode, "stderr": scp.stderr[-800:], "sha256_local": digest,
                           "sha256_remote": check.stdout.split()[:1]}
        if scp.returncode != 0 or check.stdout.split()[:1] != [digest]:
            raise RuntimeError("scp round trip failed")

        rel = call_gate(sock, {"op": "lease.release", "id": lid}, timeout_s=300)
        released = bool(rel.get("ok"))
        revokes = [e.data for e in host.ledger.of_kind(LedgerKind.SESSION_CMD) if e.note == "ssh_revoke"]
        evidence["revoke_records"] = len(revokes)
        evidence["revoke_has_command"] = bool(revokes) and "echo hello-$((40+2))" in revokes[0].get("record", "")
        if not evidence["revoke_has_command"]:
            raise RuntimeError("ssh_revoke record missing the command")
        again = ssh("true")
        evidence["after_release_rc"] = again.returncode
        if again.returncode == 0:
            raise RuntimeError("ssh still works after release")
        evidence["ok"] = True
    except Exception as exc:
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
    finally:
        if lid and not released:
            try:
                evidence["released"] = bool(call_gate(sock, {"op": "lease.release", "id": lid}, timeout_s=300).get("ok"))
            except Exception as exc:
                evidence["release_error"] = repr(exc)
        else:
            evidence["released"] = released
        host.close()
        for name in ("ledger.jsonl", "gate_audit.jsonl"):
            if (out / "run" / name).is_file():
                shutil.copy2(out / "run" / name, out / name)
        (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    return 0 if evidence["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
