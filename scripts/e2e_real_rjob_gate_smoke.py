#!/usr/bin/env python3
"""Real rjob × AgentGate smoke — run on control-host (control plane).

Red-line (Dean 2026-09-17):
  charged group and image from the site profile · gpu=0 · zero mounts · enable-sshd
  destroy after test (default). Keys stay on the control plane.

    python scripts/e2e_real_rjob_gate_smoke.py --site examples/sites/SITE.json \
        --out artifacts/real-rjob-gate-smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


def _loads_result(stdout: str) -> dict:
    """CLI prints result JSON (or envelope under --raw)."""
    text = (stdout or "").strip()
    if not text:
        return {}
    data = json.loads(text)
    if isinstance(data, dict) and "result" in data and "ok" in data:
        return data.get("result") or {}
    return data if isinstance(data, dict) else {"raw": data}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("artifacts/real-rjob-gate-smoke"))
    ap.add_argument("--site", type=Path, required=True,
                    help="site profile (multivac_rsi.site.v1) supplying rjob deployment values")
    ap.add_argument("--keep", action="store_true", help="hold: do not rjob stop (needs group approval)")
    ap.add_argument("--ready-timeout", type=float, default=480.0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))

    from multivac_rsi.agent_gate import AGENT_GATE_ENV
    from multivac_rsi.host import Host
    from multivac_rsi.site_profile import backend_site_options, load_site
    from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
    from multivac_rsi.spec import (
        BudgetSpec,
        ComputeMode,
        FeedbackGranularity,
        TaskSpec,
        dev_open_role_table,
    )

    site = load_site(args.site)
    rjob = backend_site_options("rjob", site)
    image = rjob["image"]
    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = out / "run"

    evidence: dict = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "charged_group": rjob["charged_group"],
        "image": image,
        "gpu": 0,
        "mounts": [],
        "keep": bool(args.keep),
        "ok": False,
    }

    backend = RjobRlaunchBackend(
        **rjob,
        rsi_host_root=site["runs_root"],
        ready_timeout_s=float(args.ready_timeout),
        max_gpu_per_lease=0,
        keep_job_on_destroy=bool(args.keep),
    )
    task = TaskSpec(
        task_id="real-rjob-gate-smoke",
        run_id=time.strftime("%Y%m%d-%H%M%S"),
        goal="real rjob via AgentGate smoke",
        domain="smoke",
        feedback=FeedbackGranularity.BIT,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(
            wall_s=1800,
            gpu_s=0,
            llm_tokens=0,
            lease_count=4,
            max_concurrent_leases=2,
        ),
        roles=dev_open_role_table(train_gpu=0),
        default_image=image,
        isolation_label="dev-open-rjob-redline",
    )
    host = Host.create(task, backend, run_dir)
    sock = host.start_agent_gate()
    os.environ[AGENT_GATE_ENV] = str(sock)
    evidence["gate_sock"] = str(sock)

    py = sys.executable
    lease_id: str | None = None

    def cli(argv: list[str], *, timeout: float = 120) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [py, "-m", "multivac_rsi.agent_cli", *argv],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(os.environ),
        )

    try:
        r = cli(
            [
                "lease",
                "request",
                "--role",
                "worker",
                "--image",
                image,
                "--gpu",
                "0",
                "--timeout",
                "600",
                "--json",
            ],
            timeout=max(120.0, float(args.ready_timeout) + 60),
        )
        (out / "lease_request.stdout").write_text(r.stdout or "", encoding="utf-8")
        (out / "lease_request.stderr").write_text(r.stderr or "", encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"lease request failed: {r.stderr or r.stdout}")
        body = _loads_result(r.stdout)
        lease_id = body.get("id") or body.get("lease_id")
        evidence["lease_id"] = lease_id
        if not lease_id:
            raise RuntimeError(f"empty lease_id in {body!r}")

        r = cli(
            [
                "lease",
                "wait",
                lease_id,
                "--until",
                "READY",
                "--timeout",
                str(int(args.ready_timeout)),
            ],
            timeout=float(args.ready_timeout) + 60,
        )
        (out / "lease_wait.stdout").write_text(r.stdout or "", encoding="utf-8")
        (out / "lease_wait.stderr").write_text(r.stderr or "", encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"lease wait failed: {r.stderr or r.stdout}")
        evidence["wait"] = _loads_result(r.stdout)

        r = cli(["lease", "entry", lease_id], timeout=60)
        (out / "lease_entry.stdout").write_text(r.stdout or "", encoding="utf-8")
        (out / "lease_entry.stderr").write_text(r.stderr or "", encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"lease entry failed: {r.stderr or r.stdout}")
        entry_wrap = _loads_result(r.stdout)
        evidence["entry"] = entry_wrap
        entry = entry_wrap.get("entry") if isinstance(entry_wrap.get("entry"), dict) else entry_wrap
        blob = json.dumps(entry).lower()
        if entry.get("protocol") != "ssh":
            raise RuntimeError(f"expected protocol=ssh, got {entry!r}")
        if "begin" in blob and "private" in blob:
            raise RuntimeError("entry appears to leak key material")
        if "key" in entry:
            raise RuntimeError("entry contains key field")

        probe = (
            "/bin/bash",
            "-lc",
            "hostname | sed 's/^/HOSTNAME=/'; "
            "if [ ! -e /gpfs ] && [ ! -e /mnt/shared-storage-user ] && [ ! -e /mnt/shared-storage-gpfs2 ]; "
            "then echo NO_GPFS=True; else echo NO_GPFS=False; fi; "
            "pwd | sed 's/^/PWD=/'",
        )
        r = cli(
            ["connect", lease_id, "--quiet-entry", "--", *probe],
            timeout=180,
        )
        (out / "connect.stdout").write_text(r.stdout or "", encoding="utf-8")
        (out / "connect.stderr").write_text(r.stderr or "", encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"connect failed: {r.stderr or r.stdout}")
        evidence["connect_stdout"] = r.stdout
        evidence["connect_stderr"] = r.stderr
        combined = (r.stdout or "") + "\n" + (r.stderr or "")
        if "HOSTNAME=" not in combined:
            raise RuntimeError(f"connect missing HOSTNAME: out={r.stdout!r} err={r.stderr!r}")
        if "NO_GPFS=True" not in combined:
            raise RuntimeError(f"NO_GPFS probe failed under zero-mount red-line: {combined!r}")

        evidence["ok"] = True
    except Exception as e:
        evidence["error"] = str(e)
        evidence["traceback"] = traceback.format_exc()
    finally:
        if lease_id and not args.keep:
            r = cli(["lease", "release", lease_id], timeout=180)
            (out / "lease_release.stdout").write_text(r.stdout or "", encoding="utf-8")
            (out / "lease_release.stderr").write_text(r.stderr or "", encoding="utf-8")
            evidence["released"] = r.returncode == 0
        elif lease_id and args.keep:
            evidence["released"] = False
            evidence["keep_note"] = "job left running; group approval required"
        try:
            host.close()
        except Exception:
            pass

        audit_src = run_dir / "gate_audit.jsonl"
        if audit_src.is_file():
            shutil.copy2(audit_src, out / "gate_audit.jsonl")
            evidence["gate_audit_lines"] = sum(1 for _ in audit_src.open(encoding="utf-8"))
        for name in ("ledger.jsonl",):
            src = run_dir / name
            if src.is_file():
                shutil.copy2(src, out / name)

        (out / "summary.json").write_text(
            json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    return 0 if evidence.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
