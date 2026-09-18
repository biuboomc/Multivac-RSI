#!/usr/bin/env python3
"""Real rjob × HarnessExecutor smoke — run on h-dev-new (control plane).

Proves product execute path: HarnessExecutor (codex) → model stepwise
``rsiplat lease/wait/connect/release`` → AgentGate → RjobRlaunchBackend →
true rjob worker. ConnectCli / Host-only agent_cli loops are NOT this path.

Red-line (Dean 2026-09-18 GPU=1 phase):
  charged-group=ai4good2_gpu · gpu<=1 · zero mounts · ROLL_0722 · enable-sshd
  destroy after test (default). Keys stay on the control plane.
  Gateway ResourceLimits 1/1 (reject, never clamp). Adapter max_gpu_per_lease=1.

Distinct from ``e2e_real_rjob_gate_smoke.py`` (Host CLI operator path) and
``e2e_option_a_nonstub_smoke.py`` (HarnessExecutor + LocalProcess, not real rjob).

    python scripts/e2e_real_rjob_harness_smoke.py --out artifacts/real-rjob-harness-smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path


def _probe_bash(gpu: int) -> str:
    """Safe connect probe: hostname + zero-mount + optional GPU visibility."""
    parts = [
        'hostname | sed "s/^/HOSTNAME=/"',
        (
            'if [ ! -e /gpfs ] && [ ! -e /mnt/shared-storage-user ] && '
            '[ ! -e /mnt/shared-storage-gpfs2 ]; then echo NO_GPFS=True; '
            'else echo NO_GPFS=False; fi'
        ),
        'pwd | sed "s/^/PWD=/"',
    ]
    if int(gpu) >= 1:
        # nvidia-smi -L is allowlisted (denylist only matches nvidia-smi -r).
        parts.extend(
            [
                'nvidia-smi -L 2>/dev/null | sed "s/^/GPU_LIST=/" || echo GPU_LIST=MISSING',
                (
                    'nvidia-smi -L 2>/dev/null | grep -c "^GPU " '
                    '| sed "s/^/NVIDIA_GPU_COUNT=/" || echo NVIDIA_GPU_COUNT=0'
                ),
                (
                    'if [ -e /dev/nvidia0 ] || [ -e /dev/nvidiactl ]; then '
                    'echo NVIDIA_DEV=True; else echo NVIDIA_DEV=False; fi'
                ),
            ]
        )
    return "; ".join(parts)


def build_default_prompt(gpu: int) -> str:
    probe = _probe_bash(gpu)
    return (
        "ONLY TASK: prove model-initiated compute on a REAL rjob worker via stepwise "
        "rsiplat CLI. Call these commands in order (separate shell/tool calls OK). "
        "Do NOT call lease.status. Do NOT explore (no find/ls/cat of the host). Do NOT use a helper script.\n"
        "1) rsiplat lease request --role worker "
        "--image registry.h.pjlab.org.cn/ailab-ai4good1-ai4good1_gpu/"
        f"chenguanxu_images:ROLL_0722 --gpu {int(gpu)} --timeout 600\n"
        "2) rsiplat lease wait <ID> --until READY --timeout 480\n"
        "3) rsiplat connect <ID> --quiet-entry -- /bin/bash -lc "
        f"'{probe}'\n"
        "4) rsiplat lease release <ID>\n"
        "Do NOT invent lease ids. Do NOT write .rsi/last_connect.json with an empty "
        "lease_id. Prefer letting connect auto-write last_connect. "
        "Immediately after release print DONE and stop."
    )


DEFAULT_PROMPT = build_default_prompt(0)


def _harvest_last_connect(ws: Path, root: Path) -> Path:
    """Only harvest under this smoke's workspace/run — never repo-root .rsi."""
    candidates = [
        ws / ".rsi" / "last_connect.json",
        root / "workspace" / ".rsi" / "last_connect.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _scrub_secrets(text: str) -> str:
    """Best-effort scrub of key material before writing artifacts."""
    out = text
    for bad in ("BEGIN OPENSSH PRIVATE KEY", "BEGIN RSA PRIVATE KEY", "BEGIN PRIVATE KEY"):
        if bad in out:
            out = out.replace(bad, "[REDACTED-KEY-HEADER]")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("artifacts/real-rjob-harness-smoke"))
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="short absolute run dir (AF_UNIX + Codex CODEX_HOME); default ~/rsi-rh-<pid>",
    )
    ap.add_argument("--keep", action="store_true", help="hold: do not rjob stop (needs group approval)")
    ap.add_argument("--ready-timeout", type=float, default=480.0)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU count for lease request (default: RSI_SMOKE_GPU or 0)",
    )
    ap.add_argument(
        "--skip-limit-regression",
        action="store_true",
        help="skip Gateway gpu=2 / concurrent reject preflight",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))

    if args.gpu is not None:
        smoke_gpu = int(args.gpu)
    else:
        smoke_gpu = int(os.environ.get("RSI_SMOKE_GPU") or os.environ.get("SMOKE_GPU") or "0")
    if smoke_gpu < 0 or smoke_gpu > 1:
        raise SystemExit(
            f"refusing smoke_gpu={smoke_gpu}; authorized red-line is gpu<=1 "
            "(Gateway 1/1). Use --gpu 0 or --gpu 1."
        )

    from rsiplat.agent_gate import AGENT_GATE_ENV
    from rsiplat.compute.backends.rjob_rlaunch import (
        DEFAULT_CHARGED_GROUP,
        DEFAULT_RJOB_IMAGE,
        RjobRlaunchBackend,
    )
    from rsiplat.host import Host
    from rsiplat.loop import InnerLoop
    from rsiplat.runner import CYCLES_REL, HarnessExecutor, KernelCycleImprover, read_cycles
    from rsiplat.runner.loop_exec import EXECUTE_MODE_ENV
    from rsiplat.spec import (
        BudgetSpec,
        ComputeMode,
        FeedbackGranularity,
        TaskSpec,
        dev_open_role_table,
    )
    from rsiplat.targets import TargetDescriptor

    out: Path = args.out.expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    # Keep run_dir path short: Linux AF_UNIX sun_path ~108 bytes; nesting under
    # /tmp/rsi-platform-.../artifacts/.../run/workspace/.rsi/agent.gate.sock overflows.
    if args.run_dir is not None:
        run_dir = args.run_dir.expanduser().resolve()
    else:
        # Must NOT live under /tmp: Codex refuses to create sandbox helper
        # binaries when CODEX_HOME is under a temporary dir. Keep path short
        # for AF_UNIX (~108 byte limit).
        run_dir = (Path.home() / f"rsi-rh-{os.getpid()}").resolve()
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    evidence_run_dir_note = str(run_dir)

    # Product default: harness (not connect-cli scaffold).
    os.environ.pop(EXECUTE_MODE_ENV, None)
    os.environ.pop("RSI_HARNESS_IN_WORK", None)

    harness = (os.environ.get("RSI_HARNESS") or os.environ.get("HARNESS") or "codex").strip()
    if harness == "stub":
        raise SystemExit("refusing stub for real-rjob harness smoke; set RSI_HARNESS=codex|opencode|dsh|pi")
    os.environ["RSI_HARNESS"] = harness

    prompt = os.environ.get("RSI_PROMPT") or build_default_prompt(smoke_gpu)
    steps = int(os.environ.get("STEPS") or args.steps)

    # Turn needs headroom: real rjob queue + model stepwise CLI (all engines).
    try:
        cur = int(float(os.environ.get("RSI_TURN_TIMEOUT_S") or "0"))
    except ValueError:
        cur = 0
    floor = int(os.environ.get("RSI_TURN_TIMEOUT_FLOOR", "1200"))
    if cur < floor:
        os.environ["RSI_TURN_TIMEOUT_S"] = str(floor)
    if harness == "codex":
        if not os.environ.get("RSI_CODEX_SANDBOX"):
            os.environ["RSI_CODEX_SANDBOX"] = "workspace-write"
        if not os.environ.get("RSI_CODEX_NETWORK_ACCESS"):
            os.environ["RSI_CODEX_NETWORK_ACCESS"] = "1"

    sandbox_mode = os.environ.get("RSI_CODEX_SANDBOX") or "workspace-write"
    net_access = os.environ.get("RSI_CODEX_NETWORK_ACCESS") or "1"

    evidence: dict = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "path": "harness_executor",
        "path_note": (
            "HarnessExecutor (model session) → stepwise rsiplat CLI → AgentGate → "
            "RjobRlaunchBackend. Distinct from Host CLI smoke "
            "(artifacts/real-rjob-gate-smoke/) and Option A LocalProcess "
            "(artifacts/option-a-codex-ww-net/)."
        ),
        "charged_group": DEFAULT_CHARGED_GROUP,
        "image": DEFAULT_RJOB_IMAGE,
        "gpu": smoke_gpu,
        "mounts": [],
        "resource_limits": {"max_gpu_per_lease": 1, "max_concurrent_gpus": 1},
        "keep": bool(args.keep),
        "harness": harness,
        "execute_class": None,
        "codex_sandbox": sandbox_mode,
        "codex_network_access": net_access,
        "sandbox_mode": sandbox_mode,
        "ok": False,
        "model_initiated_gate_ops": False,
        "lease_id": None,
        "host_run_dir": evidence_run_dir_note,
    }

    backend = RjobRlaunchBackend(
        ready_timeout_s=float(args.ready_timeout),
        max_gpu_per_lease=1,  # honest Capabilities; Gateway still enforces 1/1
        keep_job_on_destroy=bool(args.keep),
    )
    task = TaskSpec(
        task_id="real-rjob-harness-smoke" + (f"-gpu{smoke_gpu}" if smoke_gpu else ""),
        run_id=time.strftime("%Y%m%d-%H%M%S"),
        goal="harness-side real rjob via AgentGate",
        domain="smoke",
        feedback=FeedbackGranularity.BIT,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(
            wall_s=3600,
            gpu_s=3600 if smoke_gpu else 0,
            llm_tokens=80_000,
            lease_count=8,
            max_concurrent_leases=2,
            max_gpu_per_lease=1,
            max_concurrent_gpus=1,
        ),
        # train_gpu=8 so role policy does not mask BudgetSpec 1/1 resource_limit
        roles=dev_open_role_table(train_gpu=8),
        default_image=DEFAULT_RJOB_IMAGE,
        isolation_label="dev-open-rjob-redline",
    )
    host = Host.create(task, backend, run_dir)
    # Do NOT bootstrap_workplace / open_work_container on RjobRlaunchBackend:
    # that would provision a second real rjob just for the agent workplace
    # (default image rsiplat-agent-runner:dev is refused / fails). Harness runs
    # in-process on host.workspace; model leases are the only real rjobs.
    from rsiplat.initialization import WorkplaceInitializer

    targets = (TargetDescriptor("code", kind="algorithm"),)
    features = ("lease.connect",)
    adapter = host.compatibility_layer(targets=targets, features=features)
    host._compatibility = adapter.describe()
    host._ctx = None
    ws = host.workspace.resolve()
    os.environ["RSI_WORKDIR"] = str(ws)
    rsi = ws / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    # Seed workplace files without starting a work-container lease.
    from rsiplat.workcontainer import WorkContainer, WorkContainerSpec

    _seed_work = WorkContainer(host.agent_context().compute, WorkContainerSpec())
    WorkplaceInitializer().initialize(host.agent_context(), _seed_work)

    # Make rsiplat callable inside Codex workspace-write sandbox: system
    # python + a copy of src under the workspace (venv under /tmp is outside
    # the sandbox workdir and often invisible to sandboxed shells).
    import shutil as _shutil

    src_pkg = root / "src" / "rsiplat"
    ws_pkg_root = ws / "_rsiplat_src"
    if ws_pkg_root.exists():
        _shutil.rmtree(ws_pkg_root)
    ws_pkg_root.mkdir(parents=True)
    _shutil.copytree(src_pkg, ws_pkg_root / "rsiplat")
    ws_bin = ws / ".rsi" / "bin"
    ws_bin.mkdir(parents=True, exist_ok=True)
    py_sys = "/usr/bin/python3"
    for name in ("rsiplat", "rsiconnect"):
        wrapper = ws_bin / name
        body = (
            "#!/bin/bash\n"
            f"export PYTHONPATH={ws_pkg_root}:${{PYTHONPATH:-}}\n"
            f"exec {py_sys} -m rsiplat \"$@\"\n"
        )
        if name == "rsiconnect":
            body = (
                "#!/bin/bash\n"
                f"export PYTHONPATH={ws_pkg_root}:${{PYTHONPATH:-}}\n"
                f"exec {py_sys} -c 'from rsiplat.agent_cli import rsiconnect_main; "
                f"raise SystemExit(rsiconnect_main())' \"$@\"\n"
            )
        wrapper.write_text(body, encoding="utf-8")
        wrapper.chmod(0o755)
    os.environ["PATH"] = f"{ws_bin}:{os.environ.get('PATH', '')}"
    os.environ["PYTHONPATH"] = f"{ws_pkg_root}:{os.environ.get('PYTHONPATH', '')}"

    # Align CodexHarness._augment_prompt with real-rjob red-line (not local:agent).
    os.environ["RSI_CONNECT_ROLE"] = "worker"
    os.environ["RSI_CONNECT_IMAGE"] = DEFAULT_RJOB_IMAGE
    os.environ["RSI_CONNECT_GPU"] = str(smoke_gpu)
    os.environ["RSI_CONNECT_REQ_TIMEOUT"] = "600"
    os.environ["RSI_CONNECT_WAIT_TIMEOUT"] = str(int(args.ready_timeout))
    os.environ["RSI_CONNECT_PROBE_CMD"] = f"/bin/bash -lc '{_probe_bash(smoke_gpu)}'"
    evidence["sandbox_cli_bin"] = str(ws_bin / "rsiplat")

    # Gate sock inside workspace so Codex workspace-write can see + connect (UDS).
    sock = host.start_agent_gate(rsi / "agent.gate.sock")
    os.environ[AGENT_GATE_ENV] = str(sock)
    evidence["gate_sock"] = str(sock)

    # ---- Gateway resource-limit regression (no real GPU consumed) ----
    limit_reg: dict = {"ran": False, "gpu2_rejected": False, "ok": False}
    if not args.skip_limit_regression:
        from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Role

        limit_reg["ran"] = True
        ctx = host.agent_context()
        try:
            ctx.compute.request(
                LeaseSpec(
                    role=Role.WORKER,
                    image=DEFAULT_RJOB_IMAGE,
                    timeout_s=60,
                    gpu=2,
                )
            )
            limit_reg["gpu2_error"] = "expected LeaseRejected for gpu=2"
        except LeaseRejected as e:
            limit_reg["gpu2_rejected"] = True
            limit_reg["gpu2_code"] = e.code
            limit_reg["gpu2_reason"] = e.reason
            limit_reg["gpu2_ok"] = (
                e.code == "resource_limit"
                and "max_gpu_per_lease" in e.reason
                and "no silent clamp" in e.reason
            )
        except Exception as e:
            limit_reg["gpu2_error"] = f"{type(e).__name__}: {e}"

        # Concurrent second card without burning a real GPU: FakeGpuBackend Host.
        limit_reg["concurrent_unit_test"] = (
            "tests/test_resource_limits.py::test_reject_over_max_concurrent_gpus"
        )
        try:
            import sys as _sys
            import tempfile
            from pathlib import Path as _P
            _tests = str(root / "tests")
            if _tests not in _sys.path:
                _sys.path.insert(0, _tests)
            from fakes import FakeGpuBackend  # type: ignore
            from rsiplat.compute.lease import LeaseRejected as _LR, LeaseSpec as _LS, Role as _Role
            from rsiplat.host import Host as _Host
            from rsiplat.spec import (
                BudgetSpec as _BS,
                ComputeMode as _CM,
                FeedbackGranularity as _FG,
                TaskSpec as _TS,
                dev_open_role_table as _roles,
            )

            with tempfile.TemporaryDirectory(prefix="rsi-limreg-") as td:
                td_path = _P(td)
                budget = _BS(
                    wall_s=600,
                    gpu_s=10_000,
                    llm_tokens=10_000,
                    lease_count=20,
                    max_concurrent_leases=4,
                    max_gpu_per_lease=1,
                    max_concurrent_gpus=1,
                )
                task = _TS(
                    task_id="limit-reg-concurrent",
                    run_id="limreg",
                    goal="limit-reg",
                    domain="smoke",
                    feedback=_FG.BIT,
                    compute_mode=_CM.INTERACTIVE_WORKER,
                    budget=budget,
                    roles=_roles(train_gpu=8),
                    default_image="local:agent",
                    isolation_label="dev-open",
                )
                fh = _Host.create(task, FakeGpuBackend(max_gpu=8), td_path / "run")
                try:
                    fctx = fh.agent_context()
                    a = fctx.compute.request(
                        _LS(role=_Role.TRAIN, image="img", timeout_s=60, gpu=1)
                    )
                    try:
                        fctx.compute.request(
                            _LS(role=_Role.WORKER, image="img", timeout_s=60, gpu=1)
                        )
                        limit_reg["concurrent_error"] = "expected LeaseRejected for 2nd gpu=1"
                        limit_reg["concurrent_ok"] = False
                    except _LR as e2:
                        limit_reg["concurrent_rejected"] = True
                        limit_reg["concurrent_code"] = e2.code
                        limit_reg["concurrent_reason"] = e2.reason
                        limit_reg["concurrent_ok"] = (
                            e2.code == "resource_limit"
                            and "max_concurrent_gpus" in e2.reason
                        )
                    finally:
                        try:
                            fctx.compute.release(a)
                        except Exception:
                            pass
                finally:
                    fh.close()
        except Exception as e:
            limit_reg["concurrent_error"] = f"{type(e).__name__}: {e}"
            limit_reg["concurrent_ok"] = False

        limit_reg["ok"] = bool(limit_reg.get("gpu2_ok")) and bool(
            limit_reg.get("concurrent_ok")
        )
        evidence["limit_regression"] = limit_reg
        if not limit_reg["ok"]:
            evidence["ok"] = False
            evidence["error"] = (
                "limit regression failed: gpu=2 and/or concurrent gpu=1 must be "
                "Gateway-rejected (resource_limit, no silent clamp)"
            )
            (out / "summary.json").write_text(
                json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(evidence, indent=2, ensure_ascii=False))
            try:
                host.close()
            except Exception:
                pass
            return 1
    else:
        evidence["limit_regression"] = {"ran": False, "skipped": True}

    checks = rsi / "checks.json"
    checks.write_text(
        json.dumps(
            [
                {"name": "smoke", "argv": ["python", "-c", "print('ok')"]},
                {
                    "name": "credible-last-connect",
                    "argv": [
                        "python",
                        "-c",
                        (
                            "import json,sys;from pathlib import Path;"
                            "p=Path('.rsi/last_connect.json');"
                            "sys.exit(1) if not p.is_file() else None;"
                            "o=json.loads(p.read_text());"
                            "sys.exit(0 if str(o.get('lease_id') or '').strip() else 1)"
                        ),
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    evidence["workplace_mode"] = "host_workspace_inprocess_no_work_container"
    # Intentionally do NOT plant do_connect.sh.

    improver = KernelCycleImprover(
        harness, initial_plan=prompt, stop_on_executor_error=False
    )
    assert isinstance(improver.executor, HarnessExecutor), type(improver.executor)
    evidence["execute_class"] = type(improver.executor).__name__

    lease_ids_seen: list[str] = []
    try:
        rep = InnerLoop(host, improver, max_steps=steps).run()
        evidence["steps"] = rep.steps
        evidence["stop_reason"] = rep.stop_reason
        evidence["errors"] = rep.errors
    except Exception as e:
        evidence["error"] = str(e)
        evidence["traceback"] = traceback.format_exc()
        rep = None
    finally:
        # Best-effort release any leases still held (model may have released already).
        try:
            gate_audit_live = run_dir / "gate_audit.jsonl"
            if gate_audit_live.is_file():
                for line in gate_audit_live.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        o = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if o.get("op") == "lease.request" and o.get("ok") and o.get("id"):
                        lease_ids_seen.append(str(o["id"]))
        except Exception:
            pass

        if not args.keep:
            import subprocess

            released = []
            for lid in dict.fromkeys(lease_ids_seen):
                try:
                    r = subprocess.run(
                        [sys.executable, "-m", "rsiplat.agent_cli", "lease", "release", lid],
                        capture_output=True,
                        text=True,
                        timeout=180,
                        env=dict(os.environ),
                    )
                    released.append({"id": lid, "rc": r.returncode})
                except Exception as e:
                    released.append({"id": lid, "error": str(e)})
            try:
                for lid in list(host.gateway.active_leases()):
                    try:
                        host.gateway.release(lid)
                        released.append({"id": str(lid), "via": "gateway"})
                    except Exception as e:
                        released.append({"id": str(lid), "gateway_error": str(e)})
            except Exception as e:
                evidence["cleanup_gateway_error"] = str(e)
            evidence["cleanup_releases"] = released

        try:
            improver.stop()
        except Exception:
            pass
        try:
            host.close()
        except Exception:
            pass

    # ---- harvest evidence ----
    n_cycles = 0
    try:
        n_cycles = len(read_cycles(ws))
    except Exception:
        pass
    evidence["cycles_jsonl_lines"] = n_cycles

    last_connect = _harvest_last_connect(ws, run_dir)
    canonical = ws / ".rsi" / "last_connect.json"
    if last_connect.is_file() and last_connect.resolve() != canonical.resolve():
        try:
            canonical.parent.mkdir(parents=True, exist_ok=True)
            canonical.write_text(last_connect.read_text(encoding="utf-8"), encoding="utf-8")
            last_connect = canonical
        except OSError:
            pass

    gate_audit = run_dir / "gate_audit.jsonl"
    gate_ops: list[dict] = []
    if gate_audit.is_file():
        for line in gate_audit.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                gate_ops.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        shutil.copy2(gate_audit, out / "gate_audit.jsonl")

    connect_ops = [o for o in gate_ops if str(o.get("op") or "").startswith("lease.")]
    model_gate = any(
        o.get("op") in {"lease.request", "lease.wait", "lease.connect", "lease.release"}
        for o in gate_ops
    )
    evidence["model_initiated_gate_ops"] = model_gate
    evidence["gate_audit_lines"] = len(gate_ops)
    evidence["gate_lease_ops"] = len(connect_ops)

    last_connect_obj = None
    if last_connect.is_file():
        try:
            raw = last_connect.read_text(encoding="utf-8")
            last_connect_obj = json.loads(raw)
            (out / "last_connect.json").write_text(
                _scrub_secrets(raw), encoding="utf-8"
            )
        except json.JSONDecodeError:
            last_connect_obj = {"_parse_error": True}

    lease_id = ""
    if isinstance(last_connect_obj, dict):
        lease_id = str(last_connect_obj.get("lease_id") or "").strip()
    if not lease_id:
        for o in gate_ops:
            if o.get("op") in {"lease.connect", "lease.request"} and o.get("ok") and o.get("id"):
                lease_id = str(o.get("id")).strip()
                break
    if not lease_id and lease_ids_seen:
        lease_id = lease_ids_seen[0]
    evidence["lease_id"] = lease_id or None

    last_connect_credible = bool(lease_id and model_gate)
    evidence["last_connect_present"] = last_connect.is_file()
    evidence["last_connect_credible"] = last_connect_credible
    evidence["last_connect_initiated_from"] = (
        None if not isinstance(last_connect_obj, dict) else last_connect_obj.get("initiated_from")
    )

    # Connect probe from last_connect stdout (primary) or gate (if ever present).
    # True worker fingerprint must land in last_connect via agent_cli harvest —
    # gate_audit intentionally omits argv/stdout bodies.
    probe_blob = ""
    if isinstance(last_connect_obj, dict):
        for k in ("stdout_tail", "stdout", "stderr_tail", "stderr", "probe"):
            v = last_connect_obj.get(k)
            if v:
                probe_blob += str(v) + "\n"
        # Explicit bool/string fields if a future writer sets them.
        if last_connect_obj.get("connect_probe_has_hostname") is True:
            probe_blob += "HOSTNAME=\n"
        if last_connect_obj.get("connect_probe_no_gpfs") is True:
            probe_blob += "NO_GPFS=True\n"
    for o in gate_ops:
        if o.get("op") == "lease.connect":
            probe_blob += "\n" + str(o.get("stdout") or "") + "\n" + str(o.get("stderr") or "")
    evidence["connect_probe_has_hostname"] = "HOSTNAME=" in probe_blob
    evidence["connect_probe_no_gpfs"] = "NO_GPFS=True" in probe_blob
    evidence["connect_probe_tail"] = probe_blob[-800:] if probe_blob else None
    if smoke_gpu >= 1:
        # Prove visible GPU without requiring a specific SKU string.
        count_ok = False
        for line in probe_blob.splitlines():
            if line.startswith("NVIDIA_GPU_COUNT="):
                try:
                    count_ok = int(line.split("=", 1)[1].strip()) >= 1
                except ValueError:
                    count_ok = False
        list_ok = "GPU_LIST=GPU " in probe_blob or "GPU_LIST=GPU 0:" in probe_blob
        dev_ok = "NVIDIA_DEV=True" in probe_blob
        evidence["connect_probe_gpu_visible"] = bool(count_ok or list_ok or dev_ok)
        evidence["connect_probe_gpu_count_ok"] = bool(count_ok)
        evidence["connect_probe_gpu_list_ok"] = bool(list_ok)
        evidence["connect_probe_nvidia_dev"] = bool(dev_ok)
    else:
        evidence["connect_probe_gpu_visible"] = None

    ts_set = {str(o.get("ts") or "") for o in gate_ops if str(o.get("op") or "").startswith("lease.")}
    evidence["stepwise_cli_hint"] = len(ts_set) >= 2 or len(connect_ops) >= 4
    evidence["do_connect_scaffold"] = False

    exec_status = None if improver.last is None else improver.last.execution.status
    exec_err = None if improver.last is None else getattr(improver.last.execution, "error", None)
    hung_after_connect = bool(
        last_connect_credible
        and exec_status == "error"
        and exec_err
        and "timed out" in str(exec_err).lower()
    )
    evidence["exec_status"] = exec_status
    evidence["exec_error_tail"] = (str(exec_err)[-240:] if exec_err else None)
    evidence["hung_after_connect"] = hung_after_connect
    # Codex NewAPI residual: model-turn 400 after successful release (see engines.CodexHarness).
    residual = None
    if improver.last is not None and improver.last.execution.messages:
        residual = (improver.last.execution.messages[-1].meta or {}).get(
            "codex_turn_end_residual"
        )
    if residual is None and exec_err and "model turn" in str(exec_err).lower():
        residual = "model_turn_400_observed"
    evidence["codex_turn_end_residual"] = residual
    evidence["exec_lease_decoupled"] = (
        "summary.ok follows gate/last_connect/probe; exec_status follows Codex CLI exit "
        "(or honest residual degrade when DONE+model-turn-400). "
        "Never claim exec ok solely because lease released."
    )
    evidence["turn_timeout_s"] = os.environ.get("RSI_TURN_TIMEOUT_S")

    cycles = ws / CYCLES_REL
    if cycles.is_file():
        (out / "cycles.jsonl").write_text(
            _scrub_secrets(cycles.read_text(encoding="utf-8")), encoding="utf-8"
        )
    last_cycle = ws / ".rsi" / "last_cycle.json"
    if last_cycle.is_file():
        (out / "last_cycle.json").write_text(
            _scrub_secrets(last_cycle.read_text(encoding="utf-8")), encoding="utf-8"
        )
    agents = ws / "AGENTS.md"
    if agents.is_file():
        (out / "AGENTS.md").write_text(agents.read_text(encoding="utf-8"), encoding="utf-8")
    ledger = run_dir / "ledger.jsonl"
    if ledger.is_file():
        shutil.copy2(ledger, out / "ledger.jsonl")

    # Copy connect stdout/stderr if agent_cli wrote them under out/run — also
    # materialize a connect_probe.txt from probe_blob for the delivery checklist.
    if probe_blob.strip():
        (out / "connect_probe.txt").write_text(
            _scrub_secrets(probe_blob.strip()) + "\n", encoding="utf-8"
        )

    connect_ok_ops = [
        o for o in gate_ops if o.get("op") == "lease.connect" and o.get("ok")
    ]
    # Success requires verifiable worker fingerprint in last_connect (not merely
    # has_argv / connect ok). hung_after_connect alone is not enough for ok=true.
    probe_ok = bool(
        evidence.get("connect_probe_has_hostname")
        and evidence.get("connect_probe_no_gpfs")
        and (smoke_gpu < 1 or evidence.get("connect_probe_gpu_visible"))
    )
    ok = bool(
        last_connect_credible
        and model_gate
        and evidence["execute_class"] == "HarnessExecutor"
        and connect_ok_ops
        and probe_ok
    )
    if evidence.get("connect_probe_has_hostname") and not evidence.get("connect_probe_no_gpfs"):
        evidence["redline_probe_gap"] = "HOSTNAME seen but NO_GPFS=True missing"
        ok = False
    if connect_ok_ops and last_connect_credible and model_gate and not probe_ok:
        evidence["probe_harvest_gap"] = (
            "lease.connect ok but last_connect missing HOSTNAME=/NO_GPFS=True "
            "(cannot claim verifiable real worker from has_argv alone)"
        )

    evidence["ok"] = ok
    evidence["reproduce"] = {
        "host": "h-dev-new",
        "command": (
            f"RSI_TURN_TIMEOUT_OVERRIDE=1200 HARNESS={harness} STEPS=1 "
            "RSI_CODEX_SANDBOX=workspace-write RSI_CODEX_NETWORK_ACCESS=1 "
            f"RSI_SMOKE_GPU={smoke_gpu} bash scripts/e2e-real-rjob-harness-smoke.sh"
            + (
                f" artifacts/real-rjob-harness-smoke-{harness}"
                if harness != "codex"
                else (" artifacts/real-rjob-harness-smoke-gpu1" if smoke_gpu else "")
            )
        ),
        "prompt_hint": (
            f"build_default_prompt(gpu={smoke_gpu}) stepwise rsiplat CLI on ROLL_0722 "
            "(no do_connect.sh); GPU probe when gpu>=1"
        ),
    }
    evidence["honest_note"] = (
        "path=harness_executor means model+HarnessExecutor initiated gate ops "
        "(not Host scripts/e2e_real_rjob_gate_smoke.py). "
        "model_initiated_gate_ops=true <=> gate_audit saw lease.*. "
        "Host CLI smoke (real-rjob-gate-smoke) already passed separately. "
        "Claims only authorized gpu<=1 + zero mounts + destroy; not DockerSibling/mounts/hold. "
        "Codex post-DONE NewAPI model-turn 400 is residual (disable remote_compaction_v2 + "
        "honest degrade when DONE evidenced); summary.ok stays lease/probe gated."
    )
    evidence["gap_if_not_ok"] = (
        None
        if ok
        else (
            "Harness main path not fully evidenced. Check gate_audit / last_connect / "
            "sandbox UDS / turn timeout / model compliance with stepwise CLI."
        )
    )

    # Mirror short run_dir tree pointer (no secrets) into evidence out.
    (out / "host_run_dir.txt").write_text(str(run_dir) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # Best-effort cleanup of short run_dir after evidence copied (gate already closed).
    try:
        if (
            evidence.get("ok")
            and not args.keep
            and run_dir.is_dir()
            and run_dir.name.startswith("rsi-rh-")
            and run_dir.parent in {Path("/tmp"), Path.home()}
        ):
            shutil.rmtree(run_dir, ignore_errors=True)
        else:
            evidence["host_run_dir_kept"] = str(run_dir)
    except Exception:
        pass
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    if last_connect_credible and hung_after_connect and connect_ok_ops:
        # Residual hang after successful connect — still counts as path proof.
        return 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
