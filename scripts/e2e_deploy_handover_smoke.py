#!/usr/bin/env python3
"""Deploy HANDOVER smoke (second half) — run on control-host control plane.

Assumes gen1 deploy is already RUNNING (init keep=True). This script:
  1) request_deploy(gen2, gpu=1) remounting SAME platform RSI dir
  2) copy base weights into self/gen2 (or reuse if present)
  3) launch_vllm_serve + health via worker_python (python3+urllib)
  4) mark_generation_served(gen2)
  5) attach_harness(gen2) with on-disk .rsi evidence (NOT URL-only)
  6) handover_stop gen1 via rjob stop (never delete) after can_handover_stop

Do NOT touch Sep18 rsi-ssh-probe / rsi-gate-client jobs.
Do NOT stop gen1 until harness_attached=true AND harness_generation=gen2 on disk.
If NEW gen2 Unschedulable >10 min: rjob stop that new job only; leave gen1.

    source /etc/profile.d/ssh-init.sh
    python3 scripts/e2e_deploy_handover_smoke.py \\
      --site examples/sites/pjlab_h_cluster.json \\
      --out artifacts/deploy-handover-gen2-20260919 \\
      --platform-rsi-name rsi-20260919-033935-6eb296a6 \\
      --prev-rjob-name rsi-20260919-090343-0f1334-23866135 \\
      --prev-lease-id lease-b16399788ac4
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


# Script EXAMPLE only — not a rsiplat Host/platform default.
# Prefer --image / RSI_DEPLOY_IMAGE in real runs.
EXAMPLE_DEPLOY_IMAGE = (
    "registry.example/project-gpu/account_image:ROLL_0722"
)
# Script EXAMPLE MiniCPM path — not a platform default.
# Prefer --model-source / RSI_BASE_MODEL_SOURCE.
EXAMPLE_MODEL_SOURCE = Path(
    "/mnt/shared-storage-user/account/rsi/models/models--openbmb--MiniCPM5-2B"
)
PROTECTED = (
    "rsi-ssh-probe-20260918-64525861",
    "rsi-gate-client-20260918-73410860",
)
GEN_NEXT = "gen2"
GEN_PREV = "gen1"


def _rjob_list_text() -> str:
    try:
        p = subprocess.run(
            ["bash", "-lc", "source /etc/profile.d/ssh-init.sh 2>/dev/null; rjob list 2>&1"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return f"<rjob list failed: {e!r}>"


def _rjob_get_state(name: str) -> str:
    try:
        p = subprocess.run(
            [
                "bash",
                "-lc",
                f"source /etc/profile.d/ssh-init.sh 2>/dev/null; rjob get {name} 2>&1 | head -80",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        blob = (p.stdout or "") + (p.stderr or "")
        for key in ("Running", "Stopped", "Failed", "Succeeded", "Pending", "Unschedulable", "Inqueue"):
            if key.lower() in blob.lower():
                # prefer explicit match lines
                for line in blob.splitlines():
                    if name in line or "phase" in line.lower() or "status" in line.lower():
                        for k in (
                            "Running",
                            "Stopped",
                            "Failed",
                            "Succeeded",
                            "Pending",
                            "Unschedulable",
                            "Inqueue",
                        ):
                            if k.lower() in line.lower():
                                return k
                return key
        return blob[:200].replace("\n", " ")
    except Exception as e:
        return f"error:{e!r}"


def _rjob_stop(name: str) -> dict:
    p = subprocess.run(
        [
            "bash",
            "-lc",
            f"source /etc/profile.d/ssh-init.sh 2>/dev/null; rjob stop {name} 2>&1",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return {
        "argv": f"rjob stop {name}",
        "rc": p.returncode,
        "stdout": (p.stdout or "")[:2000],
        "stderr": (p.stderr or "")[:1000],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--site", type=Path, required=True,
                    help="site profile (rsiplat.site.v1) supplying rjob deployment values and runs_root")
    ap.add_argument("--keep-gen2", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ready-timeout", type=float, default=900.0)
    ap.add_argument("--unschedulable-limit-s", type=float, default=600.0)
    ap.add_argument("--health-attempts", type=int, default=60)
    ap.add_argument("--health-interval", type=float, default=10.0)
    ap.add_argument("--generation", default=GEN_NEXT)
    ap.add_argument("--prev-generation", default=GEN_PREV)
    ap.add_argument(
        "--image",
        default=None,
        help="DEPLOY image (default: $RSI_DEPLOY_IMAGE or script EXAMPLE_DEPLOY_IMAGE; "
             "not a rsiplat platform default)",
    )
    ap.add_argument(
        "--model-source",
        type=Path,
        default=None,
        help="base weights (default: $RSI_BASE_MODEL_SOURCE or script EXAMPLE_MODEL_SOURCE; "
             "not a rsiplat platform default)",
    )
    ap.add_argument(
        "--skip-copy",
        action="store_true",
        help="reuse existing self/<gen2>/ weights if present",
    )
    ap.add_argument("--platform-rsi-name", required=True)
    ap.add_argument("--prev-rjob-name", required=True)
    ap.add_argument("--prev-lease-id", default=None)
    ap.add_argument("--prev-serve-url", default="http://cluster.example:8000")
    ap.add_argument(
        "--copy-from-gen1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="copy weights from self/gen1 into self/gen2 when not skip-copy",
    )
    args = ap.parse_args()

    # Resolve smoke defaults: CLI > env > script EXAMPLE (documented, not platform).
    import os as _os
    if not args.image:
        args.image = (_os.environ.get("RSI_DEPLOY_IMAGE") or "").strip() or EXAMPLE_DEPLOY_IMAGE
    if args.model_source is None:
        _env_src = (_os.environ.get("RSI_BASE_MODEL_SOURCE") or "").strip()
        args.model_source = Path(_env_src) if _env_src else EXAMPLE_MODEL_SOURCE

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))

    from rsiplat.compute.backends.rjob_rlaunch import RSI_MOUNT_DST, RjobRlaunchBackend
    from rsiplat.site_profile import load_site, rjob_options
    from rsiplat.compute.lease import LeaseState
    from rsiplat.host import Host
    from rsiplat.serve import harness_serve_config, worker_local_health_argv
    from rsiplat.spec import (
        BudgetSpec,
        ComputeMode,
        FeedbackGranularity,
        TaskSpec,
        dev_open_role_table,
    )

    site = load_site(args.site)
    rjob = rjob_options(site)
    ADAPTER_RSI_ROOT = Path(site["runs_root"])
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    run_dir = out / "run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    attach_wd = out / "harness_attach"
    attach_wd.mkdir(parents=True, exist_ok=True)

    evidence: dict = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "deploy_handover_gen2",
        "charged_group": rjob["charged_group"],
        "image": args.image,
        "gpu": 1,
        "generation_id": args.generation,
        "prev_generation": args.prev_generation,
        "platform_rsi_name": args.platform_rsi_name,
        "prev_rjob_name": args.prev_rjob_name,
        "prev_lease_id": args.prev_lease_id,
        "keep_gen2": bool(args.keep_gen2),
        "ok": False,
        "blocker": None,
        "protected_probes": list(PROTECTED),
    }

    which = shutil.which("rjob")
    evidence["rjob_which"] = which
    evidence["ssh_init_exists"] = Path("/etc/profile.d/ssh-init.sh").is_file()
    if not which:
        evidence["blocker"] = "rjob not on PATH — source /etc/profile.d/ssh-init.sh first"
        (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(evidence, indent=2))
        return 2

    if args.prev_rjob_name in PROTECTED:
        evidence["blocker"] = "refusing to treat protected probe as prev deploy"
        (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        return 2

    list_before = _rjob_list_text()
    (out / "01-rjob-list-before.txt").write_text(list_before + "\n", encoding="utf-8")
    evidence["protected_still_listed"] = {
        name: (name in list_before) for name in PROTECTED
    }
    evidence["gen1_state_before"] = _rjob_get_state(args.prev_rjob_name)

    name = str(args.platform_rsi_name).strip().strip("/")
    existing = ADAPTER_RSI_ROOT / name
    if not existing.is_dir():
        evidence["blocker"] = f"platform RSI dir missing: {existing}"
        (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(evidence, indent=2))
        return 2

    backend = RjobRlaunchBackend(
        **{**rjob, "image": args.image},
        rsi_host_root=ADAPTER_RSI_ROOT,
        ready_timeout_s=float(args.ready_timeout),
        max_gpu_per_lease=1,
        keep_job_on_destroy=bool(args.keep_gen2),
        delete_job_on_destroy=False,
    )
    backend._platform_rsi_name = name
    evidence["platform_rsi_remount"] = True

    task = TaskSpec(
        task_id="deploy-handover-gen2",
        run_id=time.strftime("%Y%m%d-%H%M%S"),
        goal="deploy handover: gen2 serve + attach + stop gen1",
        domain="smoke",
        feedback=FeedbackGranularity.BIT,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(
            wall_s=7200,
            gpu_s=50_000,
            llm_tokens=0,
            lease_count=8,
            max_concurrent_leases=4,
            max_gpu_per_lease=1,
            max_concurrent_gpus=4,
        ),
        roles=dev_open_role_table(train_gpu=1),
        default_image=args.image,
        isolation_label="deploy-handover-gen2",
    )
    host = Host.create(task, backend, run_dir)
    host.set_rsi_id(args.platform_rsi_name)
    lease_id = None
    gen2_rjob = None
    try:
        # Bookkeep prev generation (served from init half; lease not in this process).
        host.generations.register(args.prev_generation)
        host.generations.mark_served(args.prev_generation)
        if args.prev_serve_url:
            host.generations.set_serve_url(args.prev_generation, args.prev_serve_url)

        # 1) DEPLOY gen2
        t_req = time.time()
        lease_id = host.request_deploy(
            args.generation,
            gpu=1,
            image=args.image,
            timeout_s=7200,
            wait=True,
            wait_timeout_s=float(args.ready_timeout),
            bind=True,
        )
        evidence["gen2_lease_id"] = str(lease_id)
        st = host.host_compute().state(lease_id)
        evidence["gen2_lease_state_after_deploy"] = st.value
        if st not in (LeaseState.READY, LeaseState.RUNNING):
            evidence["blocker"] = f"gen2 deploy not READY (state={st.value})"
            # If unschedulable / failed: stop NEW job only when we know the name
            try:
                jobs = getattr(backend, "_jobs", {}) or {}
                for job in jobs.values():
                    if getattr(job, "job_name", None):
                        gen2_rjob = job.job_name
                        break
            except Exception:
                pass
            if gen2_rjob and (time.time() - t_req) >= float(args.unschedulable_limit_s):
                evidence["gen2_emergency_stop"] = _rjob_stop(gen2_rjob)
            raise RuntimeError(evidence["blocker"])

        try:
            jobs = getattr(backend, "_jobs", {}) or {}
            for job in jobs.values():
                if getattr(job, "job_name", None):
                    gen2_rjob = job.job_name
                    evidence["gen2_rjob_name"] = gen2_rjob
                    evidence["gen2_rjob_replica"] = getattr(job, "replica", None)
                    break
        except Exception as e:
            evidence["gen2_rjob_name_error"] = repr(e)

        host_mount_root = ADAPTER_RSI_ROOT / name
        evidence["host_mount_root"] = str(host_mount_root)

        # 2) weights under self/gen2
        dest = host_mount_root / "self" / args.generation
        if args.skip_copy and dest.is_dir() and any(dest.iterdir()):
            host.generations.register(args.generation)
            host.generations.set_weight_dir(args.generation, dest)
            host.generations.set_live_weight_dir(dest)
            evidence["copy_skipped"] = True
        else:
            dest.mkdir(parents=True, exist_ok=True)
            src = None
            if args.copy_from_gen1:
                gen1_dir = host_mount_root / "self" / args.prev_generation
                if gen1_dir.is_dir() and any(gen1_dir.iterdir()):
                    src = gen1_dir
            if src is None:
                src = args.model_source
            if not Path(src).is_dir():
                evidence["blocker"] = f"weight source missing: {src}"
                raise RuntimeError(evidence["blocker"])
            t0 = time.time()
            host.copy_base_model_into(
                args.generation, source=src, mount_root=host_mount_root, weight_dir=dest
            )
            evidence["copy_seconds"] = round(time.time() - t0, 1)
            evidence["copy_source"] = str(src)
        evidence["weight_dir_host"] = str(dest)
        rel = dest.relative_to(host_mount_root)
        weight_dir_worker = Path(RSI_MOUNT_DST) / rel
        evidence["weight_dir_worker"] = str(weight_dir_worker)
        listing = sorted(p.name for p in dest.iterdir()) if dest.is_dir() else []
        evidence["copy_dest_listing"] = listing[:80]
        evidence["copy_dest_count"] = len(listing)
        (out / "copy_dest_listing.txt").write_text("\n".join(listing) + "\n", encoding="utf-8")
        if not listing:
            evidence["blocker"] = "gen2 weight dir empty"
            raise RuntimeError(evidence["blocker"])

        # 3) serve + health
        serve_url = host.launch_vllm_serve(
            lease_id, weight_dir=weight_dir_worker, port=8000, background=True
        )
        evidence["serve_url_candidate"] = serve_url
        health_urls = [serve_url]
        local_url = "http://127.0.0.1:8000"
        if serve_url.rstrip("/") != local_url:
            health_urls.append(local_url)

        from rsiplat.serve import health_check_serve

        health_ok = False
        health_detail: dict = {}
        last_err = None
        for attempt in range(1, int(args.health_attempts) + 1):
            for url in health_urls:
                try:
                    path = health_check_serve(url)
                    health_ok = True
                    health_detail = {
                        "attempt": attempt,
                        "url": url,
                        "path": path,
                        "via": "control_plane",
                    }
                    break
                except Exception as e:
                    last_err = repr(e)
                try:
                    hc = host.host_compute()
                    probe = worker_local_health_argv(port=8000)
                    er = hc.connect_exec(lease_id, probe, timeout_s=30)
                    rc = getattr(er, "exit_code", None)
                    out_s = (getattr(er, "stdout", "") or "")[:2000]
                    err_s = (getattr(er, "stderr", "") or "")[:1000]
                    (out / f"health_worker_attempt{attempt}.txt").write_text(
                        f"rc={rc}\nstdout:\n{out_s}\nstderr:\n{err_s}\n",
                        encoding="utf-8",
                    )
                    if rc == 0 and out_s.strip():
                        health_ok = True
                        health_detail = {
                            "attempt": attempt,
                            "url": local_url,
                            "via": "worker_python",
                            "stdout_head": out_s[:500],
                            "probe": "python3+urllib",
                        }
                        break
                except Exception as e2:
                    last_err = f"worker_python: {e2!r}; prior={last_err}"
            if health_ok:
                break
            # Unschedulable/stuck mid-health should not apply; only pre-READY.
            time.sleep(float(args.health_interval))

        evidence["health"] = health_detail if health_ok else {"ok": False, "last_err": last_err}
        (out / "health.json").write_text(json.dumps(evidence["health"], indent=2) + "\n", encoding="utf-8")
        if not health_ok:
            evidence["blocker"] = f"vLLM health failed after {args.health_attempts} attempts"
            raise RuntimeError(evidence["blocker"])

        # 4) mark_served gen2
        require = health_detail.get("via") == "control_plane"
        rec = host.mark_generation_served(
            args.generation,
            serve_url=evidence["serve_url_candidate"],
            require_health=require,
            health_attempts=1,
        )
        evidence["served"] = bool(rec.served)
        evidence["serve_url"] = rec.serve_url

        # 5) truly attach harness (disk evidence)
        if dest:
            host.generations.set_live_weight_dir(dest)
        host.attach_harness(args.generation, workdir=attach_wd, start_harness=True)
        snap = host.generations.snapshot()
        evidence["generation_snapshot"] = snap
        (out / "generation_snapshot.json").write_text(
            json.dumps(snap, indent=2) + "\n", encoding="utf-8"
        )
        # Copy attach dir evidence into artifact root AND out/.rsi/ (Review residual)
        rsi_out = out / ".rsi"
        rsi_out.mkdir(parents=True, exist_ok=True)
        for rel_name in (
            "harness_generation",
            "harness_attached",
            "serve_url",
            "generation_snapshot.json",
            "harness_config.json",
        ):
            src_p = attach_wd / ".rsi" / rel_name
            if src_p.is_file():
                shutil.copy2(src_p, out / f"attach_{rel_name.replace('/', '_')}")
                shutil.copy2(src_p, rsi_out / rel_name)

        hg = (attach_wd / ".rsi" / "harness_generation").read_text(encoding="utf-8").strip()
        ha = (attach_wd / ".rsi" / "harness_attached").read_text(encoding="utf-8").strip()
        evidence["harness_attached"] = (
            host.generations.harness_generation == args.generation
            and bool(host.generations.get(args.generation).harness_attached)
            and hg == args.generation
            and ha == "true"
        )
        evidence["harness_generation"] = host.generations.harness_generation
        evidence["harness_disk"] = {
            "workdir": str(attach_wd),
            "harness_generation": hg,
            "harness_attached": ha,
            "serve_url": (
                (attach_wd / ".rsi" / "serve_url").read_text(encoding="utf-8").strip()
                if (attach_wd / ".rsi" / "serve_url").is_file()
                else None
            ),
        }
        evidence["harness_serve_config"] = harness_serve_config(
            rec.serve_url,
            generation_id=args.generation,
            harness_attached=True,
        )
        if not evidence["harness_attached"]:
            evidence["blocker"] = (
                "attach incomplete: need harness_attached=true AND "
                f"harness_generation={args.generation} on disk+registry"
            )
            raise RuntimeError(evidence["blocker"])

        ok_h, reason = host.generations.can_handover_stop(next_generation=args.generation, initiator="platform")
        evidence["can_handover_stop"] = {"ok": ok_h, "reason": reason}
        if not ok_h:
            evidence["blocker"] = f"can_handover_stop failed: {reason}"
            raise RuntimeError(evidence["blocker"])

        # 6) stop gen1 only (rjob stop; never delete). Prev lease not in this Host.
        evidence["gen1_stop_before"] = _rjob_get_state(args.prev_rjob_name)
        list_mid = _rjob_list_text()
        (out / "02-rjob-list-before-stop-gen1.txt").write_text(list_mid + "\n", encoding="utf-8")
        stop_res = _rjob_stop(args.prev_rjob_name)
        evidence["gen1_handover_stop"] = stop_res
        time.sleep(3)
        evidence["gen1_stop_after"] = _rjob_get_state(args.prev_rjob_name)
        list_after = _rjob_list_text()
        (out / "03-rjob-list-after.txt").write_text(list_after + "\n", encoding="utf-8")
        evidence["protected_after"] = {name: (name in list_after) for name in PROTECTED}
        evidence["gen2_state_after"] = (
            _rjob_get_state(gen2_rjob) if gen2_rjob else None
        )

        # Flatten summary fields requested by PM
        evidence["gen1"] = {
            "lease_id": args.prev_lease_id,
            "rjob_name": args.prev_rjob_name,
            "serve_url": args.prev_serve_url,
            "stop_before": evidence["gen1_stop_before"],
            "stop_after": evidence["gen1_stop_after"],
        }
        evidence["gen2"] = {
            "lease_id": evidence.get("gen2_lease_id"),
            "rjob_name": evidence.get("gen2_rjob_name"),
            "serve_url": evidence.get("serve_url"),
            "health": evidence.get("health"),
            "served": evidence.get("served"),
            "harness_attached": evidence.get("harness_attached"),
            "harness_generation": evidence.get("harness_generation"),
        }

        # PM step-1 fields
        evidence["rsi_id"] = args.platform_rsi_name
        host.set_rsi_id(args.platform_rsi_name)
        wdir = None
        try:
            wdir = host.generations.get(args.generation).weight_dir
        except Exception:
            wdir = evidence.get("weight_dir_host") or evidence.get("weight_dir_worker")
        if wdir:
            host.generations.set_live_weight_dir(wdir)
        evidence["live_weight_dir"] = (
            str(host.generations.live_weight_dir)
            if host.generations.live_weight_dir
            else wdir
        )
        evidence["harness_disk_evidence"] = {
            "harness_attached_path": ".rsi/harness_attached",
            "harness_generation_path": ".rsi/harness_generation",
            "harness_config_path": ".rsi/harness_config.json",
            "generation_snapshot_path": ".rsi/generation_snapshot.json",
            "serve_url_path": ".rsi/serve_url",
            "harness_attached": ha,
            "harness_generation": hg,
        }
        evidence["ok"] = bool(
            evidence.get("served")
            and evidence.get("harness_attached")
            and evidence.get("harness_generation") == args.generation
            and stop_res.get("rc", 1) == 0
        )
        evidence["note"] = (
            "gen2 kept running (keep_gen2); gen1 stopped via rjob stop after "
            "disk-backed attach. Never deleted. Sep18 probes untouched."
        )
    except Exception as e:
        evidence["error"] = repr(e)
        evidence["traceback"] = traceback.format_exc()
        if not evidence.get("blocker"):
            evidence["blocker"] = repr(e)
        # If gen2 never became healthy and we spent long enough, stop NEW only
        elapsed = time.time() - time.mktime(
            time.strptime(evidence["ts"], "%Y-%m-%dT%H:%M:%SZ")
        )
        if gen2_rjob and not evidence.get("served"):
            # check Unschedulable
            st_g = _rjob_get_state(gen2_rjob)
            evidence["gen2_state_on_error"] = st_g
            if "Unschedulable" in str(st_g) or elapsed >= float(args.unschedulable_limit_s):
                if "Unschedulable" in str(st_g) and elapsed >= float(args.unschedulable_limit_s):
                    evidence["gen2_emergency_stop"] = _rjob_stop(gen2_rjob)
                    evidence["note"] = (
                        "gen2 Unschedulable >10min: stopped NEW gen2 only; gen1 left running"
                    )
    finally:
        (out / "summary.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )
        # KEEP gen2: do not host.close() when keep_gen2 (would local-kill; cluster hold via flag)
        if not args.keep_gen2:
            try:
                host.close()
            except Exception as e:
                evidence["close_error"] = repr(e)
                (out / "summary.json").write_text(
                    json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
                )
        else:
            evidence["gen2_kept_running"] = True
            (out / "summary.json").write_text(
                json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
            )

    print(json.dumps(evidence, indent=2))
    return 0 if evidence.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
