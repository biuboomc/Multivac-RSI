#!/usr/bin/env python3
"""Deploy INIT smoke (first half) — run on control-host control plane.

Steps (Host main path — same API as ``python -m rsiplat.self_boot``):
  Host.run_self_referential_boot / Host.start_self_referential:
  1) ensure mount_space + copy base weights (EXAMPLE MiniCPM or --model-source) into self/<gen>/
  2) request_deploy(gen1, gpu=1, explicit image)
  3) launch_vllm_serve
  4) health (urllib / worker python) + mark_generation_served
  5) attach_harness (on-disk .rsi/)

  This smoke is a regression wrapper around the Host API, not a side main path.

KEEP: default --keep so destroy is hold (no rjob stop). Do NOT rjob delete.
Do NOT touch Sep18 rsi-ssh-probe / rsi-gate-client jobs.

    source /etc/profile.d/ssh-init.sh   # required before rjob
    python scripts/e2e_deploy_init_smoke.py --site examples/sites/pjlab_h_cluster.json \
        --out artifacts/deploy-init-smoke-20260919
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
GEN_ID = "gen1"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-steps", action="store_true",
                    help="use pre-step2 manual step sequence instead of Host.run_self_referential_boot")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--site", type=Path, required=True,
                    help="site profile (rsiplat.site.v1) supplying rjob deployment values and runs_root")
    ap.add_argument(
        "--keep",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="hold deploy on exit (no rjob stop). Default True for handover half.",
    )
    ap.add_argument("--ready-timeout", type=float, default=900.0)
    ap.add_argument("--health-attempts", type=int, default=60)
    ap.add_argument("--health-interval", type=float, default=10.0)
    ap.add_argument("--generation", default=GEN_ID)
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
        help="reuse existing self/<gen>/ weights; do not recopy",
    )
    ap.add_argument(
        "--platform-rsi-name",
        default=None,
        help=(
            "reuse existing host RSI dir name (sets backend._platform_rsi_name "
            "before DEPLOY so remount happens; no new mkdir). "
            "Example: rsi-20260919-033935-6eb296a6"
        ),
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
    from rsiplat.host import Host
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

    evidence: dict = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "deploy_init",
        "charged_group": rjob["charged_group"],
        "image": args.image,
        "gpu": 1,
        "generation_id": args.generation,
        "model_source": str(args.model_source),
        "keep": bool(args.keep),
        "skip_copy": bool(args.skip_copy),
        "platform_rsi_name_arg": args.platform_rsi_name,
        "ok": False,
        "blocker": None,
    }

    # Preflight: ssh-init / rjob on PATH
    which = shutil.which("rjob")
    evidence["rjob_which"] = which
    evidence["ssh_init_exists"] = Path("/etc/profile.d/ssh-init.sh").is_file()
    if not which:
        evidence["blocker"] = "rjob not on PATH — source /etc/profile.d/ssh-init.sh first"
        (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(evidence, indent=2))
        return 2

    if not args.skip_copy and not args.model_source.is_dir():
        evidence["blocker"] = f"model source missing: {args.model_source}"
        (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(evidence, indent=2))
        return 2

    backend = RjobRlaunchBackend(
        **{**rjob, "image": args.image},
        rsi_host_root=ADAPTER_RSI_ROOT,
        ready_timeout_s=float(args.ready_timeout),
        max_gpu_per_lease=1,
        keep_job_on_destroy=bool(args.keep),
        delete_job_on_destroy=False,
    )
    if args.platform_rsi_name:
        name = str(args.platform_rsi_name).strip().strip("/")
        if not name or "/" in name or name.startswith("."):
            raise SystemExit(f"invalid --platform-rsi-name: {args.platform_rsi_name!r}")
        existing = ADAPTER_RSI_ROOT / name
        if not existing.is_dir():
            evidence["blocker"] = f"platform RSI dir missing for remount: {existing}"
            (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(evidence, indent=2))
            return 2
        # Remount existing dir on DEPLOY (do NOT mkdir a new rsi-* tree).
        backend._platform_rsi_name = name
        evidence["platform_rsi_name_preseed"] = name
        evidence["platform_rsi_remount"] = True
    task = TaskSpec(
        task_id="deploy-init-smoke",
        run_id=time.strftime("%Y%m%d-%H%M%S"),
        goal="deploy init: copy base weights + vLLM serve + mark_served",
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
        isolation_label="deploy-init-smoke",
    )
    host = Host.create(task, backend, run_dir)
    host.set_rsi_id(args.platform_rsi_name)
    lease_id = None
    try:
        if not getattr(args, "legacy_steps", False):
            # Startup main path — identical Host API to python -m rsiplat.self_boot
            boot = host.run_self_referential_boot(
                args.generation,
                mount_root=None,
                model_source=args.model_source if not args.skip_copy else None,
                skip_copy=bool(getattr(args, "skip_copy", False)),
                weight_dir=Path(args.weight_dir) if getattr(args, "weight_dir", None) else None,
                image=args.image,
                health_attempts=int(args.health_attempts),
                health_interval_s=float(args.health_interval),
                harness_workdir=out / "harness",
                wait_timeout_s=float(args.ready_timeout),
            )
            lease_id = boot.lease_id
            evidence["via"] = "Host.run_self_referential_boot"
            evidence["entry"] = (
                "e2e_deploy_init_smoke → Host.run_self_referential_boot "
                "(same as Host.start_self_referential / python -m rsiplat.self_boot)"
            )
            evidence["lease_id"] = boot.lease_id
            evidence["serve_url"] = boot.serve_url
            evidence["weight_dir"] = boot.weight_dir
            evidence["live_weight_dir"] = boot.live_weight_dir
            evidence["rsi_id"] = boot.rsi_id
            evidence["harness_attached"] = boot.harness_attached
            evidence["harness_workdir"] = boot.harness_workdir
            evidence["health_via"] = boot.health_via
            evidence["ok"] = boot.ok
            (out / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(evidence, indent=2))
            return 0 if boot.ok else 1

        # 1) DEPLOY lease (creates platform RSI dir on first lease)
        lease_id = host.request_deploy(
            args.generation,
            gpu=1,
            image=args.image,
            timeout_s=7200,
            wait=True,
            wait_timeout_s=float(args.ready_timeout),
            bind=True,
        )
        evidence["lease_id"] = str(lease_id)
        # Assert READY before any serve / copy / machine_entry work
        from rsiplat.compute.lease import LeaseState

        st = host.host_compute().state(lease_id)
        evidence["lease_state_after_deploy"] = st.value
        if st not in (LeaseState.READY, LeaseState.RUNNING):
            evidence["blocker"] = (
                f"deploy lease not READY after request_deploy (state={st.value})"
            )
            raise RuntimeError(evidence["blocker"])

        # Job name from backend if available
        platform_name = getattr(backend, "_platform_rsi_name", None)
        evidence["platform_rsi_name"] = platform_name
        try:
            entry = host.host_compute().machine_entry(lease_id)
            evidence["machine_entry"] = {
                "host": getattr(entry, "host", None),
                "port": getattr(entry, "port", None),
                "protocol": getattr(entry, "protocol", None),
                "user": getattr(entry, "user", None),
            }
        except Exception as e:
            evidence["machine_entry_error"] = repr(e)

        # Try to capture rjob name from backend job table
        try:
            jobs = getattr(backend, "_jobs", {}) or {}
            for _k, job in list(jobs.items()):
                if getattr(job, "job_name", None):
                    evidence["rjob_name"] = job.job_name
                    evidence["rjob_replica"] = getattr(job, "replica", None)
                    evidence["rjob_image"] = getattr(job, "image", None)
                    evidence["rjob_gpu"] = getattr(job, "gpu", None)
                    break
        except Exception as e:
            evidence["rjob_name_error"] = repr(e)

        if not platform_name:
            evidence["blocker"] = "backend._platform_rsi_name empty after deploy"
            raise RuntimeError(evidence["blocker"])

        host_mount_root = ADAPTER_RSI_ROOT / platform_name
        evidence["host_mount_root"] = str(host_mount_root)
        if not host_mount_root.is_dir():
            evidence["blocker"] = f"platform RSI dir missing on host: {host_mount_root}"
            raise RuntimeError(evidence["blocker"])

        # 2) Host-copy model into self/<gen>/ under host RSI dir
        if args.skip_copy:
            # Reuse existing self/<gen>/ (do not allocate a new empty sibling).
            dest = host_mount_root / "self" / args.generation
            if not dest.is_dir():
                evidence["blocker"] = (
                    f"--skip-copy expected existing weights at {dest}"
                )
                raise RuntimeError(evidence["blocker"])
            host.generations.register(args.generation)
            host.generations.set_weight_dir(args.generation, dest)
            evidence["copy_skipped"] = True
            evidence["weights_reused"] = True
        else:
            t0 = time.time()
            dest = host.copy_base_model_into(
                args.generation,
                source=args.model_source,
                mount_root=host_mount_root,
            )
            evidence["copy_seconds"] = round(time.time() - t0, 1)
        evidence["weight_dir_host"] = str(dest)
        # Worker-visible path (same tree via GPFS mount)
        rel = dest.relative_to(host_mount_root)
        weight_dir_worker = Path(RSI_MOUNT_DST) / rel
        evidence["weight_dir_worker"] = str(weight_dir_worker)

        # Listing evidence (top-level only)
        listing = sorted(p.name for p in dest.iterdir()) if dest.is_dir() else []
        evidence["copy_dest_listing"] = listing[:80]
        evidence["copy_dest_count"] = len(listing)
        (out / "copy_dest_listing.txt").write_text(
            "\n".join(listing) + "\n", encoding="utf-8"
        )
        if not listing and not args.skip_copy:
            evidence["blocker"] = "copy destination empty"
            raise RuntimeError(evidence["blocker"])

        # 3) launch vLLM on worker
        serve_url = host.launch_vllm_serve(
            lease_id,
            weight_dir=weight_dir_worker,
            port=8000,
            background=True,
        )
        evidence["serve_url_candidate"] = serve_url

        # Prefer probing via worker localhost if public host is cluster-internal-only:
        # also try connect_exec python3+urllib to 127.0.0.1:8000 (curl denylisted).
        health_urls = [serve_url]
        local_url = "http://127.0.0.1:8000"
        if serve_url.rstrip("/") != local_url:
            health_urls.append(local_url)

        from rsiplat.serve import health_check_serve, worker_local_health_argv

        health_ok = False
        health_detail: dict = {}
        last_err = None
        for attempt in range(1, int(args.health_attempts) + 1):
            for url in health_urls:
                # Try from control plane first (stdlib urllib; unchanged)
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
                # Fallback: python3+urllib inside worker (no curl/wget)
                try:
                    hc = host.host_compute()
                    probe = worker_local_health_argv(port=8000)
                    er = hc.connect_exec(lease_id, probe, timeout_s=30)
                    rc = getattr(er, "exit_code", None)
                    out_s = (getattr(er, "stdout", "") or "")[:2000]
                    err_s = (getattr(er, "stderr", "") or "")[:1000]
                    (out / f"health_worker_attempt{attempt}.txt").write_text(
                        f"rc={rc}\nstdout:\n{out_s}\nstderr:\n{err_s}\n"
                        f"probe_argv0={probe[0]!r} probe_argv1={probe[1]!r}\n",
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
                        serve_url = local_url  # reachable URL; mark_served skips remote health
                        break
                except Exception as e2:
                    last_err = f"worker_python: {e2!r}; prior={last_err}"
            if health_ok:
                break
            time.sleep(float(args.health_interval))

        evidence["health"] = health_detail if health_ok else {"ok": False, "last_err": last_err}
        (out / "health.json").write_text(
            json.dumps(evidence["health"], indent=2) + "\n", encoding="utf-8"
        )
        if not health_ok:
            # Capture vllm log tail from worker
            try:
                er = host.host_compute().connect_exec(
                    lease_id,
                    ["bash", "-lc", "tail -n 80 /tmp/vllm-serve-8000.log || true"],
                    timeout_s=30,
                )
                (out / "vllm_log_tail.txt").write_text(
                    (getattr(er, "stdout", "") or "")
                    + "\n"
                    + (getattr(er, "stderr", "") or ""),
                    encoding="utf-8",
                )
            except Exception as e:
                evidence["vllm_log_error"] = repr(e)
            evidence["blocker"] = f"vLLM health failed after {args.health_attempts} attempts"
            raise RuntimeError(evidence["blocker"])

        # 4) mark_served (health already proven; for worker-local URL skip remote require)
        # If serve_url is only reachable inside worker, mark with require_health=False
        # after we already proved health, still record serve_url.
        require = health_detail.get("via") == "control_plane"
        rec = host.mark_generation_served(
            args.generation,
            serve_url=evidence["serve_url_candidate"],
            require_health=require,
            health_attempts=1,
        )
        snap = host.generations.snapshot()
        evidence["generation_snapshot"] = snap
        evidence["served"] = bool(rec.served)
        evidence["serve_url"] = rec.serve_url
        from rsiplat.serve import harness_serve_config

        evidence["harness_serve_config"] = harness_serve_config(rec.serve_url)
        evidence["harness_url"] = (rec.serve_url or evidence.get("serve_url_candidate"))
        (out / "generation_snapshot.json").write_text(
            json.dumps(snap, indent=2) + "\n", encoding="utf-8"
        )

        # PM step-1 fields
        evidence["rsi_id"] = args.platform_rsi_name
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
            else (str(wdir) if wdir else None)
        )
        evidence["ok"] = bool(rec.served) and health_ok
        evidence["note"] = (
            "Init keep=True: deploy lease left RUNNING for handover half. "
            "Do not rjob delete; release only via stop when handover completes."
        )
    except Exception as e:
        evidence["error"] = repr(e)
        evidence["traceback"] = traceback.format_exc()
        if not evidence.get("blocker"):
            evidence["blocker"] = repr(e)
    finally:
        (out / "summary.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )
        # KEEP: do NOT host.close()/gateway.shutdown — that would kill+destroy.
        # With keep_job_on_destroy the cluster job would still hold, but skipping
        # close avoids marking local lease KILLED. Process exit leaves rjob RUNNING.
        if not args.keep:
            try:
                host.close()
            except Exception as e:
                evidence["close_error"] = repr(e)
                (out / "summary.json").write_text(
                    json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
                )
        else:
            evidence["kept_running"] = True
            (out / "summary.json").write_text(
                json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
            )

    print(json.dumps(evidence, indent=2))
    return 0 if evidence.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
