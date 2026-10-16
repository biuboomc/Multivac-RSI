"""Platform startup entry for self-referential RSI initialization.

Call chain (Review evidence)
----------------------------
``python -m rsiplat.self_boot``
  → ``main``
  → ``Host.start_self_referential``
  → ``Host.create``
  → ``Host.run_self_referential_boot``
      → mount_space / ``copy_base_model_into`` (``self/<gen>``)
      → ``request_deploy`` (explicit image / RSI_DEPLOY_IMAGE, gpu=1)
      → ``launch_vllm_serve``
      → health (``health_check_serve`` and/or worker ``python+urllib``)
      → ``mark_generation_served``
      → ``attach_harness`` (on-disk ``.rsi/``)

Smokes must call the same Host API; they are not the source of truth.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    import os

    from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    from rsiplat.host import Host
    from rsiplat.site_profile import load_site, rjob_options
    from rsiplat.spec import (
        BudgetSpec,
        ComputeMode,
        FeedbackGranularity,
        TaskSpec,
        dev_open_role_table,
    )

    p = argparse.ArgumentParser(prog="python -m rsiplat.self_boot")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument(
        "--site",
        type=Path,
        required=True,
        help="site profile (rsiplat.site.v1); supplies rjob deployment values and runs_root",
    )
    p.add_argument("--generation", default="gen1")
    p.add_argument("--rsi-id", default=None)
    p.add_argument("--mount-root", type=Path, default=None)
    p.add_argument(
        "--model-source",
        type=Path,
        default=None,
        help="base weights path (or set RSI_BASE_MODEL_SOURCE); required unless --skip-copy",
    )
    p.add_argument("--skip-copy", action="store_true")
    p.add_argument("--weight-dir", type=Path, default=None)
    p.add_argument(
        "--image",
        default=None,
        help="DEPLOY image (or set RSI_DEPLOY_IMAGE); required — no platform default",
    )
    p.add_argument("--health-attempts", type=int, default=60)
    p.add_argument("--health-interval", type=float, default=10.0)
    p.add_argument("--harness-workdir", type=Path, default=None)
    p.add_argument("--ready-timeout", type=float, default=3600)
    args = p.parse_args(argv)

    image = (args.image or os.environ.get("RSI_DEPLOY_IMAGE") or "").strip() or None
    if not image:
        p.error("--image or RSI_DEPLOY_IMAGE is required (no platform deploy-image default)")
    model_source = args.model_source
    if model_source is None:
        env_src = (os.environ.get("RSI_BASE_MODEL_SOURCE") or "").strip()
        model_source = Path(env_src) if env_src else None
    if not args.skip_copy and model_source is None:
        p.error(
            "--model-source or RSI_BASE_MODEL_SOURCE is required unless --skip-copy "
            "(no platform MiniCPM default)"
        )

    task = TaskSpec(
        task_id="self-referential-boot",
        run_id=time.strftime("%Y%m%d-%H%M%S"),
        goal="self-referential boot main path",
        domain="boot",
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
        default_image=image,
        isolation_label="self-referential-boot",
    )
    site = load_site(args.site)
    backend = RjobRlaunchBackend(**rjob_options(site), rsi_host_root=site["runs_root"])
    host, result = Host.start_self_referential(
        task,
        backend,
        args.run_dir,
        generation_id=args.generation,
        rsi_id=args.rsi_id,
        mount_root=args.mount_root,
        model_source=model_source,
        skip_copy=args.skip_copy,
        weight_dir=args.weight_dir,
        image=image,
        health_attempts=args.health_attempts,
        health_interval_s=args.health_interval,
        harness_workdir=args.harness_workdir,
        wait_timeout_s=float(args.ready_timeout),
    )
    out = {
        "ok": result.ok,
        "entry": (
            "rsiplat.self_boot:main → Host.start_self_referential → "
            "Host.create → Host.run_self_referential_boot"
        ),
        "generation_id": result.generation_id,
        "lease_id": result.lease_id,
        "weight_dir": result.weight_dir,
        "serve_url": result.serve_url,
        "harness_attached": result.harness_attached,
        "harness_workdir": result.harness_workdir,
        "rsi_id": result.rsi_id,
        "live_weight_dir": result.live_weight_dir,
        "health_via": result.health_via,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    _ = host  # KEEP: do not close (would stop deploy)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
