"""Validate task-package configs and Agent-safe projections without running jobs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.eval_backends import registry_names  # noqa: E402
from rsiplat.eval_config import adapter_catalog, validate_evaluation_config  # noqa: E402
from rsiplat.task_package import assert_no_host_leak, load_task_package  # noqa: E402


def main() -> int:
    package_root = ROOT / "examples" / "task_packages"
    known = set(registry_names()) | {item.id for item in adapter_catalog()}
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for manifest in sorted(package_root.glob("*/manifest.json")):
        try:
            package = load_task_package(manifest)
            assert_no_host_leak(package.agent.to_dict(), context=str(manifest))
            cfg = package.host.evaluation_config
            cfg_errors = validate_evaluation_config(cfg, adapter_names=known) if cfg else ["missing evaluation_config"]
            errors.extend(f"{manifest.parent.name}: {error}" for error in cfg_errors)
            if package.host.recursive_config is not None and not package.agent.recursive_plan:
                errors.append(f"{manifest.parent.name}: recursive plan missing from Agent projection")
            rows.append({
                "package": manifest.parent.name,
                "evaluation_config": cfg.config_id if cfg else None,
                "ownership": cfg.ownership if cfg else None,
                "recursive_levels": package.host.recursive_config.worker_count if package.host.recursive_config else 0,
                "agent_projection_ok": True,
                "errors": cfg_errors,
            })
        except Exception as exc:  # noqa: BLE001 - validator reports all packages
            errors.append(f"{manifest.parent.name}: {type(exc).__name__}: {exc}")
    result = {"ok": not errors, "packages": rows, "errors": errors}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
