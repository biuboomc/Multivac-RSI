#!/usr/bin/env python3
"""Smoke: RSIBench-Data eval/target contract (local stub, no network/GPU).

Writes evidence under artifacts/rsibench-eval-contract-smoke/.

BOUNDARY: eval/target contract ≠ data-gen agent ≠ self-mod; no Tinker/E2B.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.eval_contract import (  # noqa: E402
    BOUNDARY,
    BOUNDARY_NOTE,
    EvalSession,
    default_profile_path,
    load_eval_profile,
    register_eval_profile,
    write_smoke_summary,
)
from rsiplat.targets import TargetCatalog, TargetMode, TargetScope  # noqa: E402

ARTIFACT_DIR = ROOT / "artifacts" / "rsibench-eval-contract-smoke"
TZ = ZoneInfo("Asia/Shanghai")


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = ARTIFACT_DIR / "_stage" / "run"
    if run_dir.exists():
        # fresh stage for each smoke
        import shutil

        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    profile_path = default_profile_path()
    profile = load_eval_profile(profile_path)

    catalog = TargetCatalog()
    target = register_eval_profile(catalog, profile, kind="eval_task", mutable=False)
    # FIXED allow-list must still see the configurable eval target
    visible = catalog.describe(TargetScope(TargetMode.FIXED, (target.id,)))
    assert visible and visible[0].id == target.id

    session = EvalSession(profile, run_dir)
    observe = session.run_observe("smoke-att-1")  # first correct → aggregate 0.5
    selection = session.final_submit("smoke-att-1")
    summary_path = write_smoke_summary(
        out_dir=ARTIFACT_DIR,
        profile=profile,
        observe=observe,
        selection=selection,
        target=target,
    )

    # Enrich summary with smoke metadata (keep key fields intact)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["started_at_local"] = datetime.now(TZ).strftime(
        "%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)"
    )
    summary["artifact_dir"] = str(ARTIFACT_DIR)
    summary["profile_path"] = str(profile_path)
    summary["allow_list"] = [target.id]
    summary["target_mode"] = "fixed"
    summary["proven"] = [
        "configurable profile path (not hardcoded kernel)",
        "TargetCatalog FIXED allow-list includes eval_task",
        "run_observe → per_item + aggregate + trajectory",
        "final_submit selects completed attempt",
        BOUNDARY,
    ]
    summary["secrets_needed_later"] = [
        "TINKER_API_KEY (only if wiring real RSIBench train+eval chain)",
        "E2B_API_KEY (only if wiring Harbor-on-E2B official eval)",
        "optional DATA_AGENT_* / ANTHROPIC_* / CODEX_* for data-gen harness — out of scope here",
    ]
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"summary={summary_path}")
    print(f"profile_id={summary['profile_id']} n_tasks={summary['n_tasks']}")
    print(f"per_item={summary['per_item']} aggregate={summary['aggregate']}")
    print(f"selected_attempt={summary['selected_attempt']}")
    print(f"BOUNDARY={summary['BOUNDARY']}")
    print(BOUNDARY_NOTE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
