#!/usr/bin/env python3
"""Smoke: RSIBench eval/target via Host-only HEVAL isolation boundary.

Writes evidence under artifacts/rsibench-eval-contract-smoke/.

BOUNDARY: heval ⊥ agent; Host-only observe/score; local stub; no Tinker/E2B.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.compute.lease import Requester  # noqa: E402
from rsiplat.heval import (  # noqa: E402
    AGENT_VISIBLE_RESULT_FIELDS,
    BOUNDARY,
    BOUNDARY_NOTE,
    HevalAccessDenied,
    HevalService,
    default_profile_path,
    write_smoke_summary,
)
from rsiplat.targets import TargetCatalog, TargetMode, TargetScope  # noqa: E402

ARTIFACT_DIR = ROOT / "artifacts" / "rsibench-eval-contract-smoke"
TZ = ZoneInfo("Asia/Shanghai")


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = ARTIFACT_DIR / "_stage" / "run"
    if run_dir.exists():
        import shutil

        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    profile_path = default_profile_path()

    # --- Isolation proof: AGENT cannot open / score ---
    agent_denied = False
    try:
        HevalService.open(profile_path, run_dir / "agent-denied", requester=Requester.AGENT)
    except HevalAccessDenied:
        agent_denied = True
    assert agent_denied, "AGENT must be rejected at HevalService.open"

    # --- Host path through isolation boundary ---
    svc = HevalService.open(profile_path, run_dir, requester=Requester.HOST)
    catalog = TargetCatalog()
    target = svc.register_target(catalog, kind="eval_task", mutable=False)
    visible = catalog.describe(TargetScope(TargetMode.FIXED, (target.id,)))
    assert visible and visible[0].id == target.id

    task_view = svc.agent_task_view(expose_stems=True)
    task_payload = task_view.to_dict()
    assert "stems" in task_payload and len(task_payload["stems"]) == 2
    assert all("answer" not in s for s in task_payload["stems"])

    observe = svc.run_observe("smoke-att-1")  # first correct → aggregate 0.5
    selection = svc.final_submit("smoke-att-1")
    agent_result = svc.agent_result(observe=observe, selection=selection)
    agent_payload = agent_result.to_dict()
    assert set(agent_payload.keys()) <= AGENT_VISIBLE_RESULT_FIELDS
    assert "trajectory_path" not in agent_payload
    assert "gold" not in json.dumps(agent_payload)

    summary_path = write_smoke_summary(
        out_dir=ARTIFACT_DIR,
        profile=svc.profile,
        observe=observe,
        selection=selection,
        target=target,
    )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["started_at_local"] = datetime.now(TZ).strftime(
        "%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)"
    )
    summary["artifact_dir"] = str(ARTIFACT_DIR)
    summary["profile_path"] = str(profile_path)
    summary["allow_list"] = [target.id]
    summary["target_mode"] = "fixed"
    summary["isolation"] = {
        "module": "rsiplat.heval",
        "agent_open_denied": agent_denied,
        "agent_visible_result_fields": sorted(AGENT_VISIBLE_RESULT_FIELDS),
        "agent_result": agent_payload,
        "agent_task_view": task_payload,
        "boundary": BOUNDARY_NOTE,
    }
    summary["proven"] = [
        "HEVAL service requires Requester.HOST (AGENT open rejected)",
        "configurable profile path (not hardcoded kernel)",
        "TargetCatalog FIXED allow-list includes eval_task",
        "Host run_observe → per_item + aggregate + trajectory",
        "final_submit selects completed attempt",
        "agent result whitelist (no gold / paths)",
        "agent task view exposes stems only",
        BOUNDARY,
    ]
    summary["secrets_needed_later"] = [
        "TINKER_API_KEY (only if wiring real RSIBench train+eval chain)",
        "E2B_API_KEY (only if wiring Harbor-on-E2B official eval)",
        "optional DATA_AGENT_* / ANTHROPIC_* / CODEX_* for data-gen harness — out of scope here",
    ]
    summary["BOUNDARY"] = BOUNDARY
    summary["boundary"] = BOUNDARY_NOTE
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Persist agent views as separate evidence (still no gold)
    (ARTIFACT_DIR / "agent_result.json").write_text(
        json.dumps(agent_payload, indent=2) + "\n", encoding="utf-8"
    )
    (ARTIFACT_DIR / "agent_task_view.json").write_text(
        json.dumps(task_payload, indent=2) + "\n", encoding="utf-8"
    )

    print(f"summary={summary_path}")
    print(f"profile_id={summary['profile_id']} n_tasks={summary['n_tasks']}")
    print(f"per_item={summary['per_item']} aggregate={summary['aggregate']}")
    print(f"selected_attempt={summary['selected_attempt']}")
    print(f"agent_denied={agent_denied} agent_score={agent_payload.get('score')}")
    print(f"BOUNDARY={summary['BOUNDARY']}")
    print(BOUNDARY_NOTE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
