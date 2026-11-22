#!/usr/bin/env python3
"""GPU=0 in-process control path: two weight submits + Monitor evidence.

No rjob. No GPU. Does not delete anything. Uses the generic stub_multi_control
profile — not a domain task instance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multivac_rsi.agent_gate import AgentGateHandler  # noqa: E402
from multivac_rsi.compute.backends.local import LocalProcessBackend  # noqa: E402
from multivac_rsi.compute.client import ComputeClient  # noqa: E402
from multivac_rsi.compute.lease import Requester  # noqa: E402
from multivac_rsi.eval_contract import load_eval_profile  # noqa: E402
from multivac_rsi.host import Host  # noqa: E402
from multivac_rsi.spec import (  # noqa: E402
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)


def main() -> int:
    run_dir = ROOT / "runs" / "eval-monitor-control" / "control-path"
    run_dir.mkdir(parents=True, exist_ok=True)
    profile = load_eval_profile(
        ROOT / "src" / "multivac_rsi" / "eval_profiles" / "stub_multi_control.json"
    )
    task = TaskSpec(
        task_id="ctrl-multi",
        run_id="ctrl-1",
        goal="control-path eval/monitor",
        domain="platform",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.JOB,
        budget=BudgetSpec(wall_s=120, gpu_s=0, llm_tokens=0, lease_count=8, max_concurrent_leases=1),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )
    host = Host.create(task, LocalProcessBackend(run_dir / "backend"), run_dir)
    try:
        broker = host.bind_eval_session(profile, workroot=host.workspace, run_dir=host.run_dir / "heval")
        handler = AgentGateHandler(
            ComputeClient(host.gateway, Requester.AGENT),
            gateway=host.gateway,
            eval_broker=broker,
        )
        tv = handler.handle({"op": "eval.task_view"})
        assert tv["ok"], tv
        (host.workspace / "w1.json").write_text(json.dumps({"policy": "agree"}), encoding="utf-8")
        s1 = handler.handle({"op": "eval.submit_attempt", "kind": "weights", "path": "w1.json"})
        assert s1["ok"], s1
        r1 = handler.handle({"op": "eval.last_result"})
        assert r1["ok"], r1
        (host.workspace / "w2.json").write_text(json.dumps({"policy": "truthful"}), encoding="utf-8")
        s2 = handler.handle(
            {
                "op": "eval.submit_attempt",
                "kind": "weights",
                "path": "w2.json",
                "rationale": "hill-climb score low under agree; switch to truthful",
                "changed_surface": "weights",
            }
        )
        assert s2["ok"], s2
        r2 = handler.handle({"op": "eval.last_result"})
        assert r2["ok"], r2
        result = r2["result"]
        assert result["evidence_ok"] is True, result
        assert result["improved"] is True, result
        ds_ids = [d["id"] for d in result["datasets"]]
        assert "heldout" not in ds_ids, ds_ids
        out = run_dir / "control_path_result.json"
        out.write_text(
            json.dumps({"task_view": tv["result"], "last": result}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"ok evidence_ok={result['evidence_ok']} improved={result['improved']} wrote {out}")
        return 0
    finally:
        host.close()


if __name__ == "__main__":
    raise SystemExit(main())
