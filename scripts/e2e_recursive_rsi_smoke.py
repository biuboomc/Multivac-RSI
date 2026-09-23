#!/usr/bin/env python3
"""E2E smoke: one-layer recursive RSI (RSI wrapping RSI) via RecursiveSubject.

Proves (box-local, HarnessExecutor stub main path):
1. L0 = KernelCycleImprover(executor=HarnessExecutor("stub"))
2. L1 Execute = RecursiveSubject(l0) driving N child steps
3. Same kernel shape: KernelCycleImprover(executor=subject) + InnerLoop
4. Child .rsi/cycles.jsonl observation channel used; L1 writes improve trace
5. Honest boundaries: depth=1 wrap+execute proven; cross-layer process mutation,
   multi-level, live CLI, real rjob — NOT proven

Invoked by scripts/e2e-recursive-rsi-smoke.sh.
No copy/mount/GPU>1/hold; no real rjob / control-host.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.loop import InnerLoop
from rsiplat.recursive import ChildCycleReport, RecursiveSubject
from rsiplat.runner import (
    ConnectCliExecutor,
    HarnessExecutor,
    ImprovementPlan,
    KernelCycleImprover,
    Observation,
    build_executor,
)
from rsiplat.runner.legacy_improve import TemplatePlanImprover
from rsiplat.runner.cycle_history import read_cycles
from rsiplat.runner.loop_exec import EXECUTE_MODE_ENV, resolve_execute_mode
from rsiplat.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)

ARTIFACT_DIR = ROOT / "artifacts" / "recursive-rsi-smoke"
TZ = ZoneInfo("Asia/Shanghai")
CHILD_CYCLES = 2
L1_MAX_STEPS = 1
MAX_DEPTH = 2
LEVEL = 1


def _now_local() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z %Z") + " (Asia/Shanghai)"


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _make_host(run_root: Path) -> Host:
    task = TaskSpec(
        task_id="recursive-rsi-smoke",
        run_id=f"rec-{uuid.uuid4().hex[:8]}",
        goal="prove one-layer RecursiveSubject over HarnessExecutor stub",
        domain="smoke",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(
            wall_s=600,
            gpu_s=10_000,
            llm_tokens=100_000,
            lease_count=100,
            max_concurrent_leases=4,
        ),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )
    return Host.create(task, LocalProcessBackend(run_root / "units"), run_root / "run")


class ChildCyclesObserver:
    """L1 observe: use RecursiveSubject.read_child_cycles channel (optional platform API)."""

    def __init__(self, subject: RecursiveSubject) -> None:
        self.subject = subject
        self.last_child_summaries: list[dict[str, Any]] = []

    def test_observe(self, ctx, execution: Any) -> Observation:
        records = self.subject.read_child_cycles(ctx)
        self.last_child_summaries = [
            {
                "cycle": r.cycle,
                "ok": r.ok,
                "summary": r.summary,
                "execution_status": r.execution_status,
                "heval_requested": r.heval_requested,
            }
            for r in records
        ]
        ok = True
        stop_reason = None
        child_steps = 0
        cycles_observed = len(records)
        if isinstance(execution, ChildCycleReport):
            ok = bool(execution.ok)
            stop_reason = execution.stop_reason
            child_steps = execution.child_steps
            cycles_observed = max(cycles_observed, int(execution.cycles_observed))
        summary = (
            f"l1_observe child_steps={child_steps} stop={stop_reason} "
            f"cycles_channel={len(records)} report_cycles_observed={cycles_observed}"
        )
        return Observation(
            execution=execution,
            checks=(),
            summary=summary,
            ok=ok,
            workspace=str(getattr(ctx, "workspace", "") or ""),
            meta={
                "heval_requested": False,
                "observer": "ChildCyclesObserver",
                "child_cycles_channel_count": len(records),
                "child_cycle_summaries": self.last_child_summaries,
                "stop_reason": stop_reason,
                "child_steps": child_steps,
            },
        )


class MetaObserveImprover:
    """L1 improve: deterministic plan + writable improve trace (NOT claiming process rewrite)."""

    def __init__(self, subject: RecursiveSubject, trace_path: Path) -> None:
        self.subject = subject
        self.trace_path = trace_path
        self.fallback = TemplatePlanImprover(use_history=True, history_limit=5)
        self.last_trace: dict[str, Any] | None = None

    def reflect_improve(self, ctx, observation: Any) -> ImprovementPlan:
        base = self.fallback.reflect_improve(ctx, observation)
        child_meta = {}
        if isinstance(observation, Observation):
            child_meta = dict(observation.meta or {})
        summaries = child_meta.get("child_cycle_summaries") or []
        n = len(summaries)
        prompt = (
            f"[L1 meta] Observed {n} child cycle(s) via read_child_cycles; "
            f"child_steps={child_meta.get('child_steps')}; "
            f"stop={child_meta.get('stop_reason')}.\n"
            f"Base next plan:\n{base.prompt}"
        )
        plan = ImprovementPlan(
            prompt=prompt,
            rationale=f"l1_meta_observe n_child_cycles={n}; {base.rationale}",
            based_on_ok=base.based_on_ok,
            meta={
                "planner": "meta-observe",
                "heval_requested": False,
                "level": self.subject.level,
                "child_cycles_seen": n,
                "proven_claim": "observe+trace",
                "not_claimed": "cross-layer process/config rewrite of L0 improver",
            },
        )
        self.last_trace = {
            "level": self.subject.level,
            "target_id": self.subject.target_id,
            "child_cycles_seen": n,
            "child_cycle_summaries": summaries,
            "plan_rationale": plan.rationale,
            "plan_prompt_head": plan.prompt[:500],
            "honest_boundary": (
                "一层包装+执行+观察通道+improve 痕迹已证；"
                "跨层改 L0 流程/配置未证（本 improver 只写 meta trace，不改 child Improver）"
            ),
        }
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.write_text(
            json.dumps(self.last_trace, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return plan


def _assert_harness_main_path(ex: Any) -> None:
    assert isinstance(ex, HarnessExecutor), type(ex)
    assert not isinstance(ex, ConnectCliExecutor)
    assert type(ex).__name__ == "HarnessExecutor"
    assert ex.engine_id == "stub"
    assert resolve_execute_mode() == "harness"


def run_smoke(out: Path) -> dict:
    os.environ.pop(EXECUTE_MODE_ENV, None)
    os.environ.pop("RSI_HARNESS_IN_WORK", None)
    os.environ.pop("RSI_HARNESS_SURFACE_ONLY", None)
    os.environ["RSI_HARNESS"] = "stub"
    os.environ.pop("RSI_STUB_COMPUTE_SMOKE", None)

    stage = out / "_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # Sanity: product builder yields HarnessExecutor
    built = build_executor("stub")
    _assert_harness_main_path(built)
    built.stop()

    host = _make_host(stage)
    workspace = Path(host.workspace)
    cycles_file = workspace / ".rsi" / "cycles.jsonl"

    l0_executor = HarnessExecutor("stub")
    _assert_harness_main_path(l0_executor)
    l0 = KernelCycleImprover(executor=l0_executor)

    subject = RecursiveSubject(
        l0,
        level=LEVEL,
        max_depth=MAX_DEPTH,
        child_cycles=CHILD_CYCLES,
        target_id="rsi-l1",
        child_workspace=workspace,
    )
    catalog = getattr(host, "targets", None) or getattr(
        getattr(host, "compatibility", None), "targets", None
    )
    # Best-effort register if catalog present; not required for execute path
    try:
        from rsiplat.targets import TargetCatalog

        if isinstance(catalog, TargetCatalog):
            subject.register(catalog)
    except Exception:
        pass

    observer = ChildCyclesObserver(subject)
    trace_path = workspace / ".rsi" / "l1_meta_improve.json"
    improver = MetaObserveImprover(subject, trace_path)
    l1 = KernelCycleImprover(
        executor=subject,
        tester=observer,
        improver=improver,
        seed_from_workplace=False,
        initial_plan=ImprovementPlan(
            prompt="L1: run child RSI cycles then meta-observe",
            rationale="recursive-rsi-smoke seed",
            based_on_ok=None,
            meta={"planner": "smoke-seed", "heval_requested": False},
        ),
    )

    rep = InnerLoop(host, l1, max_steps=L1_MAX_STEPS).run()
    assert rep.errors == 0, rep
    assert rep.steps == L1_MAX_STEPS
    assert subject.last is not None
    assert isinstance(l1.last.execution, ChildCycleReport)
    assert subject.last.child_steps == CHILD_CYCLES
    assert subject.last.stop_reason == "max_cycles"
    assert subject.last.heval_requested is False
    assert subject.last.cycles_observed >= CHILD_CYCLES
    assert l0.last is not None
    assert l0.last.execution.status == "ok"
    assert isinstance(l0.executor, HarnessExecutor)

    assert cycles_file.is_file(), f"missing {cycles_file}"
    all_cycles = read_cycles(workspace)
    # L0 persists CHILD_CYCLES lines; L1 persists L1_MAX_STEPS lines → shared file
    assert len(all_cycles) >= CHILD_CYCLES + L1_MAX_STEPS, len(all_cycles)
    assert observer.last_child_summaries, "L1 observer must have used cycles channel"
    assert trace_path.is_file(), "L1 improve trace missing"
    assert improver.last_trace is not None
    assert improver.last_trace["child_cycles_seen"] >= CHILD_CYCLES

    # Copy durable evidence into artifact dir
    evidence = out / "workspace-evidence"
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    shutil.copy2(cycles_file, evidence / "cycles.jsonl")
    last_cycle = workspace / ".rsi" / "last_cycle.json"
    if last_cycle.is_file():
        shutil.copy2(last_cycle, evidence / "last_cycle.json")
    shutil.copy2(trace_path, evidence / "l1_meta_improve.json")

    # Ledger notes for recursive_execute (if host ledger present)
    recursive_notes = []
    try:
        from rsiplat.budget import LedgerKind

        recursive_notes = [
            {"note": e.note, "data": dict(e.data)}
            for e in host.ledger.of_kind(LedgerKind.NOTE)
            if e.note == "recursive_execute"
        ]
    except Exception:
        recursive_notes = []

    l1_exec = l1.last.execution
    summary = {
        "started_at_local": _now_local(),
        "tz_note": "box clock = Asia/Shanghai (UTC+8)",
        "artifact_dir": str(out),
        "layers": LEVEL,
        "max_depth_cap": MAX_DEPTH,
        "path": {
            "product_execute": "HarnessExecutor",
            "l0": "KernelCycleImprover(executor=HarnessExecutor('stub'))",
            "l1_executor": "RecursiveSubject",
            "l1_improver": "KernelCycleImprover(executor=RecursiveSubject)",
            "loop": "InnerLoop",
            "forbidden": [
                "ConnectCliExecutor as product main",
                "legacy-prompt / Host prompt-feed as main",
            ],
        },
        "engines": {
            "l0": "stub",
            "l1_execute": "RecursiveSubject → child KernelCycleImprover",
            "live_cli": False,
            "real_rjob": False,
        },
        "run": {
            "l1_max_steps": L1_MAX_STEPS,
            "child_cycles_budget": CHILD_CYCLES,
            "inner_loop_steps": rep.steps,
            "inner_loop_errors": rep.errors,
            "inner_loop_stop_reason": rep.stop_reason,
            "subject_last": {
                "level": l1_exec.level,
                "child_steps": l1_exec.child_steps,
                "child_continued": l1_exec.child_continued,
                "stop_reason": l1_exec.stop_reason,
                "heval_requested": l1_exec.heval_requested,
                "cycles_observed": l1_exec.cycles_observed,
                "ok": l1_exec.ok,
                "meta": dict(l1_exec.meta),
            },
            "l0_last_status": l0.last.execution.status,
            "l0_executor_path": "HarnessExecutor/stub",
            "execute_mode": resolve_execute_mode(),
        },
        "cycles": {
            "workspace_cycles_jsonl": str(cycles_file),
            "artifact_copy": str(evidence / "cycles.jsonl"),
            "total_records": len(all_cycles),
            "expected_min": CHILD_CYCLES + L1_MAX_STEPS,
            "records": [
                {
                    "cycle": r.cycle,
                    "ok": r.ok,
                    "summary": r.summary,
                    "execution_status": r.execution_status,
                    "heval_requested": r.heval_requested,
                    "plan_rationale": r.plan_rationale,
                }
                for r in all_cycles
            ],
            "observation_channel": "RecursiveSubject.read_child_cycles → .rsi/cycles.jsonl",
            "l1_improve_trace": str(evidence / "l1_meta_improve.json"),
        },
        "ledger_recursive_execute": recursive_notes,
        "proven": [
            "至少一层：L1 RecursiveSubject.Execute 驱动 L0 KernelCycleImprover(HarnessExecutor stub) child steps",
            f"上层 cycle 包下层：1× L1 step → {CHILD_CYCLES}× L0 child steps",
            "主路径语义：L0 使用 HarnessExecutor(stub)；L1 executor=RecursiveSubject 为合法内核形状",
            "可复现证据：.rsi/cycles.jsonl + l1_meta_improve.json（观察通道已用）",
            "heval_requested=false on recursive path",
        ],
        "unproven": [
            "跨层改流程/配置（改 L0 Improver 参数、checks、engine 切换等）— 仅 meta observe+trace",
            "多层（level≥2 真跑通）",
            "live CLI（codex/opencode/dsh/pi binary turn）",
            "真 rjob / control-host / GPU>1 / 挂载 / hold",
            "原生 skill 消费加码",
        ],
        "conclusion_zh": (
            "已证：一层「RSI 改 RSI」包装+执行 — L1 KernelCycleImprover(executor=RecursiveSubject) "
            "驱动 L0 KernelCycleImprover(HarnessExecutor stub) 完成 child steps，并经由 "
            "read_child_cycles 观察 .rsi/cycles.jsonl、写出 L1 improve 痕迹。"
            "未证：跨层真正改写下层流程、多层递归、非 stub 引擎与真 rjob。"
        ),
    }

    l1.stop()
    host.close()
    return summary


def _write_summary_md(out: Path, summary: dict) -> None:
    proven = "\n".join(f"- {p}" for p in summary["proven"])
    unproven = "\n".join(f"- {u}" for u in summary["unproven"])
    md = f"""# Recursive RSI smoke（一层 RSI→RSI）

- started: {summary["started_at_local"]}
- layers: **{summary["layers"]}** (max_depth cap={summary["max_depth_cap"]})
- path: L0=`{summary["path"]["l0"]}` → L1 executor=`RecursiveSubject` → `{summary["path"]["l1_improver"]}`
- engines: L0 **stub** via **HarnessExecutor**; no live CLI / real rjob

## Proven
{proven}

## Unproven / boundaries
{unproven}

## Cycles pointer
- workspace copy: `workspace-evidence/cycles.jsonl` ({summary["cycles"]["total_records"]} records)
- L1 improve trace: `workspace-evidence/l1_meta_improve.json`
- observation channel: `{summary["cycles"]["observation_channel"]}`

## Reproduce
```bash
bash scripts/e2e-recursive-rsi-smoke.sh
```

Artifacts: `artifacts/recursive-rsi-smoke/`
"""
    (out / "SUMMARY.md").write_text(md, encoding="utf-8")


def main() -> int:
    out = ARTIFACT_DIR
    out.mkdir(parents=True, exist_ok=True)
    summary = run_smoke(out)
    _write_json(out / "summary.json", summary)
    _write_summary_md(out, summary)
    print(json.dumps({"ok": True, "artifact_dir": str(out), "layers": summary["layers"]}, ensure_ascii=False))
    print(summary["conclusion_zh"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
