"""Agent-visible cycle persistence under ``<workspace>/.rsi/``.

Each completed InnerLoop cycle (Execute → Observe → Improve) can append a light
record to ``.rsi/cycles.jsonl`` and optionally refresh ``.rsi/last_cycle.json``.
This is *workplace* state the agent may inspect across rounds — not the host
ledger (``ledger.jsonl``), and never a place for host secrets or HEVAL results.

Principles
----------
* **Append-only JSONL** keeps history durable and easy to ``tail`` / replay.
* **Light summaries only**: execution status/error, check name/ok/exit, plan
  prompt/rationale — no env dumps, no credentials, no hidden evaluator output.
* **Deterministic consumers**: any planner (including deprecated
  ``legacy_improve.TemplatePlanImprover``) may call ``read_cycles`` /
  ``format_history_for_prompt`` without an LLM.
* **No circular imports**: this module depends only on stdlib + harness types;
  ``loop_exec`` imports it, never the reverse for ENGINE_CLASSES.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from rsiplat.runner.harness import HarnessTurnResult

CYCLES_REL = Path(".rsi") / "cycles.jsonl"
LAST_CYCLE_REL = Path(".rsi") / "last_cycle.json"

# Keep persisted prompts / errors bounded so the workplace file stays skim-able.
_PROMPT_MAX = 2000
_ERROR_MAX = 500
_SUMMARY_MAX = 500


@dataclass(frozen=True)
class CycleRecord:
    """One completed RSI cycle persisted for the agent workplace.

    Fields are intentionally small and JSON-friendly. ``heval_requested`` is
    always recorded as ``False`` on this path — hidden external eval never
    feeds workplace cycle history.
    """

    cycle: int
    ok: bool
    summary: str
    execution_status: str | None = None
    execution_error: str | None = None
    checks: tuple[Mapping[str, object], ...] = ()
    plan_prompt: str = ""
    plan_rationale: str = ""
    based_on_ok: bool | None = None
    heval_requested: bool = False
    ts: str = ""
    meta: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # asdict turns tuples into lists; fine for JSON.
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CycleRecord:
        checks_raw = data.get("checks") or ()
        checks: list[Mapping[str, object]] = []
        if isinstance(checks_raw, (list, tuple)):
            for c in checks_raw:
                if isinstance(c, Mapping):
                    checks.append(dict(c))
        meta_raw = data.get("meta") or {}
        meta = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}
        return cls(
            cycle=int(data.get("cycle", 0)),
            ok=bool(data.get("ok", False)),
            summary=str(data.get("summary") or "")[:_SUMMARY_MAX],
            execution_status=(
                None
                if data.get("execution_status") is None
                else str(data.get("execution_status"))
            ),
            execution_error=(
                None
                if data.get("execution_error") is None
                else str(data.get("execution_error"))[:_ERROR_MAX]
            ),
            checks=tuple(checks),
            plan_prompt=str(data.get("plan_prompt") or "")[:_PROMPT_MAX],
            plan_rationale=str(data.get("plan_rationale") or "")[:_SUMMARY_MAX],
            based_on_ok=(
                None
                if data.get("based_on_ok") is None
                else bool(data.get("based_on_ok"))
            ),
            heval_requested=bool(data.get("heval_requested", False)),
            ts=str(data.get("ts") or ""),
            meta=meta,
        )


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[: n - 3] + "..."


def _check_light(checks: Sequence[Any]) -> tuple[dict[str, object], ...]:
    out: list[dict[str, object]] = []
    for c in checks:
        name = getattr(c, "name", None)
        if name is None and isinstance(c, Mapping):
            name = c.get("name")
            ok = bool(c.get("ok", False))
            exit_code = c.get("exit_code")
            error = c.get("error")
        else:
            ok = bool(getattr(c, "ok", False))
            exit_code = getattr(c, "exit_code", None)
            error = getattr(c, "error", None)
        item: dict[str, object] = {
            "name": str(name or "check"),
            "ok": ok,
        }
        if exit_code is not None:
            item["exit_code"] = int(exit_code)
        if error:
            item["error"] = _truncate(str(error), _ERROR_MAX)
        out.append(item)
    return tuple(out)


def build_cycle_record(
    *,
    cycle: int,
    observation: Any,
    improvement: Any,
    execution: Any = None,
) -> CycleRecord:
    """Build a light ``CycleRecord`` from kernel cycle payloads.

    Accepts typed ``Observation`` / ``ImprovementPlan`` or plain stand-ins so
    legacy PassThrough / NextPlan paths still produce inspectable lines.
    """
    exec_obj = execution
    if exec_obj is None:
        exec_obj = getattr(observation, "execution", observation)

    exec_status: str | None = None
    exec_error: str | None = None
    if isinstance(exec_obj, HarnessTurnResult):
        exec_status = exec_obj.status
        if exec_obj.error:
            exec_error = _truncate(exec_obj.error, _ERROR_MAX)
    elif exec_obj is not None:
        exec_status = str(getattr(exec_obj, "status", "ok"))

    checks = ()
    summary = ""
    ok = True
    workspace_meta: Mapping[str, object] = {}
    if observation is not None:
        raw_checks = getattr(observation, "checks", ()) or ()
        checks = _check_light(raw_checks)
        summary = str(getattr(observation, "summary", "") or "")
        if hasattr(observation, "ok"):
            ok = bool(observation.ok)
        meta = getattr(observation, "meta", None)
        if isinstance(meta, Mapping):
            workspace_meta = meta

    if not summary and exec_status:
        summary = f"exec={exec_status}"

    plan_prompt = ""
    plan_rationale = ""
    based_on_ok: bool | None = None
    if improvement is not None:
        if isinstance(improvement, str):
            plan_prompt = improvement
        else:
            plan_prompt = str(getattr(improvement, "prompt", "") or "")
            if not plan_prompt and isinstance(improvement, Mapping):
                plan_prompt = str(improvement.get("prompt") or "")
            plan_rationale = str(getattr(improvement, "rationale", "") or "")
            based = getattr(improvement, "based_on_ok", None)
            if based is None and isinstance(improvement, Mapping):
                based = improvement.get("based_on_ok")
            based_on_ok = None if based is None else bool(based)

    heval = bool(workspace_meta.get("heval_requested", False)) if workspace_meta else False

    return CycleRecord(
        cycle=int(cycle),
        ok=ok,
        summary=_truncate(summary, _SUMMARY_MAX),
        execution_status=exec_status,
        execution_error=exec_error,
        checks=checks,
        plan_prompt=_truncate(plan_prompt, _PROMPT_MAX),
        plan_rationale=_truncate(plan_rationale, _SUMMARY_MAX),
        based_on_ok=based_on_ok,
        heval_requested=heval,
        ts=_now_ts(),
        meta={"check_source": workspace_meta.get("check_source")} if workspace_meta.get("check_source") else {},
    )


def cycles_path(workspace: Path | str) -> Path:
    return Path(workspace) / CYCLES_REL


def last_cycle_path(workspace: Path | str) -> Path:
    return Path(workspace) / LAST_CYCLE_REL


def append_cycle(
    workspace: Path | str,
    record: CycleRecord,
    *,
    write_last: bool = True,
) -> Path:
    """Append one cycle line to ``.rsi/cycles.jsonl``; optionally refresh last.

    Creates ``.rsi/`` if missing. Returns the JSONL path written.
    """
    root = Path(workspace)
    path = root / CYCLES_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if write_last:
        last = root / LAST_CYCLE_REL
        last.write_text(
            json.dumps(record.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return path


def read_cycles(
    workspace: Path | str,
    *,
    limit: int | None = None,
) -> list[CycleRecord]:
    """Read cycle records from ``<workspace>/.rsi/cycles.jsonl``.

    Returns oldest→newest. If ``limit`` is set, return only the last N records.
    Missing file → empty list. Malformed lines are skipped (best-effort read).
    """
    path = cycles_path(workspace)
    if not path.is_file():
        return []
    records: list[CycleRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        try:
            records.append(CycleRecord.from_dict(data))
        except (TypeError, ValueError, KeyError):
            continue
    if limit is not None and limit >= 0:
        return records[-limit:]
    return records


def format_history_for_prompt(
    records: Sequence[CycleRecord],
    *,
    max_cycles: int = 5,
) -> str:
    """Deterministic multi-line summary of recent cycles for the next prompt.

    Mentions prior pass/fail so the planner can refer to history without an LLM.
    """
    if not records:
        return ""
    recent = list(records)[-max_cycles:]
    lines = ["Recent cycles:"]
    for r in recent:
        verdict = "pass" if r.ok else "fail"
        bit = f"  #{r.cycle} {verdict}: {r.summary or '(no summary)'}"
        if r.execution_status and r.execution_status != "ok":
            bit += f" [exec={r.execution_status}]"
        if r.execution_error:
            bit += f" err={_truncate(r.execution_error, 120)}"
        failed = [c.get("name") for c in r.checks if not c.get("ok")]
        if failed:
            bit += f" failed_checks={','.join(str(n) for n in failed)}"
        lines.append(bit)
    return "\n".join(lines)


def persist_cycle(
    workspace: Path | str,
    *,
    cycle: int,
    observation: Any,
    improvement: Any,
    execution: Any = None,
    write_last: bool = True,
) -> CycleRecord:
    """Build + append a cycle record; convenience for ``KernelCycleImprover``."""
    record = build_cycle_record(
        cycle=cycle,
        observation=observation,
        improvement=improvement,
        execution=execution,
    )
    append_cycle(workspace, record, write_last=write_last)
    return record


__all__ = [
    "CYCLES_REL",
    "LAST_CYCLE_REL",
    "CycleRecord",
    "append_cycle",
    "build_cycle_record",
    "cycles_path",
    "format_history_for_prompt",
    "last_cycle_path",
    "persist_cycle",
    "read_cycles",
]
