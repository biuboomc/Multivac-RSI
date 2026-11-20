"""Verification-side Agent ownership audit.

Technical evaluator closure and Agent-owned closure are separate claims.  This
module checks the evidence shape for the latter without executing a task or
trusting a score narrative.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from multivac_rsi.monitor import improvement_ok
from multivac_rsi import legacy_identifiers


@dataclass(frozen=True)
class OwnershipVerdict:
    agent_owned: bool
    technical_evidence: bool
    harness_trajectory: bool
    agent_gate_submit: bool
    monitor_evidence: bool
    evaluator_receipt: bool
    candidate_workspace_change: bool
    multi_turn_session: bool
    feedback_driven: bool
    issues: tuple[str, ...] = ()
    evidence_paths: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.agent_owned

    def to_dict(self) -> dict[str, object]:
        return {
            "agent_owned": self.agent_owned,
            "technical_evidence": self.technical_evidence,
            "harness_trajectory": self.harness_trajectory,
            "agent_gate_submit": self.agent_gate_submit,
            "monitor_evidence": self.monitor_evidence,
            "evaluator_receipt": self.evaluator_receipt,
            "candidate_workspace_change": self.candidate_workspace_change,
            "multi_turn_session": self.multi_turn_session,
            "feedback_driven": self.feedback_driven,
            "issues": list(self.issues),
            "evidence_paths": {k: list(v) for k, v in self.evidence_paths.items()},
        }


def _json_rows(path: Path) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return rows
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping):
            rows.append(value)
    return rows


def _files(root: Path, names: Iterable[str]) -> tuple[Path, ...]:
    wanted = set(names)
    found: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.name in wanted:
            found.append(path)
    return tuple(sorted(found))


def _event(row: Mapping[str, Any]) -> str:
    return str(row.get("event") or row.get("op") or row.get("type") or "").strip().lower()


def _agent_request(row: Mapping[str, Any]) -> bool:
    requester = str(row.get("requester") or row.get("initiated_from") or "").strip().lower()
    # Older gate journals predate the explicit requester field. Keep them
    # auditable when they contain a model-origin marker, while new journals
    # always write requester=agent.
    return legacy_identifiers.current(requester) in {"agent", "model", "agent-via-gate", "model-via-multivac-rsi-cli",
                                                     "model-via-gate"}


def _multi_turn(rows: list[Mapping[str, Any]]) -> bool:
    sessions: dict[str, int] = {}
    for row in rows:
        name = _event(row)
        if name not in {"turn", "harness_turn", "run_turn", "assistant_turn"}:
            continue
        session = str(row.get("session_id") or row.get("session") or "").strip()
        if not session:
            # A trajectory without a session id is only accepted when it
            # explicitly numbers turns; unrelated files must not be merged.
            session = "__explicit__" if any(
                row.get(key) is not None for key in ("turn", "turn_id", "session_turn")
            ) else ""
        if session:
            sessions[session] = sessions.get(session, 0) + 1
    return any(count >= 2 for count in sessions.values())


def _candidate_change(rows: list[Mapping[str, Any]], gate_rows: list[Mapping[str, Any]]) -> bool:
    change_events = {"modify", "workspace_change", "candidate_change", "candidate_modified", "patch"}
    if any(_event(row) in change_events and (_agent_request(row) or "requester" not in row)
           for row in rows):
        return True
    for row in gate_rows:
        if not _agent_request(row) and "requester" in row:
            continue
        name = _event(row)
        if name in {"lease.put", "lease.exec", "lease.connect"}:
            if row.get("changed_surface") or (
                name == "lease.put" and row.get("path")
            ):
                return True
    return False


def _feedback_driven(gate_rows: list[Mapping[str, Any]], monitor_rows: list[Mapping[str, Any]]) -> bool:
    submits = 0
    feedback_seen = False
    for row in gate_rows:
        name = _event(row)
        if name in {"eval.last_result", "last_result", "feedback", "feedback_read"}:
            if not _agent_request(row) or row.get("ok", True) is False:
                continue
            feedback_seen = True
        if name in {"eval.submit_attempt", "submit"} and _agent_request(row) and row.get("ok", True) is not False:
            if feedback_seen and submits >= 1:
                return True
            submits += 1
    return False


def _valid_receipt(path: Path) -> bool:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, json.JSONDecodeError):
        return False
    if not isinstance(raw, Mapping):
        return False
    metrics = raw.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        return False
    fingerprint = raw.get("evaluator_fingerprint") or raw.get("model_fingerprint") or raw.get("fingerprint")
    return bool(str(fingerprint or "").strip())


def audit_agent_owned_run(
    root: str | Path,
    *,
    configured_ownership: str = "agent_owned",
    technical_evidence: bool = True,
) -> OwnershipVerdict:
    """Audit a run directory; never runs commands or opens evaluator data."""
    base = Path(root)
    issues: list[str] = []
    harness = _files(base, (
        ".rsi-harness", "harness_trajectory.json", "harness_trajectory.jsonl",
        "harness_session.json", "harness_session.jsonl", "session_log.jsonl",
    ))
    gate = _files(base, ("gate_audit.jsonl",))
    monitor = _files(base, ("monitor_trajectory.jsonl",))
    receipts = tuple(
        p for p in base.rglob("*")
        if p.is_file() and (p.name in {"receipt.json", "evaluator_receipt.json", "official_receipt.json"}
                            or "receipt" in p.name.lower())
    )
    harness_rows = [row for path in harness for row in _json_rows(path)]
    gate_rows = [row for path in gate for row in _json_rows(path)]
    monitor_rows = [row for path in monitor for row in _json_rows(path)]
    harness_ok = bool(harness)
    multi_turn_ok = _multi_turn(harness_rows)
    gate_submit = False
    for row in gate_rows:
        op = _event(row)
        if _agent_request(row) and ("submit" in op or "eval" in op and ("attempt" in op or "last" in op)):
            gate_submit = True
            break
    monitor_ok = False
    for row in monitor_rows:
        event = _event(row)
        if event in {"submit", "evidence", "last_result"} and (
            improvement_ok(row) is True or event == "submit"
        ):
            monitor_ok = True
            break
    receipt_ok = any(_valid_receipt(path) for path in receipts)
    candidate_change_ok = _candidate_change(harness_rows, gate_rows)
    feedback_ok = _feedback_driven(gate_rows, monitor_rows)
    if configured_ownership != "agent_owned":
        issues.append(f"configured ownership is {configured_ownership!r}")
    if not technical_evidence:
        issues.append("technical evaluator evidence is not marked complete")
    if not harness_ok:
        issues.append("missing worker-resident harness trajectory")
    if not multi_turn_ok:
        issues.append("missing multi-turn AgentHarness session evidence")
    if not gate_submit:
        issues.append("missing AgentGate submit evidence")
    if not candidate_change_ok:
        issues.append("missing Agent workspace candidate-change evidence")
    if not feedback_ok:
        issues.append("missing feedback-read before a later Agent submission")
    if not monitor_ok:
        issues.append("missing Monitor submit/evidence projection")
    if not receipt_ok:
        issues.append("missing evaluator receipt")
    return OwnershipVerdict(
        agent_owned=(configured_ownership == "agent_owned" and technical_evidence and
                     harness_ok and multi_turn_ok and gate_submit and candidate_change_ok and
                     feedback_ok and monitor_ok and receipt_ok),
        technical_evidence=technical_evidence,
        harness_trajectory=harness_ok,
        agent_gate_submit=gate_submit,
        monitor_evidence=monitor_ok,
        evaluator_receipt=receipt_ok,
        candidate_workspace_change=candidate_change_ok,
        multi_turn_session=multi_turn_ok,
        feedback_driven=feedback_ok,
        issues=tuple(issues),
        evidence_paths={
            "harness": tuple(str(p.relative_to(base)) for p in harness),
            "gate": tuple(str(p.relative_to(base)) for p in gate),
            "monitor": tuple(str(p.relative_to(base)) for p in monitor),
            "receipts": tuple(str(p.relative_to(base)) for p in receipts),
        },
    )


__all__ = ["OwnershipVerdict", "audit_agent_owned_run"]
