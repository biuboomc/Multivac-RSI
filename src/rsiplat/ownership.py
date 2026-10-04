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


@dataclass(frozen=True)
class OwnershipVerdict:
    agent_owned: bool
    technical_evidence: bool
    harness_trajectory: bool
    agent_gate_submit: bool
    monitor_evidence: bool
    evaluator_receipt: bool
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
    harness_ok = bool(harness)
    gate_submit = False
    for path in gate:
        for row in _json_rows(path):
            op = str(row.get("op") or row.get("event") or "").lower()
            requester = str(row.get("requester") or row.get("initiated_from") or "").lower()
            if requester in {"agent", "model", "agent-via-gate", "model-via-rsiplat-cli"} and (
                "submit" in op or "eval" in op and ("attempt" in op or "last" in op)
            ):
                gate_submit = True
                break
    monitor_ok = False
    for path in monitor:
        for row in _json_rows(path):
            event = str(row.get("event") or "").lower()
            if event in {"submit", "evidence", "last_result"} and (
                row.get("evidence_ok") is True or event == "submit"
            ):
                monitor_ok = True
                break
    receipt_ok = bool(receipts)
    if configured_ownership != "agent_owned":
        issues.append(f"configured ownership is {configured_ownership!r}")
    if not technical_evidence:
        issues.append("technical evaluator evidence is not marked complete")
    if not harness_ok:
        issues.append("missing worker-resident harness trajectory")
    if not gate_submit:
        issues.append("missing AgentGate submit evidence")
    if not monitor_ok:
        issues.append("missing Monitor submit/evidence projection")
    if not receipt_ok:
        issues.append("missing evaluator receipt")
    return OwnershipVerdict(
        agent_owned=(configured_ownership == "agent_owned" and technical_evidence and
                     harness_ok and gate_submit and monitor_ok and receipt_ok),
        technical_evidence=technical_evidence,
        harness_trajectory=harness_ok,
        agent_gate_submit=gate_submit,
        monitor_evidence=monitor_ok,
        evaluator_receipt=receipt_ok,
        issues=tuple(issues),
        evidence_paths={
            "harness": tuple(str(p.relative_to(base)) for p in harness),
            "gate": tuple(str(p.relative_to(base)) for p in gate),
            "monitor": tuple(str(p.relative_to(base)) for p in monitor),
            "receipts": tuple(str(p.relative_to(base)) for p in receipts),
        },
    )


__all__ = ["OwnershipVerdict", "audit_agent_owned_run"]
