"""Inner verifier ([15]): agent-defined, host-executed.

The agent decides *what* counts as success (A item) by registering verifier
code + optional item set. The host snapshots it (content-addressed), runs it
in an ENV/INFER lease it controls, and returns per-item scores. The agent
never runs the verifier in its own container, so the score it archives is
the score the host saw, and the verifier hash is available to the
contamination gate ([17]) and the judge ([18]).

Verifier contract (inside the lease):

    python {code} --candidate {candidate} [--items {items}] --out {out}

and ``{out}`` must be JSON: ``{"items": {"<item_id>": <float>, ...}}`` or a
flat ``{"<item_id>": <float>}``. Aggregate = mean of item scores.
"""

from __future__ import annotations

import json
import statistics
import uuid
from dataclasses import dataclass, field
from typing import Mapping

from multivac_rsi._util import subst_argv
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.budget import Ledger, LedgerKind
from multivac_rsi.candidate import ArtifactRef, Candidate
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import ExecResult, LeaseSpec, Role
from multivac_rsi.spec import TaskSpec


DEFAULT_ENTRY: tuple[str, ...] = ("python", "{code}", "--candidate", "{candidate}", "--out", "{out}")


@dataclass(frozen=True)
class VerifierRef:
    id: str
    code: ArtifactRef
    entry: tuple[str, ...]
    items: ArtifactRef | None
    gpu: int
    image: str
    timeout_s: int

    @property
    def fingerprint(self) -> str:
        return self.code.sha256[:16] + ("+" + self.items.sha256[:8] if self.items else "")


@dataclass(frozen=True)
class VerifyResult:
    verifier_id: str
    candidate_id: str
    per_item: Mapping[str, float]
    aggregate: float | None
    exec: ExecResult
    error: str | None = None
    extra: Mapping[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


class VerifyService:
    def __init__(self, compute: ComputeClient, artifacts: ArtifactStore, task: TaskSpec, ledger: Ledger):
        self._compute = compute
        self._artifacts = artifacts
        self._task = task
        self._ledger = ledger
        self._registry: dict[str, VerifierRef] = {}

    def register(self, code: ArtifactRef, *, entry: tuple[str, ...] | None = None, items: ArtifactRef | None = None,
                 gpu: int = 0, image: str | None = None, timeout_s: int = 600) -> VerifierRef:
        entry = tuple(entry) if entry else DEFAULT_ENTRY
        if items is not None and "{items}" not in entry:
            entry = entry + ("--items", "{items}")
        ref = VerifierRef(id="ver-" + uuid.uuid4().hex[:10], code=code, entry=entry, items=items, gpu=gpu,
                          image=image or self._task.default_image, timeout_s=timeout_s)
        self._registry[ref.id] = ref
        self._ledger.record(LedgerKind.VERIFY, ref=ref.id, charged=False, note="register",
                            data={"fingerprint": ref.fingerprint, "entry": list(entry)})
        return ref

    def get(self, verifier_id: str) -> VerifierRef:
        return self._registry[verifier_id]

    def run(self, verifier: VerifierRef | str, candidate: Candidate) -> VerifyResult:
        v = verifier if isinstance(verifier, VerifierRef) else self.get(verifier)
        role = Role.INFER if v.gpu > 0 else Role.ENV
        spec = LeaseSpec(role=role, image=v.image, timeout_s=v.timeout_s + 60, gpu=v.gpu, label=f"verify:{v.id}")
        subst = {"code": f"/job/verifier/{v.code.name}", "out": "/job/scores.json",
                 "items": f"/job/items/{v.items.name}" if v.items else ""}
        with self._compute.lease(spec) as lid:
            self._compute.put(lid, v.code, subst["code"])
            if v.items:
                self._compute.put(lid, v.items, subst["items"])
            cand_dir = "/job/candidate"
            for a in candidate.artifacts:
                self._compute.put(lid, a, f"{cand_dir}/{a.name}")
            subst["candidate"] = f"{cand_dir}/{candidate.artifacts[0].name}" if len(candidate.artifacts) == 1 else cand_dir
            argv = subst_argv(v.entry, subst)
            res = self._compute.exec(lid, argv, timeout_s=v.timeout_s)
            per_item: dict[str, float] = {}
            err: str | None = None
            if not res.ok:
                err = f"verifier exit {res.exit_code}" + (" (timeout)" if res.timed_out else "")
            else:
                try:
                    out = self._compute.get(lid, subst["out"])
                    data = json.loads(self._artifacts.read_text(out))
                    items = data.get("items", data) if isinstance(data, dict) else {}
                    per_item = {str(k): float(x) for k, x in items.items()}
                except Exception as e:  # malformed output is the agent's problem, reported not raised
                    err = f"bad verifier output: {e}"
        agg = statistics.fmean(per_item.values()) if per_item else None
        self._ledger.record(LedgerKind.VERIFY, ref=v.id, charged=False, note=err or "ok",
                            data={"candidate": candidate.id, "aggregate": agg, "n_items": len(per_item),
                                  "fingerprint": v.fingerprint, "candidate_hash": candidate.content_hash()})
        return VerifyResult(verifier_id=v.id, candidate_id=candidate.id, per_item=per_item, aggregate=agg,
                            exec=res, error=err)


    def list_verifiers(self) -> list[dict[str, object]]:
        return [
            {
                "verifier_id": v.id,
                "fingerprint": v.fingerprint,
                "entry": list(v.entry),
                "gpu": int(v.gpu),
                "timeout_s": int(v.timeout_s),
                "has_items": v.items is not None,
            }
            for v in self._registry.values()
        ]


class VerifyAction:
    """Thin AgentGate adapter exposing Host-executed agent-defined proxy verification (#7a)."""

    def __init__(self, service: VerifyService, workroot, artifacts: ArtifactStore, *, max_bytes: int = 100 * 1024 * 1024):
        from pathlib import Path
        from multivac_rsi import gate_ops
        self.OPERATIONS = gate_ops.VERIFY
        self.service = service
        self.workroot = Path(workroot)
        self.artifacts = artifacts
        self.max_bytes = int(max_bytes)

    def call(self, op: str, payload: Mapping[str, object]) -> dict[str, object]:
        from multivac_rsi.workspace_inputs import snapshot_workspace_input
        if op == "list":
            return {"verifiers": self.service.list_verifiers()}
        if op == "register":
            code_path = str(payload.get("code_path") or "").strip()
            if not code_path:
                raise ValueError("verify.register requires code_path")
            code_ref = snapshot_workspace_input(self.artifacts, self.workroot, code_path, self.max_bytes)
            items_ref = None
            items_path = payload.get("items_path")
            if isinstance(items_path, str) and items_path.strip():
                items_ref = snapshot_workspace_input(self.artifacts, self.workroot, items_path.strip(), self.max_bytes)
            raw_entry = payload.get("entry")
            entry = tuple(str(x) for x in raw_entry) if isinstance(raw_entry, (list, tuple)) and raw_entry else None
            gpu = int(payload.get("gpu") or 0)
            timeout_s = int(payload.get("timeout_s") or 600)
            image = str(payload["image"]).strip() if isinstance(payload.get("image"), str) and str(payload["image"]).strip() else None
            ref = self.service.register(code_ref, entry=entry, items=items_ref, gpu=gpu, image=image, timeout_s=timeout_s)
            return {
                "verifier_id": ref.id,
                "fingerprint": ref.fingerprint,
                "entry": list(ref.entry),
                "gpu": int(ref.gpu),
                "timeout_s": int(ref.timeout_s),
                "has_items": ref.items is not None,
            }
        if op == "run":
            vid = str(payload.get("verifier_id") or "").strip()
            cand_path = str(payload.get("candidate_path") or "").strip()
            if not vid or not cand_path:
                raise ValueError("verify.run requires verifier_id and candidate_path")
            cand_ref = snapshot_workspace_input(self.artifacts, self.workroot, cand_path, self.max_bytes)
            cand_id = str(payload.get("candidate_id") or f"proxy-{uuid.uuid4().hex[:8]}")
            from multivac_rsi.candidate import CandidateKind
            raw_kind = str(payload.get("kind") or "code").strip().lower()
            ckind = CandidateKind(raw_kind) if raw_kind in {k.value for k in CandidateKind} else CandidateKind.CODE
            cand = Candidate(id=cand_id, kind=ckind, artifacts=(cand_ref,))
            res = self.service.run(vid, cand)
            return {
                "verifier_id": res.verifier_id,
                "candidate_id": res.candidate_id,
                "ok": res.ok,
                "aggregate": res.aggregate,
                "per_item": dict(res.per_item),
                "error": res.error,
                "exit_code": int(res.exec.exit_code),
                "timed_out": bool(res.exec.timed_out),
            }
        raise ValueError(f"unknown verify op: {op!r}")
