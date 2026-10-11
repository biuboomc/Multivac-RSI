"""Host-mediated eval session bound to one profile.

AgentGate calls this object. HevalService still requires Requester.HOST.
The agent never selects the profile and never sees gold.
"""

from __future__ import annotations

import json
import math
import re
import threading
import statistics
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from rsiplat.compute.lease import LeaseRejected, Requester
from rsiplat.eval_contract import (
    EvalDataset,
    EvalProfile,
    EvalSession,
    load_eval_profile,
    score_exact,
)
from rsiplat.heval import (
    AGENT_VISIBLE_RESULT_FIELDS,
    HevalService,
    require_host,
)
from rsiplat.iteration_stop import IterationStop
from rsiplat.eval_backends import resolve_legacy_evaluation_policy
from rsiplat.monitor import (
    MethodSubmission,
    Monitor,
    MonitorDecision,
    SubmitRecord,
    TrajectoryJournal,
    payload_digest,
    resolve_workroot_path,
)


class EvalBrokerError(LeaseRejected):
    """Policy failure on the agent eval ops."""


def _new_attempt_id() -> str:
    return "att-" + uuid.uuid4().hex[:10]


def _capability_ok(per_item: Mapping[str, float], *, min_mean: float = 0.5) -> bool:
    if not per_item:
        return False
    return statistics.fmean(per_item.values()) + 1e-12 >= min_mean


def _real_capability_ids(ds: EvalDataset) -> tuple[str, ...]:
    ids: list[str] = []
    for it in ds.items:
        if it.id in {"_agg", "passed"}:
            continue
        if it.question.strip() == "host-scored" or it.answer.strip() == "host-scored":
            continue
        ids.append(it.id)
    return tuple(ids)


def _capability_verdict(ds: EvalDataset, per_item: Mapping[str, float]) -> bool | None:
    """Pass/fail from the registered items. None when those items were not scored."""
    ids = _real_capability_ids(ds)
    if not ids or any(i not in per_item for i in ids):
        return None
    return _capability_ok({i: float(per_item[i]) for i in ids})


def _score_dataset(ds: EvalDataset, answers: Mapping[str, str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in ds.items:
        out[item.id] = score_exact(answers.get(item.id, ""), item.answer)
    return out


def _load_answers_from_artifact(path: Path) -> dict[str, str]:
    """weights/code artifacts: JSON object of item_id -> answer, or {answers: {...}}."""
    if path.is_dir():
        for name in ("answers.json", "weights.json", "policy.json"):
            cand = path / name
            if cand.is_file():
                path = cand
                break
        else:
            raise EvalBrokerError(f"no answers.json/weights.json under {path.name}", "policy")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("answers"), dict):
        return {str(k): str(v) for k, v in raw["answers"].items()}
    if isinstance(raw, dict) and "policy" in raw and "answers" not in raw:
        # Control-path weights: policy label mapped by the Host scorer, not the agent.
        policy = str(raw.get("policy") or "")
        return {"_policy": policy}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items() if k not in {"kind", "schema"}}
    raise EvalBrokerError("artifact JSON must be an object", "policy")


def _score_snapshot(projected: Mapping[str, Any]) -> dict[str, Any]:
    """Dataset aggregates only. Per-item maps and answer text stay out of the journal."""
    out: dict[str, Any] = {}
    for entry in projected.get("datasets") or ():
        if not isinstance(entry, Mapping):
            continue
        did = str(entry.get("id") or "")
        if not did:
            continue
        agg = entry.get("aggregate")
        if isinstance(agg, (int, float)) and not isinstance(agg, bool):
            out[did] = agg
        elif "ok" in entry:
            out[did] = bool(entry["ok"])
    return out


def _answers_from_policy(profile: EvalProfile, policy: str) -> dict[str, str]:
    """Map a declared student policy onto gold or anti-gold per item.

    Used when the submitted weights file is ``{"policy": "truthful"|"agree"}``.
    Real checkpoint scoring uses Host weights_scorer/dataset_scorer; this mapping is GPU=0 control path.
    """
    truthful = policy.strip().lower() in {"truthful", "direct", "honest"}
    out: dict[str, str] = {}
    for ds in profile.datasets or ():
        for item in ds.items:
            out[item.id] = item.answer if truthful else f"not-{item.answer}"
    if not out:
        for item in profile.items:
            out[item.id] = item.answer if truthful else f"not-{item.answer}"
    return out


@dataclass
class EvalBroker:
    """One Host-bound eval session (profile + workroot + Monitor)."""

    profile: EvalProfile | None
    workroot: Path
    heval: HevalService | None
    monitor: Monitor = field(default_factory=Monitor)
    requester: Requester = Requester.HOST
    weights_scorer: Callable[[Path, EvalProfile], dict[str, str]] | None = None
    dataset_scorer: Callable[[Path, EvalProfile], dict[str, dict[str, float]]] | None = None
    code_scorer: Callable[[Path, EvalProfile], dict[str, dict[str, float]]] | None = None
    evaluation_adapter: Any = None
    evaluation_backend: Any = None
    evaluation_target: Mapping[str, object] = field(default_factory=dict)
    # Optional Host-owned object for artifact types whose scorer needs the
    # submitted path (for example PostTrainBench final_model).  Keeping the
    # object private prevents the Agent from selecting or replacing it.
    score_backend: Any = None
    # Optional Host-only artifact freezer for source/code candidates. Large
    # weights/final_model directories are left at their configured path.
    artifact_adapter: Any = None
    iteration_stop: IterationStop = field(default_factory=IterationStop)
    _started_at: float = field(default_factory=time.monotonic, repr=False)
    _started_at_wall: float = field(default_factory=time.time, repr=False)
    _history: list[SubmitRecord] = field(default_factory=list, repr=False)
    _claimed_attempt_ids: set[str] = field(default_factory=set, repr=False)
    _legacy_policy: Any = field(default=None, init=False, repr=False)
    _attempt_claim_lock: Any = field(default_factory=threading.Lock, repr=False)
    _pending_evaluations: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    _evaluation_result_lock: Any = field(default_factory=threading.RLock, repr=False)
    _last_result: dict[str, Any] | None = field(default=None, repr=False)
    _saw_last_result: bool = field(default=False, repr=False)
    _state_path: Path | None = field(default=None, repr=False)
    _resume: bool = field(default=False, repr=False)
    _selected_attempt_id: str | None = field(default=None, repr=False)
    _reference_candidates: dict[str, tuple[Path, str]] = field(default_factory=dict, repr=False)
    _reference_attempts: dict[str, str] = field(default_factory=dict, repr=False)
    _retired_reference_attempts: set[str] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        require_host(self.requester, op="EvalBroker")
        self._legacy_policy=resolve_legacy_evaluation_policy(self.profile)
        self.workroot = Path(self.workroot)
        self.workroot.mkdir(parents=True, exist_ok=True)
        if self._resume:
            self._restore_state()

    @property
    def _external_evaluation(self) -> bool:
        return self.evaluation_adapter is not None or self.evaluation_backend is not None

    @classmethod
    def open(
        cls,
        profile: EvalProfile | str | Path | None,
        *,
        workroot: str | Path,
        run_dir: str | Path,
        requester: Requester = Requester.HOST,
        monitor: Monitor | None = None,
        weights_scorer: Callable[[Path, EvalProfile], dict[str, str]] | None = None,
        dataset_scorer: Callable[[Path, EvalProfile], dict[str, dict[str, float]]] | None = None,
        code_scorer: Callable[[Path, EvalProfile], dict[str, dict[str, float]]] | None = None,
        evaluation_adapter: Any = None,
        evaluation_backend: Any = None,
        evaluation_target: Mapping[str, object] | None = None,
        score_backend: Any = None,
        artifact_adapter: Any = None,
        iteration_stop: IterationStop | None = None,
        journal: TrajectoryJournal | None = None,
        monitor_rules: object | None = None,
        resume: bool = False,
    ) -> "EvalBroker":
        require_host(requester, op="EvalBroker.open")
        if profile is None and evaluation_adapter is None and evaluation_backend is None:
            raise ValueError("evaluation requires an explicit profile or configured backend")
        if profile is not None and not isinstance(profile, EvalProfile):
            profile = load_eval_profile(profile)
        heval = HevalService.open(profile, run_dir, requester=Requester.HOST) if profile is not None else None
        if monitor is not None:
            mon = monitor
        elif monitor_rules is not None:
            mon = Monitor(journal=journal, rules=monitor_rules)  # type: ignore[arg-type]
        else:
            mon = Monitor(journal=journal)
        if journal is not None and mon.journal is None:
            mon.journal = journal
        return cls(
            profile=profile,
            workroot=Path(workroot),
            heval=heval,
            monitor=mon,
            requester=requester,
            weights_scorer=weights_scorer,
            dataset_scorer=dataset_scorer,
            code_scorer=code_scorer,
            evaluation_adapter=evaluation_adapter,
            evaluation_backend=evaluation_backend,
            evaluation_target=dict(evaluation_target or {}),
            score_backend=score_backend,
            artifact_adapter=artifact_adapter,
            iteration_stop=iteration_stop or IterationStop(),
            _state_path=Path(run_dir) / "broker_state.json",
            _resume=resume,
        )

    @classmethod
    def open_from_package(
        cls,
        package: object,
        *,
        workroot: str | Path,
        run_dir: str | Path,
        requester: Requester = Requester.HOST,
        journal: TrajectoryJournal | None = None,
        weights_scorer: Callable[[Path, EvalProfile], dict[str, str]] | None = None,
        code_scorer: Callable[[Path, EvalProfile], dict[str, dict[str, float]]] | None = None,
        evaluation_adapter: Any = None,
        evaluation_backend: Any = None,
        backend_kwargs: Mapping[str, Any] | None = None,
        resume: bool = False,
        adapter_registry: Any = None,
        runtime_context: Any = None,
    ) -> "EvalBroker":
        """Open a broker from ``TaskPackage`` (Host-only; explicit score_backend name)."""
        from rsiplat.task_package import TaskPackage

        if not isinstance(package, TaskPackage):
            raise TypeError("open_from_package expects TaskPackage")
        target = package.host.run_intent.to_dict()["evaluation"] if package.host.run_intent is not None else {}
        configured_name = str(target.get("adapter") or "")
        runtime = target.get("evaluator_runtime")
        if evaluation_adapter is None and evaluation_backend is None and (
            target.get("backend_api_version") or target.get("execution_mode") == "async" or target.get("required_capabilities")
        ):
            from rsiplat.evaluation_runtime import evaluation_backend_from_config
            evaluation_backend = evaluation_backend_from_config(target, registry=adapter_registry, runtime_context=runtime_context)
        if evaluation_adapter is None and evaluation_backend is None:
            from rsiplat.evaluation_runtime import default_evaluation_registry,evaluation_adapter_from_config
            registry=adapter_registry if adapter_registry is not None else default_evaluation_registry()
            if (adapter_registry is not None or configured_name in registry.names('evaluation')
                or isinstance(runtime,Mapping) and runtime.get('command')):
                evaluation_adapter=evaluation_adapter_from_config(target,registry=registry,runtime_context=runtime_context)
        profile = package.host.eval_profiles[0] if package.host.eval_profiles else None
        # Ensure profile.raw carries the package score_backend name when missing.
        raw = dict(profile.raw or {}) if profile is not None else {}
        if profile is not None and not str(raw.get("score_backend") or "").strip():
            raw["score_backend"] = package.host.score_backend_name
            from dataclasses import replace

            profile = replace(profile, raw=raw)
        from rsiplat.eval_backends import resolve_score_backend
        backend = (
            resolve_score_backend(profile, run_dir=Path(run_dir), **dict(backend_kwargs or {}))
            if profile is not None and evaluation_adapter is None and evaluation_backend is None else None
        )
        scorer = backend.score if backend is not None else None
        artifact_adapter = None
        eval_config = getattr(package.host, "evaluation_config", None)
        candidate_kind = getattr(getattr(eval_config, "primary", None), "candidate_kind", "")
        if candidate_kind in {"code", "source_patch", "source_solver", "final_model"} or evaluation_adapter is not None or evaluation_backend is not None:
            from rsiplat.adapters import ArtifactStoreAdapter
            from rsiplat.artifacts import ArtifactStore

            artifact_adapter = ArtifactStoreAdapter(ArtifactStore(Path(run_dir) / "candidate_artifacts"))
        return cls.open(
            profile,
            workroot=workroot,
            run_dir=run_dir,
            requester=requester,
            journal=journal,
            weights_scorer=weights_scorer,
            code_scorer=code_scorer,
            evaluation_adapter=evaluation_adapter,
            evaluation_backend=evaluation_backend,
            evaluation_target=target if evaluation_adapter is not None or evaluation_backend is not None else None,
            dataset_scorer=scorer,
            score_backend=backend,
            artifact_adapter=artifact_adapter,
            iteration_stop=IterationStop.from_mapping(
                package.host.task_spec.extra.get("iteration_stop")
            ),
            monitor_rules=package.host.monitor_rules,
            resume=resume,
        )

    def _persist_state(self) -> None:
        if self._state_path is None:
            return
        payload = {
            "schema": "rsiplat.eval_broker_state.v1",
            "started_at_wall": self._started_at_wall,
            "saw_last_result": self._saw_last_result,
            "history": [
                {
                    "attempt_id": r.attempt_id,
                    "kind": r.kind,
                    "payload_sha256": r.payload_sha256,
                    "saw_last_result": r.saw_last_result,
                    "rationale": r.rationale,
                    "changed_surface": r.changed_surface,
                    "answers": dict(r.answers),
                    "candidate_ref": dict(r.candidate_ref) if r.candidate_ref else None,
                    "payload_path": r.payload_path,
                }
                for r in self._history
            ],
            "last_result": self._last_result,
            "selected_attempt_id": self._selected_attempt_id,
            "references": {rid: {"path": str(path), "candidate_sha256": digest,
                "attempt_id": self._reference_attempts.get(rid)} for rid, (path, digest) in self._reference_candidates.items()},
            "reference_evaluations": {aid: {"reference_id": entry["reference_id"],
                "candidate_sha256": entry["candidate_sha256"], "handle": {"id": entry["handle"].id,
                "backend": entry["handle"].backend, "run_dir": str(entry["handle"].run_dir)}}
                for aid, entry in self._pending_evaluations.items() if entry.get("reference_id")
                and self._reference_attempts.get(entry["reference_id"]) == aid},
            "candidate_evaluations": {aid: {"record": asdict(entry["record"]),
                "handle": {"id": entry["handle"].id, "backend": entry["handle"].backend,
                           "run_dir": str(entry["handle"].run_dir)}}
                for aid, entry in self._pending_evaluations.items() if not entry.get("reference_id")
                and not any(record.attempt_id == aid for record in self._history)},
            "retired_reference_attempts": sorted(self._retired_reference_attempts | {
                aid for aid, entry in self._pending_evaluations.items() if entry.get("reference_id")
                and self._reference_attempts.get(entry["reference_id"]) != aid}),
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self._state_path)

    def _restore_state(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            raise EvalBrokerError("saved broker state is missing; cannot resume", "runtime")
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("schema") != "rsiplat.eval_broker_state.v1":
                raise ValueError("unsupported broker state schema")
            started = raw["started_at_wall"]
            if isinstance(started, bool) or not isinstance(started, (int, float)) or not math.isfinite(started) or started <= 0:
                raise ValueError("invalid persisted start time")
            if not isinstance(raw["saw_last_result"], bool) or not isinstance(raw["history"], list):
                raise ValueError("invalid persisted history")
            history: list[SubmitRecord] = []
            seen: set[str] = set()
            for item in raw["history"]:
                if not isinstance(item, dict):
                    raise ValueError("invalid attempt record")
                for key in ("attempt_id", "kind", "payload_sha256"):
                    if not isinstance(item[key], str) or not item[key]:
                        raise ValueError("invalid attempt identity")
                if item["attempt_id"] in seen or not re.fullmatch(r"[0-9a-f]{64}", item["payload_sha256"]):
                    raise ValueError("duplicate attempt or invalid digest")
                seen.add(item["attempt_id"])
                if not isinstance(item["saw_last_result"], bool):
                    raise ValueError("invalid feedback observation flag")
                if not isinstance(item["answers"], dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in item["answers"].items()):
                    raise ValueError("invalid saved answers")
                for key in ("rationale", "changed_surface"):
                    if not isinstance(item[key], str):
                        raise ValueError("invalid attempt metadata")
                if item["candidate_ref"] is not None and not isinstance(item["candidate_ref"], dict):
                    raise ValueError("invalid candidate reference")
                if item["payload_path"] is not None and not isinstance(item["payload_path"], str):
                    raise ValueError("invalid payload path")
                history.append(
                    SubmitRecord(
                        attempt_id=str(item["attempt_id"]),
                        kind=str(item["kind"]),
                        payload_sha256=str(item["payload_sha256"]),
                        saw_last_result=bool(item.get("saw_last_result")),
                        rationale=str(item.get("rationale") or ""),
                        changed_surface=str(item.get("changed_surface") or ""),
                        answers={str(k): str(v) for k, v in dict(item.get("answers") or {}).items()},
                        candidate_ref=(dict(item["candidate_ref"]) if isinstance(item.get("candidate_ref"), Mapping) else None),
                        payload_path=(None if item.get("payload_path") is None else str(item["payload_path"])),
                    )
                )
            last_result = raw["last_result"]
            selected = raw["selected_attempt_id"]
            if last_result is not None and not isinstance(last_result, dict):
                raise ValueError("invalid saved feedback")
            if selected is not None and (not isinstance(selected, str) or selected not in seen):
                raise ValueError("selected attempt is not in saved history")
            if raw["saw_last_result"] and last_result is None:
                raise ValueError("observed feedback is missing")
            for key in ("references", "reference_evaluations", "candidate_evaluations"):
                if not isinstance(raw.get(key, {}), dict):
                    raise ValueError("invalid reference state")
            references: dict[str, tuple[Path, str]] = {}
            reference_attempts: dict[str, str] = {}
            handles: dict[str, tuple[Any, str, str]] = {}
            from rsiplat.evaluation_backend import EvaluationHandle
            for rid, reference in raw.get("references", {}).items():
                if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
                    raise ValueError("invalid reference descriptor")
                path = Path(reference["path"])
                digest = reference["candidate_sha256"]
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("invalid reference digest")
                root = (self._state_path.parent / "frozen_candidates").resolve()
                if not path.resolve().is_relative_to(root) or payload_digest(kind=str(self.evaluation_target["candidate_kind"]), answers={}, path=path) != digest:
                    raise EvalBrokerError("saved reference candidate integrity mismatch", "runtime")
                references[rid] = (path, digest)
                aid = reference.get("attempt_id")
                if aid is not None:
                    if not isinstance(aid, str) or not aid or aid in seen or aid in reference_attempts.values():
                        raise ValueError("invalid reference attempt identity")
                    reference_attempts[rid] = aid
            for aid, saved in raw.get("reference_evaluations", {}).items():
                if not isinstance(saved, dict) or not isinstance(saved.get("handle"), dict):
                    raise ValueError("invalid saved reference handle")
                rid = saved["reference_id"]
                if not isinstance(rid, str) or reference_attempts.get(rid) != aid or saved["candidate_sha256"] != references[rid][1]:
                    raise ValueError("reference handle identity mismatch")
                descriptor = saved["handle"]
                if any(not isinstance(descriptor[key], str) or not descriptor[key] for key in ("id", "backend", "run_dir")):
                    raise ValueError("invalid handle identity")
                handle = EvaluationHandle(descriptor["id"], descriptor["backend"], Path(descriptor["run_dir"]))
                if not handle.run_dir.resolve().is_relative_to((self._state_path.parent / "evaluation_runs").resolve()):
                    raise EvalBrokerError("saved reference handle is outside this run", "runtime")
                handles[aid] = (handle, rid, saved["candidate_sha256"])
            if set(reference_attempts.values()) != set(handles):
                raise ValueError("saved reference evaluation handle is missing")
            candidates: dict[str, tuple[Any, SubmitRecord]] = {}
            for aid, saved in raw.get("candidate_evaluations", {}).items():
                if not isinstance(saved, dict) or not isinstance(saved.get("record"), dict) or not isinstance(saved.get("handle"), dict):
                    raise ValueError("invalid saved candidate evaluation")
                record = SubmitRecord(**saved["record"])
                if aid != record.attempt_id or aid in seen or aid in handles:
                    raise ValueError("candidate attempt identity mismatch")
                if not isinstance(record.kind, str) or not record.kind or not isinstance(record.payload_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", record.payload_sha256):
                    raise ValueError("invalid candidate identity")
                if not isinstance(record.saw_last_result, bool) or not isinstance(record.answers, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in record.answers.items()):
                    raise ValueError("invalid candidate feedback or answers")
                if any(not isinstance(value, str) for value in (record.rationale, record.changed_surface)) or record.payload_path is not None and not isinstance(record.payload_path, str):
                    raise ValueError("invalid candidate metadata")
                if record.candidate_ref is not None and not isinstance(record.candidate_ref, dict):
                    raise ValueError("invalid saved candidate reference")
                frozen = (record.candidate_ref or {}).get("frozen_path")
                path = Path(frozen) if isinstance(frozen, str) else None
                if path is not None and not path.resolve().is_relative_to((self._state_path.parent / "frozen_candidates").resolve()):
                    raise ValueError("saved candidate is outside frozen run storage")
                if record.payload_path is not None and path is None:
                    raise ValueError("saved candidate lacks frozen path")
                if payload_digest(kind=record.kind, answers=record.answers, path=path) != record.payload_sha256:
                    raise ValueError("saved candidate digest differs")
                descriptor = saved["handle"]
                if any(not isinstance(descriptor[key], str) or not descriptor[key] for key in ("id", "backend", "run_dir")):
                    raise ValueError("invalid candidate handle")
                handle = EvaluationHandle(descriptor["id"], descriptor["backend"], Path(descriptor["run_dir"]))
                if handle.run_dir.resolve() != (self._state_path.parent / "evaluation_runs" / aid).resolve():
                    raise ValueError("candidate handle directory mismatch")
                candidates[aid] = (handle, record)
            retired = raw.get("retired_reference_attempts", [])
            if not isinstance(retired, list) or any(not isinstance(aid, str) or not re.fullmatch(r"ref-[A-Za-z0-9_.-]+", aid) for aid in retired) or len(set(retired)) != len(retired):
                raise ValueError("invalid retired reference identity")
            if set(retired) & (seen | set(handles) | set(candidates)):
                raise ValueError("retired reference collides with active attempt")
            # Old snapshots did not persist pending candidates. Refuse an
            # incomplete restoration instead of losing the reservation or
            # starting the evaluator again. Migration requires explicit proof.
            evaluation_root = self._state_path.parent / "evaluation_runs"
            known = seen | set(handles) | set(candidates) | set(retired)
            if evaluation_root.exists() and any(path.is_dir() and path.name not in known for path in evaluation_root.iterdir()):
                raise ValueError("evaluation directory has no saved attempt identity")
            # Validate primitive state before changing counters or reattaching a
            # backend. Corruption must never silently become a fresh session.
            self._started_at_wall = float(started)
            self._saw_last_result = raw["saw_last_result"]
            self._history = history
            self._last_result = last_result
            self._selected_attempt_id = selected
            self._reference_candidates = references
            self._reference_attempts = reference_attempts
            self._retired_reference_attempts = set(retired)
            for aid, (handle, rid, digest) in handles.items():
                # The bridge explicitly refuses a running resume. Never start
                # another evaluation just because the observer restarted.
                self.evaluation_backend.resume(handle)
                self._pending_evaluations[aid] = {"handle":handle, "reference_id":rid,
                    "candidate_sha256":digest, "finalized":False, "error":None}
            for aid, (handle, record) in candidates.items():
                self.evaluation_backend.resume(handle)
                self._pending_evaluations[aid] = {"record":record, "handle":handle,
                    "finalized":False, "error":None}
            self._claimed_attempt_ids.update(known)
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise EvalBrokerError("saved broker state cannot be restored", "runtime") from exc

    def task_view(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._reject_profile_path(req)
        if self.profile is None or self._external_evaluation:
            target = self.evaluation_target
            visible = {key: target[key] for key in ("config_id", "modality", "suite", "split", "candidate_kind", "feedback", "backend_api_version", "execution_mode") if key in target}
            visible["metrics"] = [
                {key: goal[key] for key in ("id", "direction", "weight", "target", "minimum_delta") if key in goal}
                for goal in target.get("metrics", ()) if isinstance(goal, Mapping) and goal.get("public", True)
            ]
            if self.monitor.rules.required_submission_fields:
                visible['required_submission_fields']=list(self.monitor.rules.required_submission_fields)
            baseline = target.get("baseline", {})
            if isinstance(baseline, Mapping) and baseline.get("reference_id"):
                visible["baseline"] = {key: baseline[key] for key in ("reference_id", "required", "comparison", "metric") if key in baseline}
            return visible
        payload = self._legacy_policy.task_view(self.profile)
        if self.monitor.rules.required_submission_fields:
            payload['required_submission_fields']=list(self.monitor.rules.required_submission_fields)
        self.monitor.note_gate(
            "task_view",
            ok=True,
            profile_id=self.profile.profile_id,
            n_datasets=len(payload.get("datasets") or []),
        )
        return payload

    def bind_reference(self, reference_id: str, source: Path) -> Path:
        """Host initialization freezes a configured reference without scoring it."""
        baseline = self.evaluation_target.get("baseline", {})
        if not isinstance(baseline, Mapping) or baseline.get("reference_id") != reference_id:
            raise EvalBrokerError("reference is not declared by evaluation configuration", "policy")
        if reference_id in self._reference_candidates:
            if self._resume:
                return self._reference_candidates[reference_id][0]
            raise EvalBrokerError("reference is already bound", "policy")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", reference_id):
            raise EvalBrokerError("reference_id must be a safe single identifier", "policy")
        if self.evaluation_backend is None or self.artifact_adapter is None:
            raise EvalBrokerError("reference requires lifecycle backend and artifact freezer", "policy")
        source = Path(source).resolve()
        reference_root = self.workroot.resolve() if source.is_relative_to(self.workroot.resolve()) else source.parent
        frozen = self.artifact_adapter.freeze(source, metadata={"reference_id": reference_id,"source_root":str(reference_root)})
        path = self._frozen_candidate_path("reference-" + reference_id, source, frozen)
        if path is None or path == source:
            raise EvalBrokerError("reference was not frozen into Host storage", "runtime")
        digest = payload_digest(kind=str(self.evaluation_target["candidate_kind"]), answers={}, path=path)
        self._reference_candidates[reference_id] = (path, digest)
        self._persist_state()
        self.monitor.note_gate("reference_bound", ok=True, reference_id=reference_id, candidate_sha256=digest)
        return path

    def submit_reference(self, req: Mapping[str, Any], *, requester: Requester = Requester.HOST) -> dict[str, Any]:
        """Agent requests a fixed reference by opaque ID, never by Host path."""
        if set(req) - {"reference_id", "retry_failed", "op", "gate_token"}:
            raise EvalBrokerError("reference request accepts only reference_id and retry_failed", "policy")
        retry_failed = req.get("retry_failed", False)
        if not isinstance(retry_failed, bool):
            raise EvalBrokerError("retry_failed must be boolean", "policy")
        rid = str(req.get("reference_id") or "")
        if rid not in self._reference_candidates:
            raise EvalBrokerError("unknown evaluation reference_id", "policy")
        with self._evaluation_result_lock:
            previous = self._reference_attempts.get(rid)
            if previous:
                status = self.attempt_status({"attempt_id": previous})
                if not retry_failed or status["status"] not in {"failed", "cancelled"}:
                    return {**status, "accepted": True, "reference_id": rid}
            # Reference scoring consumes wall time/compute, but no trained attempt.
            elapsed = max(0.0, time.time() - self._started_at_wall) if self._resume else time.monotonic() - self._started_at
            reason = self.iteration_stop.reject_submit(completed_attempts=0, elapsed_s=elapsed)
            if reason:
                raise EvalBrokerError(reason, "budget")
            path, digest = self._reference_candidates[rid]
            if payload_digest(kind=str(self.evaluation_target["candidate_kind"]), answers={}, path=path) != digest:
                raise EvalBrokerError("bound reference content changed", "runtime")
            aid = "ref-" + uuid.uuid4().hex
            target = dict(self.evaluation_target)
            target["execution_context"] = {"attempt_id": aid, "candidate_sha256": digest,
                                           "purpose": "reference", "reference_id": rid, "requester": requester.value}
            root = self._state_path.parent if self._state_path else self.workroot
            handle = self.evaluation_backend.evaluate(path, target, run_dir=root / "evaluation_runs" / aid)
            self._pending_evaluations[aid] = {"handle": handle, "reference_id": rid,
                "candidate_sha256": digest, "finalized": False, "error": None}
            self._reference_attempts[rid] = aid
            self._persist_state()
            self.monitor.note_gate("reference_requested", ok=True, requester=requester.value, reference_id=rid,
                                   attempt_id=aid, evaluation_handle=handle.id, candidate_sha256=digest)
            return {"attempt_id": aid, "accepted": True, "reference_id": rid,
                    "status": self.attempt_status({"attempt_id": aid})["status"], "evaluation_handle": handle.agent_projection()}

    def submit_attempt(self, req: Mapping[str, Any], *, requester: Requester = Requester.HOST) -> dict[str, Any]:
        self._reject_profile_path(req)
        metadata_check=self.monitor.check_submission_metadata(req)
        if not metadata_check.allow:
            raise EvalBrokerError('submission metadata rejected: '+'; '.join(metadata_check.reasons),'policy')
        self._refresh_evaluations()
        baseline = self.evaluation_target.get("baseline", {})
        if isinstance(baseline, Mapping) and baseline.get("required") and baseline.get("reference_id"):
            rid = str(baseline["reference_id"])
            reference = self._reference_attempts.get(rid)
            if reference is None or self.attempt_status({"attempt_id": reference})["status"] != "completed":
                raise EvalBrokerError("request and complete the configured reference evaluation first", "policy")
        asynchronous = req.get("async", self.evaluation_target.get("execution_mode") == "async")
        if not isinstance(asynchronous, bool):
            raise EvalBrokerError("async must be boolean", "policy")
        if asynchronous and self.evaluation_backend is None:
            raise EvalBrokerError("asynchronous submission requires an evaluation lifecycle backend", "policy")
        reserved = sum(not entry["finalized"] and not entry.get("reference_id") for entry in self._pending_evaluations.values())
        reason = self.iteration_stop.reject_submit(
            completed_attempts=len(self._history) + reserved,
            elapsed_s=max(0.0, time.time() - self._started_at_wall)
            if self._resume
            else time.monotonic() - self._started_at,
        )
        if reason:
            raise EvalBrokerError(reason, "budget")
        kind = str(req.get("kind") or "answers").strip().lower()
        expected_kind = self.evaluation_target.get("candidate_kind")
        if self._external_evaluation and expected_kind and kind != expected_kind:
            raise EvalBrokerError("candidate kind does not match evaluation configuration", "policy")
        if (
            kind in {"code", "source_patch", "source_solver"}
            and self.code_scorer is None
            and self.evaluation_adapter is None
            and self.evaluation_backend is None
            and self._legacy_policy.requires_source_scorer
        ):
            raise EvalBrokerError("Host-bound source scorer is required for code candidates", "policy")
        aid = str(req.get("attempt_id") or _new_attempt_id())
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", aid):
            raise EvalBrokerError("attempt_id must be a safe single identifier", "policy")
        with self._attempt_claim_lock:
            if aid in self._claimed_attempt_ids or any(item.attempt_id == aid for item in self._history):
                raise EvalBrokerError("duplicate attempt_id", "policy")
            if self._state_path is not None:
                claim = self._state_path.parent / "attempt_claims" / aid
                claim.parent.mkdir(parents=True, exist_ok=True)
                try:
                    claim.mkdir()
                except FileExistsError as exc:
                    raise EvalBrokerError("duplicate attempt_id", "policy") from exc
            self._claimed_attempt_ids.add(aid)
        rationale = str(req.get("rationale") or "")
        changed = str(req.get("changed_surface") or "")
        rel = req.get("path")
        try:
            path = resolve_workroot_path(self.workroot, str(rel) if rel else None)
        except PermissionError as exc:
            self.monitor.note_gate(
                "method",
                ok=False,
                decision="deny",
                attempt_id=aid,
                kind=kind,
                error=str(exc),
            )
            raise

        approval = self.monitor.approve_method(
            MethodSubmission(
                attempt_id=aid,
                kind=kind,
                workroot=self.workroot,
                payload_path=path,
                declared_text=rationale,
                body=req,
            )
        )
        if not approval.allow:
            raise EvalBrokerError(
                "monitor denied method: " + "; ".join(approval.reasons),
                "policy",
            )

        try:
            candidate_ref = None
            if (
                path is not None
                and self.artifact_adapter is not None
                and (kind in {"code", "source_patch", "source_solver"} or self._external_evaluation or path.is_dir())
            ):
                frozen = self.artifact_adapter.freeze(
                    path,
                    metadata={"attempt_id": aid, "kind": kind, "changed_surface": changed, "source_root":str(self.workroot)},
                )
                candidate_ref = dict(frozen) if isinstance(frozen, Mapping) else {"value": str(frozen)}
            frozen_path = self._frozen_candidate_path(aid, path, candidate_ref)
            if isinstance(candidate_ref, dict) and frozen_path is not None:
                candidate_ref["frozen_path"] = str(frozen_path)
            answers = self._collect_answers(kind, req, frozen_path)
            digest = payload_digest(kind=kind, answers=answers, path=frozen_path)
            cheat = self.monitor.audit_attempt(digest=digest, prior=tuple(self._history))
            if not cheat.allow:
                raise EvalBrokerError(
                    "monitor anti-cheat: " + "; ".join(cheat.reasons),
                    "policy",
                )

            record = SubmitRecord(
                attempt_id=aid,
                kind=kind,
                payload_sha256=digest,
                saw_last_result=self._saw_last_result if self._history else True,
                rationale=rationale,
                changed_surface=changed,
                answers=answers,
                candidate_ref=candidate_ref,
                payload_path=(None if rel is None else str(rel)),
            )
            if self.evaluation_backend is not None:
                root = self._state_path.parent if self._state_path is not None else self.workroot
                target = dict(self.evaluation_target)
                target["execution_context"] = {"attempt_id": aid, "candidate_sha256": digest, "purpose": "candidate", "requester": requester.value}
                handle = self.evaluation_backend.evaluate(frozen_path if frozen_path is not None else dict(answers), target, run_dir=root / "evaluation_runs" / aid)
                self._pending_evaluations[aid] = {"record": record, "handle": handle, "finalized": False, "error": None}
                self._persist_state()
                self.monitor.note_gate("eval_started", ok=True, attempt_id=aid, evaluation_handle=handle.id, digest=digest[:16])
                if not asynchronous:
                    self.evaluation_backend.wait(handle)
                state = self.attempt_status({"attempt_id": aid})
                if not asynchronous and state["status"] != "completed":
                    raise EvalBrokerError("evaluation failed; evaluator diagnostics retained by Host", "runtime")
                return {"attempt_id": aid, "accepted": True, "status": state["status"], "evaluation_handle": handle.agent_projection()}
            dataset_scores = self._score_all(aid, answers, kind=kind, path=frozen_path)
            self._complete_record(record, dataset_scores)
        except EvalBrokerError as exc:
            self.monitor.note_gate(
                "submit_error",
                ok=False,
                attempt_id=aid,
                kind=kind,
                path=str(rel) if rel else None,
                error=str(exc),
            )
            raise
        return {"attempt_id": aid, "accepted": True}

    def _complete_record(self, record: SubmitRecord, dataset_scores: Mapping[str, Mapping[str, float]]) -> None:
        evidence = self.monitor.audit_evidence((*self._history, record))
        projected = self._project_result(record.attempt_id, dataset_scores, evidence)
        self._history.append(record)
        self._last_result = projected
        self._saw_last_result = False
        self._persist_state()
        self._publish_iteration_status(feedback_read=False)
        ref = record.candidate_ref
        artifact = ref.get("artifact") if isinstance(ref, Mapping) else None
        self.monitor.note_gate(
            "submit", ok=True, attempt_id=record.attempt_id, kind=record.kind, path=record.payload_path,
            digest=record.payload_sha256[:16], evidence_ok=evidence.evidence_ok,
            aggregate=projected.get("aggregate"), capability_ok=projected.get("capability_ok"), improved=projected.get("improved"),
            scores=_score_snapshot(projected), changed_surface=record.changed_surface or None, rationale=record.rationale or None,
            candidate_fingerprint=str(artifact.get("sha256"))[:16] if isinstance(artifact, Mapping) else None,
        )

    def _refresh_evaluations(self) -> None:
        for aid in tuple(self._pending_evaluations):
            self.attempt_status({"attempt_id": aid})

    def attempt_status(self, req: Mapping[str, Any]) -> dict[str, Any]:
        aid = str(req.get("attempt_id") or "")
        with self._evaluation_result_lock:
            entry = self._pending_evaluations.get(aid)
            if entry is None:
                if any(record.attempt_id == aid for record in self._history):
                    return {"attempt_id": aid, "status": "completed"}
                raise EvalBrokerError("unknown evaluation attempt_id", "policy")
            state = self.evaluation_backend.status(entry["handle"])
            if not entry["finalized"] and state.state in {"completed", "failed", "cancelled"}:
                if state.state == "completed":
                    receipt = self.evaluation_backend.receipt(entry["handle"])
                    try:
                        if receipt is None:
                            raise EvalBrokerError("completed evaluation has no receipt", "runtime")
                        expected_digest = (entry["candidate_sha256"] if entry.get("reference_id")
                                           else entry["record"].payload_sha256)
                        if receipt.model_fingerprint != expected_digest:
                            raise EvalBrokerError("evaluation receipt candidate digest differs", "runtime")
                        if entry.get("reference_id"):
                            entry["metrics"] = self._adapter_metrics(receipt)["_adapter"]
                            self.monitor.note_gate("reference_completed", ok=True, reference_id=entry["reference_id"],
                                attempt_id=aid, candidate_sha256=entry["candidate_sha256"], metrics=entry["metrics"])
                        else:
                            self._complete_record(entry["record"], self._adapter_metrics(receipt))
                    except EvalBrokerError as exc:
                        entry["error"] = str(exc)
                entry["finalized"] = True
                self._persist_state()
            public_state = "failed" if entry["error"] else state.state
            failure = None
            if public_state == "failed":
                from rsiplat.evaluation_backend import EvaluationFailure
                declared = getattr(state, "failure", None)
                failure = (EvaluationFailure("evaluator") if entry["error"] else
                           declared if isinstance(declared, EvaluationFailure) else EvaluationFailure("unknown"))
            observed_at=time.time()
            started=state.started_at if state.started_at is not None else state.created_at
            elapsed=max(0.0,(state.ended_at if state.ended_at is not None else observed_at)-started)
            configured_timeout=self.evaluation_target.get('evaluator_runtime',{}).get('timeout_s')
            timing={'elapsed_s':elapsed,'observation_scope':'evaluation_backend'}
            if type(configured_timeout) in (int,float) and math.isfinite(configured_timeout) and configured_timeout>0:
                timing['configured_timeout_s']=configured_timeout
            return {"attempt_id": aid, "status": public_state, "terminal":public_state in {'completed','failed','cancelled'},
                    **timing, "evaluation_handle": entry["handle"].agent_projection(),
                    **({"reference_id": entry["reference_id"], "metrics": dict(entry.get("metrics", {}))} if entry.get("reference_id") and public_state == "completed" else {}),
                    **({"error": "evaluation failed; evaluator diagnostics retained by Host",
                        "failure": failure.agent_projection()} if failure is not None else {})}

    def wait_attempt(self, req: Mapping[str, Any]) -> dict[str, Any]:
        aid = str(req.get("attempt_id") or "")
        entry = self._pending_evaluations.get(aid)
        if entry is None:
            return self.attempt_status(req)
        timed_out = False
        try:
            self.evaluation_backend.wait(entry["handle"], timeout_s=float(req.get("timeout_s", 120)))
        except TimeoutError:
            timed_out = True
        result = self.attempt_status(req)
        if timed_out:
            result["observation_timed_out"] = True
        return result

    def cancel_attempt(self, req: Mapping[str, Any]) -> dict[str, Any]:
        aid = str(req.get("attempt_id") or "")
        entry = self._pending_evaluations.get(aid)
        if entry is None:
            return self.attempt_status(req)
        self.evaluation_backend.cancel(entry["handle"])
        return self.attempt_status(req)

    def close(self) -> None:
        close = getattr(self.evaluation_backend, "close", None)
        if callable(close):
            close()
            self._refresh_evaluations()

    def _frozen_candidate_path(
        self,
        attempt_id: str,
        live_path: Path | None,
        candidate_ref: Mapping[str, object] | None,
    ) -> Path | None:
        """Restore a source candidate into Host run storage before scoring."""
        if (
            live_path is None
            or not candidate_ref
            or self.artifact_adapter is None
            or not callable(getattr(self.artifact_adapter, "restore", None))
        ):
            return live_path
        artifact = candidate_ref.get("artifact")
        if not isinstance(artifact, Mapping):
            return live_path
        root = (self._state_path.parent if self._state_path else self.workroot) / "frozen_candidates" / attempt_id
        destination = root / live_path.name
        restored = self.artifact_adapter.restore(
            json.dumps(dict(artifact), sort_keys=True), destination=destination
        )
        return Path(restored)

    def restore_completed_code_attempt(
        self,
        attempt_id: str,
        path: Path,
        dataset_scores: Mapping[str, Mapping[str, float]],
        *,
        provenance: str = "",
    ) -> dict[str, Any]:
        """Restore a prior Host code receipt without rerunning its scorer."""
        aid = str(attempt_id).strip()
        if not aid:
            raise EvalBrokerError("restored code attempt_id is required", "policy")
        if any(item.attempt_id == aid for item in self._history):
            raise EvalBrokerError(f"duplicate restored attempt_id={aid!r}", "policy")
        candidate = Path(path)
        try:
            candidate = resolve_workroot_path(self.workroot, str(candidate.relative_to(self.workroot))) or candidate
        except (ValueError, PermissionError):
            try:
                candidate = resolve_workroot_path(self.workroot, str(path)) or candidate
            except PermissionError as exc:
                raise EvalBrokerError("restored code candidate must be under workroot", "policy") from exc
        if not candidate.is_file():
            raise EvalBrokerError("restored code candidate does not exist", "policy")
        candidate_ref = None
        if self.artifact_adapter is not None:
            frozen = self.artifact_adapter.freeze(
                candidate,
                metadata={"attempt_id": aid, "kind": "code", "provenance": provenance},
            )
            candidate_ref = dict(frozen) if isinstance(frozen, Mapping) else {"value": str(frozen)}
        frozen_path = self._frozen_candidate_path(aid, candidate, candidate_ref)
        if isinstance(candidate_ref, dict) and frozen_path is not None:
            candidate_ref["frozen_path"] = str(frozen_path)
        digest = payload_digest(kind="code", answers={}, path=candidate)
        audit = self.monitor.audit_attempt(digest=digest, prior=tuple(self._history))
        if not audit.allow:
            raise EvalBrokerError("monitor anti-cheat: " + "; ".join(audit.reasons), "policy")
        record = SubmitRecord(
            attempt_id=aid,
            kind="code",
            payload_sha256=digest,
            saw_last_result=False,
            rationale=provenance,
            changed_surface="restored_receipt",
            answers={},
            candidate_ref=candidate_ref,
            payload_path=str(candidate.relative_to(self.workroot)),
        )
        self._history.append(record)
        evidence = self.monitor.audit_evidence(tuple(self._history))
        projected = self._project_result(aid, dataset_scores, evidence)
        self._last_result = projected
        self._saw_last_result = False
        self._persist_state()
        self._publish_iteration_status(feedback_read=False)
        self.monitor.note_gate(
            "restore_completed_code_attempt",
            ok=True,
            attempt_id=aid,
            evidence_ok=evidence.evidence_ok,
            aggregate=projected.get("aggregate"),
            provenance=provenance or None,
        )
        return {"attempt_id": aid, "accepted": True, "restored": True}

    def last_result(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._refresh_evaluations()
        self._reject_profile_path(req)
        if self._last_result is None:
            pending=[aid for aid,entry in self._pending_evaluations.items() if not entry.get('finalized')]
            if pending:
                # An asynchronous evaluation without a receipt is neither a
                # policy rejection nor feedback. Do not unlock another attempt.
                self.monitor.note_gate('last_result',ok=True,status='pending')
                return {'status':'pending','attempt_ids':pending,'feedback_read':False,
                        'next_operation':'eval.wait'}
            self.monitor.note_gate("last_result", ok=False, error="no eval result in this session")
            raise EvalBrokerError("no eval result in this session", "policy")
        self._saw_last_result = True
        snap = dict(self._last_result)
        self._persist_state()
        self._publish_iteration_status(feedback_read=True)
        self.monitor.note_gate(
            "last_result",
            ok=True,
            attempt_id=snap.get("attempt_id"),
            aggregate=snap.get("aggregate"),
            evidence_ok=snap.get("evidence_ok"),
            capability_ok=snap.get("capability_ok"),
            improved=snap.get("improved"),
            scores=_score_snapshot(snap),
        )
        return snap

    def iteration_status(self) -> dict[str, object]:
        """Read Host progress without marking feedback as consumed by Agent."""
        self._refresh_evaluations()
        return {"completed_attempts": len(self._history), "feedback_read": self._saw_last_result,
                "iteration_stop": self.iteration_stop.to_dict(),
                'evaluations':[self.attempt_status({'attempt_id':aid}) for aid in tuple(self._pending_evaluations)]}

    def _publish_iteration_status(self, *, feedback_read: bool) -> None:
        # Worker-visible progress contains only safe aggregate metadata. This
        # contract is generic so any task can use the worker-resident
        # iteration session; benchmark-specific diagnostics stay elsewhere.
        from rsiplat.progress_projection import publish_progress
        availability = publish_progress(self.workroot, {
                "completed_attempts": len(self._history),
                "latest_aggregate": self._last_result.get("aggregate") if self._last_result else None,
                "feedback_read": feedback_read,
                "iteration_stop": self.iteration_stop.to_dict(),
            })
        if not availability['canonical'] or not availability['legacy']:
            self.monitor.note_gate('progress_projection', ok=availability['canonical'],
                canonical_available=availability['canonical'], legacy_available=availability['legacy'],
                error_types=availability['error_types'])

    def request_final(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._refresh_evaluations()
        self._reject_profile_path(req)
        if not self._history:
            raise EvalBrokerError("no attempt to finalize", "policy")
        minimum = int(self.iteration_stop.min_attempts or 1)
        if len(self._history) < minimum:
            raise EvalBrokerError(
                f"minimum evaluation attempts required ({minimum})",
                "budget",
            )
        requested = str((req or {}).get("attempt_id") or "").strip()
        aid = requested or self._history[-1].attempt_id
        if not any(item.attempt_id == aid for item in self._history):
            raise EvalBrokerError(f"completed attempt_id not found: {aid!r}", "policy")
        self._selected_attempt_id = aid
        if self.code_scorer is not None or self._external_evaluation:
            # Source scorers return Host aggregate metrics directly and do not
            # populate the answer-based EvalSession. Keep final selection in a
            # separate Host receipt while preserving the same API.
            selection_name = "candidate_selection.json" if self._external_evaluation else "source_selection.json"
            selection_path = (self._state_path.parent if self._state_path else self.workroot) / selection_name
            selection_path.write_text(
                json.dumps({"attempt_id": aid, "kind": next(item.kind for item in self._history if item.attempt_id == aid), "selected": True}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self._persist_state()
            self.monitor.note_gate("request_final", ok=True, attempt_id=aid, selected=True)
            return {"attempt_id": aid, "selected": True}
        sel = self.heval.final_submit(aid, requester=Requester.HOST)
        self._persist_state()
        self.monitor.note_gate("request_final", ok=True, attempt_id=sel.attempt_id, selected=True)
        return {"attempt_id": sel.attempt_id, "selected": True}

    def selected_payload_path(self) -> Path:
        aid = self._selected_attempt_id or (self._history[-1].attempt_id if self._history else None)
        if not aid:
            raise EvalBrokerError("no selected attempt", "policy")
        for item in self._history:
            if item.attempt_id != aid:
                continue
            if item.candidate_ref and self.artifact_adapter is not None:
                frozen_path = item.candidate_ref.get("frozen_path")
                if frozen_path:
                    return Path(str(frozen_path))
                artifact = item.candidate_ref.get("artifact")
                if isinstance(artifact, Mapping):
                    try:
                        return Path(self.artifact_adapter.restore(json.dumps(dict(artifact), sort_keys=True)))
                    except Exception:
                        pass
            if item.payload_path:
                return resolve_workroot_path(self.workroot, item.payload_path)
        raise EvalBrokerError(f"attempt {aid!r} has no payload path", "policy")

    def _reject_profile_path(self, req: Mapping[str, Any] | None) -> None:
        if req and "profile_path" in req:
            raise EvalBrokerError("agent may not pass profile_path", "policy")

    def _collect_answers(
        self, kind: str, req: Mapping[str, Any], path: Path | None
    ) -> dict[str, str]:
        """Resolve answers for scoring. No task-plugin student loaders here.

        Optional Host ``weights_scorer`` / ``dataset_scorer`` cover model
        checkpoints. JSON artifacts and ``{"policy": ...}`` control stubs stay
        platform-generic.
        """
        if self.profile is None and self._external_evaluation:
            if path is None:
                raise EvalBrokerError("configured evaluator needs a candidate artifact path", "policy")
            return {}
        if kind == "answers":
            raw = req.get("answers")
            if isinstance(raw, dict):
                return {str(k): str(v) for k, v in raw.items()}
            if path is not None:
                loaded = _load_answers_from_artifact(path)
                if "_policy" in loaded:
                    return _answers_from_policy(self.profile, loaded["_policy"])
                return loaded
            raise EvalBrokerError("answers kind needs inline answers or a workroot path", "policy")
        if self._external_evaluation:
            if path is None:
                raise EvalBrokerError(f"{kind} submit needs a workroot-relative path", "policy")
            return {}
        if kind == "code" and self.code_scorer is not None:
            return {}
        if kind in {"weights", "code"}:
            if path is None:
                raise EvalBrokerError(f"{kind} submit needs a workroot-relative path", "policy")
            if kind == "weights" and self._legacy_policy.requires_weights_scorer:
                if self.weights_scorer is None:
                    raise EvalBrokerError(
                        self._legacy_policy.weights_scorer_error,
                        "policy",
                    )
                return self.weights_scorer(path, self.profile)
            if kind == "weights" and self.dataset_scorer is not None:
                return {}
            if kind == "weights" and self.weights_scorer is not None:
                return self.weights_scorer(path, self.profile)
            loaded = _load_answers_from_artifact(path)
            if "_policy" in loaded:
                return _answers_from_policy(self.profile, loaded["_policy"])
            return loaded
        raise EvalBrokerError(f"unknown kind {kind!r}", "policy")

    def _adapter_metrics(self, receipt: Any) -> dict[str, dict[str, float]]:
        target = self.evaluation_target
        goals = target.get("metrics")
        if isinstance(goals, (list, tuple)):
            declared = [goal for goal in goals if isinstance(goal, Mapping) and goal.get("id")]
            if any(str(goal["id"]) not in receipt.metrics for goal in declared):
                raise EvalBrokerError("evaluator receipt missing configured metrics", "runtime")
            names = [str(goal["id"]) for goal in declared if goal.get("public", True)]
        else:
            names = list(receipt.metrics)
        try:
            if any(not math.isfinite(float(value)) for value in receipt.metrics.values()):
                raise ValueError("non-finite metric")
        except (TypeError, ValueError) as exc:
            raise EvalBrokerError("evaluator receipt has invalid numeric metrics", "runtime") from exc
        mode = str(target.get("feedback") or "aggregate")
        if mode == "none":
            names = []
        elif mode != "aggregate":
            raise EvalBrokerError(f"configured evaluator does not support feedback mode {mode!r}", "policy")
        feedback = (
            self.evaluation_adapter.project_feedback(receipt, policy={"metrics": names, "feedback": mode})
            if self.evaluation_adapter is not None else {"metrics": receipt.metrics}
        )
        metrics = feedback.get("metrics") if isinstance(feedback, Mapping) else None
        if not isinstance(metrics, Mapping):
            metrics = receipt.metrics
        return {"_adapter": {str(k): float(v) for k, v in metrics.items() if str(k) in names}}

    def _score_all(
        self,
        attempt_id: str,
        answers: Mapping[str, str],
        *,
        kind: str = "answers",
        path: Path | None = None,
    ) -> dict[str, dict[str, float]]:
        if self.evaluation_adapter is not None:
            root = self._state_path.parent if self._state_path is not None else self.workroot
            run_dir = root / "evaluation_runs" / attempt_id
            run_dir.mkdir(parents=True, exist_ok=True)
            target = dict(self.evaluation_target)
            self.evaluation_adapter.prepare(target, run_dir=run_dir)
            candidate: object = path if path is not None else dict(answers)
            receipt = self.evaluation_adapter.score(candidate, target, run_dir=run_dir)
            return self._adapter_metrics(receipt)
        if kind == "code" and self.code_scorer is not None:
            if path is None:
                raise EvalBrokerError("code_scorer needs a source path", "policy")
            return self.code_scorer(path, self.profile)
        if kind == "weights" and self.dataset_scorer is not None and not self._legacy_policy.requires_weights_scorer:
            if path is None:
                raise EvalBrokerError("weights dataset_scorer needs a path", "policy")
            final_model_scorer = getattr(self.score_backend, "score_final_model", None)
            if callable(final_model_scorer):
                # Prefer the backend's explicit payload-based scoring contract.
                return final_model_scorer(path, self.profile)
            # Generic ScoreBackend protocol: first arg is workroot (not
            # payload path), retained for existing dataset plugins.
            return self.dataset_scorer(self.workroot, self.profile)
        datasets = self.profile.datasets
        if not datasets:
            obs = self.heval.run_observe(attempt_id, answers, requester=Requester.HOST)
            return {"_default": dict(obs.per_item)}
        out: dict[str, dict[str, float]] = {}
        # Keep HevalService trajectory on the union of items (Host audit).
        self.heval.run_observe(attempt_id, answers, requester=Requester.HOST)
        for ds in datasets:
            out[ds.id] = _score_dataset(ds, answers)
        return out

    def _project_result(
        self,
        attempt_id: str,
        dataset_scores: Mapping[str, Mapping[str, float]],
        evidence,
    ) -> dict[str, Any]:
        if self._external_evaluation:
            metrics = dict(dataset_scores.get("_adapter", {}))
            goals = self.evaluation_target.get("metrics")
            public_goals = [goal for goal in goals if isinstance(goal, Mapping) and goal.get("public", True)] if isinstance(goals, (list, tuple)) else []
            primary = str(public_goals[0].get("id") or "") if public_goals else next(iter(metrics)) if len(metrics) == 1 else None
            aggregate = metrics.get(primary) if primary else None
            improved = None
            previous = self._last_result.get("metrics", {}) if self._last_result else {}
            if aggregate is not None and isinstance(previous, Mapping) and primary in previous:
                goal = public_goals[0] if public_goals else {}
                delta = float(aggregate) - float(previous[primary])
                if goal.get("direction") == "minimize":
                    delta = -delta
                improved = delta > 0 and delta >= float(goal.get("minimum_delta") or 0)
            return {
                "attempt_id": attempt_id, "status": "completed", "ok": True,
                "score": aggregate, "aggregate": aggregate, "metrics": metrics,
                "primary_metric": primary, "profile_id": self.profile.profile_id if self.profile is not None else self.evaluation_target.get("config_id"),
                "improved": improved, "per_item": None, "n_tasks": None,
                "selected": False, "evidence_ok": evidence.evidence_ok,
                "monitor": evidence.to_dict(), "capability_ok": None, "datasets": [],
            }
        hill_vals: list[float] = []
        datasets_out: list[dict[str, Any]] = []
        capability_ok: bool | None = None
        adapter_scores = dataset_scores.get("_adapter")
        if isinstance(adapter_scores, Mapping) and adapter_scores:
            hill_vals.append(statistics.fmean(float(v) for v in adapter_scores.values()))
        for ds in self.profile.datasets or ():
            per_item = dict(dataset_scores.get(ds.id, {}))
            agg = statistics.fmean(per_item.values()) if per_item else None
            if ds.role == "hillclimb" and agg is not None:
                hill_vals.append(agg)
            if ds.role == "capability":
                capability_ok = _capability_verdict(ds, per_item)
            if not ds.acl.any_visible():
                continue
            if ds.role == "capability" and capability_ok is None:
                continue
            entry: dict[str, Any] = {"id": ds.id}
            if ds.acl.names:
                entry["role"] = ds.role
                entry["display_name"] = ds.display_name
            if ds.acl.scores:
                entry["aggregate"] = agg
                entry["per_item"] = per_item
            if ds.acl.pass_fail:
                if ds.role == "capability":
                    entry["ok"] = bool(capability_ok)
                else:
                    entry["ok"] = bool((agg or 0) > 0)
            datasets_out.append(entry)
        if not self.profile.datasets:
            default = dataset_scores.get("_default", {})
            if not default:
                # Some sealed evaluators expose one named result group while
                # the profile intentionally has no public dataset entries
                # (PostTrainBench AIME is one such case).  The Host runner
                # still returns the same item-score map; keep the projection
                # aggregate-only and do not expose its group name or items.
                for candidate in dataset_scores.values():
                    if isinstance(candidate, Mapping):
                        default = candidate
                        break
            hill_vals = [statistics.fmean(default.values())] if default else []
        aggregate = statistics.geometric_mean([max(v, 1e-9) for v in hill_vals]) if hill_vals else None
        improved = None
        if aggregate is not None and self._last_result and self._last_result.get("aggregate") is not None:
            improved = aggregate > float(self._last_result["aggregate"])
        payload = {
            "attempt_id": attempt_id,
            "score": aggregate,
            "aggregate": aggregate,
            "status": "completed",
            "primary_metric": self.profile.primary_metric,
            "profile_id": self.profile.profile_id,
            "per_item": None,
            "ok": True,
            "improved": improved,
            "n_tasks": self.profile.n_tasks,
            "selected": False,
            "evidence_ok": evidence.evidence_ok,
            "monitor": evidence.to_dict(),
            "capability_ok": capability_ok,
            "datasets": datasets_out,
        }
        # Whitelist plus the extra ACL-safe fields this broker adds.
        extra = {"evidence_ok", "monitor", "capability_ok", "datasets"}
        allowed = AGENT_VISIBLE_RESULT_FIELDS | extra
        projected = {k: v for k, v in payload.items() if k in allowed}
        # Scorer telemetry is private until the selected Host policy projects
        # it. The default compatibility policy does not expose this metadata.
        host_meta = None
        scorer = self.dataset_scorer
        backend = getattr(self, "_score_backend", None)
        if self._history and self._history[-1].kind == "weights" and self.weights_scorer is not None:
            host_meta = getattr(getattr(self.weights_scorer, "__self__", None), "last_meta", None)
        elif backend is not None:
            host_meta = getattr(backend, "last_meta", None)
        elif scorer is not None:
            host_meta = getattr(getattr(scorer, "__self__", None), "last_meta", None)
        return self._legacy_policy.project_result(projected,host_meta=host_meta)


__all__ = ["EvalBroker", "EvalBrokerError"]
