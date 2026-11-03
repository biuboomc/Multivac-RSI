"""Host-mediated eval session bound to one profile.

AgentGate calls this object; scoring is bound through the evaluation interface.
The agent never selects the profile and never sees gold.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from rsiplat.compute.lease import LeaseRejected, Requester
from rsiplat.config_snapshot import freeze_json, thaw_json
from rsiplat.eval_contract import (
    EvalDataset,
    EvalProfile,
    load_eval_profile,
    score_exact,
)
from rsiplat.heval import (
    AGENT_VISIBLE_RESULT_FIELDS,
    require_host,
)
from rsiplat.iteration_stop import IterationStop
from rsiplat.monitor import (
    MethodSubmission,
    Monitor,
    MonitorDecision,
    ReviewRequest,
    SubmitRecord,
    TrajectoryJournal,
    payload_digest,
    resolve_workroot_path,
)


class EvalBrokerError(LeaseRejected):
    """Policy failure on the agent eval ops."""


def _retry_reference_hint(reference_id: str, status: str) -> str:
    return (f"the {reference_id} reference evaluation {status}; request it again with retry_failed "
            f"(rsiplat eval submit-reference {reference_id} --retry-failed)")


def _new_attempt_id() -> str:
    return "att-" + uuid.uuid4().hex[:10]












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




@dataclass
class EvalBroker:
    """One Host-bound eval session (profile + workroot + Monitor)."""

    profile: EvalProfile | None
    workroot: Path
    monitor: Monitor = field(default_factory=Monitor)
    requester: Requester = Requester.HOST
    evaluation_adapter: Any = None
    evaluation_backend: Any = None
    _evaluation_capabilities: Any = field(default=None, init=False, repr=False)
    evaluation_target: Mapping[str, object] = field(default_factory=dict)
    # Optional Host-owned object for artifact types whose scorer needs the
    # submitted path (for example PostTrainBench final_model).  Keeping the
    # object private prevents the Agent from selecting or replacing it.
    # Optional Host-only artifact freezer for source/code candidates. Large
    # weights/final_model directories are left at their configured path.
    artifact_adapter: Any = None
    iteration_stop: IterationStop = field(default_factory=IterationStop)
    _started_at: float = field(default_factory=time.monotonic, repr=False)
    _started_at_wall: float = field(default_factory=time.time, repr=False)
    _history: list[SubmitRecord] = field(default_factory=list, repr=False)
    _claimed_attempt_ids: set[str] = field(default_factory=set, repr=False)
    _attempt_claim_lock: Any = field(default_factory=threading.Lock, repr=False)
    _pending_evaluations: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    _evaluation_result_lock: Any = field(default_factory=threading.RLock, repr=False)
    _last_result: dict[str, Any] | None = field(default=None, repr=False)
    _saw_last_result: bool = field(default=False, repr=False)
    _state_path: Path | None = field(default=None, repr=False)
    _resume: bool = field(default=False, repr=False)
    _selected_attempt_id: str | None = field(default=None, repr=False)
    #: Primary aggregate per completed attempt. ``attempt_status`` forgets a
    #: score once the evaluation leaves ``_pending_evaluations`` and
    #: ``_last_result`` keeps only the newest, so a run stopped before the
    #: Agent selects had nowhere to read what it had already measured.
    _scores: dict[str, float] = field(default_factory=dict, repr=False)
    # The first completed candidate that met a ``score`` stop target.
    _target_attempt_id: str | None = field(default=None, repr=False)
    _reference_candidates: dict[str, tuple[Path, str]] = field(default_factory=dict, repr=False)
    _reference_attempts: dict[str, str] = field(default_factory=dict, repr=False)
    _retired_reference_attempts: set[str] = field(default_factory=set, repr=False)
    #: Declared improvement objects as ``(ObjectDeclaration, root)`` pairs, and
    #: the ledger their versions are recorded in. Empty leaves every object
    #: unversioned, which is what every run did before.
    improvement_objects: tuple[Any, ...] = ()
    object_ledger: Any = None
    _object_scans: dict[str, Any] = field(default_factory=dict, repr=False)
    #: Invocation levels this session performs *besides* the billed ``gate``
    #: level (``rsiplat.eval_levels``). Empty is every run before this one:
    #: ``gate`` and nothing else, so naming any other level stays a refusal.
    levels: tuple[Any, ...] = ()
    #: One entry per evaluator call this session made, billed or not. The
    #: billed ones are also in :attr:`_history`; this is what lets
    #: ``billed_attempts`` state that the unbilled ones are not.
    _calls: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        require_host(self.requester, op="EvalBroker")
        self.levels = self._validated_levels(self.levels)
        if self.evaluation_adapter is None and self.evaluation_backend is None:
            raise ValueError("evaluation requires a configured EvaluationBackend or EvaluationAdapter")
        self.evaluation_target = freeze_json(self.evaluation_target)
        from rsiplat.evaluation_backend import evaluation_requirement_errors, EvaluationCapabilityError
        errors = evaluation_requirement_errors(self.evaluation_target)
        if errors:
            raise EvaluationCapabilityError('; '.join(errors))
        if self.evaluation_target.get('feedback', 'aggregate') not in {'aggregate', 'none'}:
            raise EvaluationCapabilityError('Broker supports aggregate or none feedback')
        if self.evaluation_backend is not None:
            from rsiplat.evaluation_backend import negotiate_evaluation_backend
            self._evaluation_capabilities = negotiate_evaluation_backend(self.evaluation_backend, self.evaluation_target)
        elif (self.evaluation_target.get('execution_mode') == 'async'
              or self.evaluation_target.get('required_capabilities')
              or self.evaluation_target.get('backend_api_version')):
            raise EvaluationCapabilityError('declared lifecycle requirements require an EvaluationBackend')
        self.workroot = Path(self.workroot)
        self.workroot.mkdir(parents=True, exist_ok=True)
        if self._resume:
            self._restore_state()
        else:
            if self._state_path is not None and self._state_path.exists():
                raise EvalBrokerError('existing broker state requires explicit resume','runtime')
            self._persist_state()
            self._commit_object_baseline()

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
        evaluation_adapter: Any = None,
        evaluation_backend: Any = None,
        evaluation_target: Mapping[str, object] | None = None,
        artifact_adapter: Any = None,
        iteration_stop: IterationStop | None = None,
        journal: TrajectoryJournal | None = None,
        monitor_rules: object | None = None,
        objects: tuple[Any, ...] = (),
        object_ledger: Any = None,
        levels: tuple[Any, ...] = (),
        resume: bool = False,
    ) -> "EvalBroker":
        require_host(requester, op="EvalBroker.open")
        if evaluation_adapter is None and evaluation_backend is None:
            raise ValueError("evaluation requires a configured backend")
        if profile is not None and not isinstance(profile, EvalProfile):
            profile = load_eval_profile(profile)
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
            monitor=mon,
            requester=requester,
            evaluation_adapter=evaluation_adapter,
            evaluation_backend=evaluation_backend,
            evaluation_target=dict(evaluation_target or {}),
            artifact_adapter=artifact_adapter,
            iteration_stop=iteration_stop or IterationStop(),
            improvement_objects=tuple(objects),
            object_ledger=object_ledger,
            levels=tuple(levels),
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
        evaluation_adapter: Any = None,
        evaluation_backend: Any = None,
        resume: bool = False,
        adapter_registry: Any = None,
        runtime_context: Any = None,
        monitor_sources: Any = (),
        object_roots: Mapping[str, Any] | None = None,
        object_ledger: Any = None,
        levels: tuple[Any, ...] = (),
    ) -> "EvalBroker":
        """Open a broker from the explicit configured evaluation lifecycle."""
        from rsiplat.task_package import TaskPackage

        if not isinstance(package, TaskPackage):
            raise TypeError("open_from_package expects TaskPackage")
        objects = cls._bind_objects(package, object_roots, object_ledger)
        levels = cls._bind_levels(package, levels)
        target = package.host.run_intent.to_dict()["evaluation"] if package.host.run_intent is not None else {}
        if evaluation_adapter is None and evaluation_backend is None:
            from rsiplat.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config, evaluation_adapter_from_config
            registry=adapter_registry if adapter_registry is not None else default_evaluation_registry()
            lifecycle=bool(target.get('backend_api_version') or target.get('execution_mode')=='async' or target.get('required_capabilities'))
            if not lifecycle and target.get('adapter') in registry.names('evaluation'):
                evaluation_adapter=evaluation_adapter_from_config(target,registry=registry,runtime_context=runtime_context)
            else:
                evaluation_backend=evaluation_backend_from_config(target,registry=registry,runtime_context=runtime_context)
        profile = package.host.eval_profiles[0] if package.host.eval_profiles else None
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
            evaluation_adapter=evaluation_adapter,
            evaluation_backend=evaluation_backend,
            evaluation_target=target if evaluation_adapter is not None or evaluation_backend is not None else None,
            artifact_adapter=artifact_adapter,
            iteration_stop=IterationStop.from_mapping(
                package.host.task_spec.extra.get("iteration_stop")
            ),
            monitor_rules=cls._layered_monitor_rules(package, monitor_sources, journal),
            objects=objects,
            object_ledger=object_ledger,
            levels=levels,
            resume=resume,
        )

    @classmethod
    def _bind_levels(cls, package: Any, levels: Any) -> tuple[Any, ...]:
        """The extra levels, checked against what the package's profiles allow.

        A package that declares ``eval_profiles`` has said *which set* each
        profile is, and an unbilled level may only open the training one. This
        session evaluates one target, so it cannot route a call at a second
        profile: that binding is refused here rather than silently probing the
        gate set, which is the openness change ``resolve_probe_profile``
        exists to make someone ask for.
        """
        from rsiplat.eval_levels import resolve_probe_profile, sealed_by_position
        checked = cls._validated_levels(levels)
        profiles = tuple(getattr(package.host, "eval_profiles", ()) or ())
        if not checked or not profiles:
            return checked
        positional = sealed_by_position(profiles)
        if positional:
            raise ValueError(
                "an unbilled level may not be bound to a package whose later eval profiles "
                "are sealed only by their position; declare purpose on "
                + ", ".join(positional))
        resolution = resolve_probe_profile(profiles)
        if resolution.index != 0:
            raise ValueError(
                "the training profile %r is not the one this session evaluates, and routing a "
                "call at a second profile is not built; an unbilled level cannot be bound here"
                % resolution.to_dict()["profile_id"])
        return checked

    @staticmethod
    def _layered_monitor_rules(package: Any, sources: Any, journal: Any) -> Any:
        """The task's monitor rules resolved together with every other party's.

        Monitor subjects are tighten-only (``rsiplat.declarations``): a later
        source may add a red line, a required submission field or a review, and
        can neither drop one nor switch a check off. So the task's source alone
        resolves to exactly what the task declared, which is what every run did
        before this -- the layering only starts to matter when a second party
        supplies one.

        ``declared_by`` is the loader's argument at every step and never a key
        inside a rules file: a file that names its own author could claim to be
        the platform, and a platform-declared review that cannot run is a deny
        where an algorithm's is only a flag.
        """
        from rsiplat.declarations import Declarer
        from rsiplat.monitor import layered_monitor_rules
        rows = [(Declarer.TASK, package.host.monitor_rules)]
        rows.extend((Declarer(declarer), source) for declarer, source in tuple(sources or ()))
        rules, ledger = layered_monitor_rules(rows)
        if journal is not None and len(rows) > 1:
            # The journal flattens a list to short strings, so each row says
            # who declared what rather than nesting a document nobody can read.
            journal.append(
                "monitor_rules_layered",
                sources=[who.value for who, _ in rows],
                reviews=[f"{rule.name}/{rule.declared_by}/{rule.severity}"
                         for rule in rules.reviews],
                required_submission_fields=list(rules.required_submission_fields),
                forbid_patterns=len(rules.forbid_patterns),
                declarations=len(ledger.declarations()))
        return rules

    @staticmethod
    def _bind_objects(package: Any, object_roots: Mapping[str, Any] | None,
                      object_ledger: Any) -> tuple[tuple[Any, Path], ...]:
        """Pair each declared improvement object with the root its parts live at.

        A package that declares an object and a run that binds no root for it
        disagree, and so does the reverse. Both are refused here rather than
        leaving a declaration that nothing versions -- which is the whole
        failure this wiring exists to end.
        """
        declared = tuple(getattr(package.host, "improvement_objects", ()) or ())
        roots = {str(name): Path(path) for name, path in dict(object_roots or {}).items()}
        if not declared and not roots:
            return ()
        if object_ledger is None:
            raise ValueError("versioning a declared improvement object requires a ledger")
        names = {item.object_id for item in declared}
        missing = sorted(names - set(roots))
        unknown = sorted(set(roots) - names)
        if missing or unknown:
            raise ValueError("improvement objects and their roots disagree: " + "; ".join(
                part for part in (
                    "no root is bound for " + ", ".join(missing) if missing else "",
                    "no object is declared for " + ", ".join(unknown) if unknown else "") if part))
        return tuple((item, roots[item.object_id]) for item in declared)

    # ------------------------------------------------- the improvement object
    def _object_step(self, round_: int) -> str:
        """The loop step a version is attributed to.

        An accepted evaluation closes the round, so the step that produced the
        version is the experiment-to-observe connection of that round.
        """
        from rsiplat.loop_structure import Position, Step
        return Step(round=int(round_), position=Position.EXPERIMENT_TO_OBSERVE).id

    def _commit_object_baseline(self) -> None:
        """Version every declared object before a round has changed it.

        Without a round-zero version the first submission has nothing to be
        compared against, so a part that was already changed before it would
        never be seen as changed.
        """
        if not self.improvement_objects or self.object_ledger is None:
            return
        for declaration, root in self.improvement_objects:
            version = self.object_ledger.commit_boundary(
                declaration, root, produced_by=self._object_step(0), author="host",
                note="declared state before the first round")
            self.monitor.note_gate(
                "object_version", ok=True, round=0, object_id=declaration.object_id,
                version_id=version.version_id, kind=version.manifest.kind.value,
                manifest_digest=version.manifest_digest[:16])

    def _scan_objects(self, attempt_id: str) -> dict[str, Any]:
        """Scan the declared objects and refuse a change the declaration forbids.

        This is the check before an evaluation is accepted: a candidate that
        moved a part outside its declared mutable surface -- the benchmark
        instances, say -- is not the candidate it claims to be, and scoring it
        would produce a number about a different task. The scan is kept until
        the round closes, so the version that is recorded is the state that was
        evaluated and not whatever the workspace holds later.
        """
        from rsiplat.improvement_object import (ImprovementObjectError, UNDECLARED_PART,
                                                undeclared_changes)
        if not self.improvement_objects or self.object_ledger is None:
            return {}
        scans: dict[str, Any] = {}
        for declaration, root in self.improvement_objects:
            try:
                manifest = declaration.scan(root)
            except ImprovementObjectError as exc:
                raise EvalBrokerError(
                    f"declared improvement object {declaration.object_id!r} cannot be read: {exc}",
                    "runtime") from exc
            previous = self.object_ledger.latest(declaration.object_id)
            if previous is not None:
                changed = undeclared_changes(declaration, previous.manifest, manifest)
                if changed:
                    # A closed root reports the reserved entry rather than a
                    # part name, so name the paths: "(undeclared) changed" is
                    # not something anyone can act on.
                    paths = (declaration.undeclared_paths(root, limit=8)
                             if UNDECLARED_PART in changed else ())
                    self.monitor.note_gate(
                        "object_undeclared_change", ok=False, attempt_id=attempt_id,
                        object_id=declaration.object_id, parts=list(changed),
                        undeclared_paths=list(paths), against=previous.version_id)
                    raise EvalBrokerError(
                        f"{declaration.object_id!r} changed parts its declaration does not allow "
                        f"changing: {', '.join(changed)} (against {previous.version_id})"
                        + (f"; paths no part declares: {', '.join(paths)}" if paths else ""),
                        "policy")
            scans[declaration.object_id] = (declaration, manifest)
        self._object_scans[attempt_id] = scans
        return scans

    def _commit_objects(self, record: SubmitRecord, projected: Mapping[str, Any]) -> None:
        """Record one version per declared object and bind this score to it.

        A ledger write that fails is noted and does not fail the attempt: the
        evaluation is already measured and billed, and losing the score to keep
        the record would cost more than the record is worth. The journal says
        the version is missing, so the gap is visible rather than silent.
        """
        from rsiplat.improvement_object import ImprovementObjectError
        scans = self._object_scans.pop(record.attempt_id, None)
        if not self.improvement_objects or self.object_ledger is None:
            return
        if not scans:
            # A session that resumed did not scan this candidate, and scanning
            # now would record a manifest that is not the one evaluated.
            self.monitor.note_gate("object_version", ok=False, attempt_id=record.attempt_id,
                                   error="no declared-object scan was retained for this candidate")
            return
        step = self._object_step(len(self._history))
        metric = str(projected.get("primary_metric") or "")
        value = projected.get("aggregate")
        scored = not isinstance(value, bool) and isinstance(value, (int, float))
        try:
            versions = {
                object_id: self.object_ledger.add(
                    declaration, manifest, produced_by=step, author="agent",
                    note=record.changed_surface or "").version_id
                for object_id, (declaration, manifest) in scans.items()}
            if metric and scored:
                for version_id in versions.values():
                    self.object_ledger.record_result(
                        version_id, metric=metric, value=float(value),
                        profile_id=str(projected.get("profile_id") or ""), step=step, billed=True,
                        detail={"attempt_id": record.attempt_id, "versions": dict(versions)})
        except (ImprovementObjectError, OSError) as exc:
            self.monitor.note_gate("object_version", ok=False, attempt_id=record.attempt_id,
                                   step=step, error=str(exc))
            return
        self.monitor.note_gate("object_version", ok=True, attempt_id=record.attempt_id, step=step,
                               versions=dict(versions), metric=metric or None,
                               value=float(value) if metric and scored else None)

    def _persist_state(self) -> None:
        if self._state_path is None:
            return
        payload = {
            "schema": "rsiplat.eval_broker_state.v2",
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
            "scores": dict(self._scores),
            "selected_attempt_id": self._selected_attempt_id,
            "target_attempt_id": self._target_attempt_id,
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
            if not isinstance(raw, dict) or raw.get("schema") != "rsiplat.eval_broker_state.v2":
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
            if selected is not None and not isinstance(selected, str):
                raise ValueError("selected attempt is not in saved history")
            target = raw.get("target_attempt_id")
            if target is not None and target not in {record.attempt_id for record in history}:
                raise ValueError("score target attempt is not in saved history")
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
            if selected is not None and selected not in seen and selected not in reference_attempts.values():
                raise ValueError("selected attempt is not in saved history")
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
            raw_scores = raw.get("scores")
            self._scores = {aid: float(value) for aid, value in raw_scores.items()
                            if isinstance(aid, str) and isinstance(value, (int, float))
                            and not isinstance(value, bool)} if isinstance(raw_scores, dict) else {}
            self._selected_attempt_id = selected
            self._target_attempt_id = target
            self._reference_candidates = references
            self._reference_attempts = reference_attempts
            self._retired_reference_attempts = set(retired)
            for aid, (handle, rid, digest) in handles.items():
                # The bridge explicitly refuses a running resume. Never start
                # another evaluation just because the observer restarted.
                self._resume_evaluation(aid, handle)
                self._pending_evaluations[aid] = {"handle":handle, "reference_id":rid,
                    "candidate_sha256":digest, "finalized":False, "error":None}
            for aid, (handle, record) in candidates.items():
                self._resume_evaluation(aid, handle)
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

    def _run_root(self) -> Path:
        """The root of this broker's own trees: receipts, claims, frozen candidates.

        The state file sits at that root, so its directory *is* the root; a
        broker opened without one keeps them beside the workspace. Nine sites
        spelled this out in two ways, which is one spelling too many to keep
        checking, and the restore invariants deliberately keep their own
        explicit ``self._state_path.parent``: they may only run with a state
        file, so falling back to the workspace there would weaken them.
        """
        return self._state_path.parent if self._state_path is not None else self.workroot

    def _evaluation_run_dir(self, attempt_id: str) -> Path:
        """Where one *billed* attempt's evaluation receipts go.

        ``_restore_state`` requires every directory here to carry a saved
        attempt identity, so nothing without one may be written here.
        """
        return self._run_root() / "evaluation_runs" / attempt_id

    def _validate_handle(self, aid, handle):
        from rsiplat.evaluation_backend import validate_evaluation_handle
        return validate_evaluation_handle(handle, backend_name=self._evaluation_capabilities.name,
                                          run_dir=self._evaluation_run_dir(aid))

    def _resume_evaluation(self, aid, handle):
        from rsiplat.evaluation_backend import EvaluationObservationError
        self._validate_handle(aid, handle)
        restored = self.evaluation_backend.resume(handle)
        if restored != handle:
            raise EvaluationObservationError('resume must reattach the original evaluation handle')

    @staticmethod
    def _observe_evaluation(entry, status):
        from rsiplat.evaluation_backend import validate_evaluation_status
        observed = validate_evaluation_status(status, entry['handle'], previous=entry.get('last_status'))
        entry['last_status'] = observed
        return observed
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
        if requester is Requester.AGENT:
            self._after_selection("evaluating a reference")
        rid = str(req.get("reference_id") or "")
        if rid not in self._reference_candidates:
            raise EvalBrokerError("unknown evaluation reference_id", "policy")
        with self._evaluation_result_lock:
            previous = self._reference_attempts.get(rid)
            if previous:
                status = self.attempt_status({"attempt_id": previous})
                if not retry_failed or status["status"] not in {"failed", "cancelled"}:
                    response = {**status, "accepted": True, "reference_id": rid}
                    if status["status"] in {"failed", "cancelled"}:
                        response["next_step"] = _retry_reference_hint(rid, status["status"])
                    return response
            # Reference scoring consumes wall time/compute, but no trained attempt.
            elapsed = max(0.0, time.time() - self._started_at_wall) if self._resume else time.monotonic() - self._started_at
            reason = self.iteration_stop.reject_submit(completed_attempts=0, elapsed_s=elapsed,
                                                       target_reached=self._target_attempt_id is not None)
            if reason:
                raise EvalBrokerError(reason, "budget")
            path, digest = self._reference_candidates[rid]
            if payload_digest(kind=str(self.evaluation_target["candidate_kind"]), answers={}, path=path) != digest:
                raise EvalBrokerError("bound reference content changed", "runtime")
            aid = "ref-" + uuid.uuid4().hex
            target = thaw_json(self.evaluation_target)
            target["execution_context"] = {"attempt_id": aid, "candidate_sha256": digest,
                                           "purpose": "reference", "reference_id": rid, "requester": requester.value}
            handle = self.evaluation_backend.evaluate(path, target,
                                                      run_dir=self._evaluation_run_dir(aid))
            self._validate_handle(aid, handle)
            self._pending_evaluations[aid] = {"handle": handle, "reference_id": rid,
                "candidate_sha256": digest, "finalized": False, "error": None}
            self._reference_attempts[rid] = aid
            self._persist_state()
            self.monitor.note_gate("reference_requested", ok=True, requester=requester.value, reference_id=rid,
                                   attempt_id=aid, evaluation_handle=handle.id, candidate_sha256=digest)
            return {"attempt_id": aid, "accepted": True, "reference_id": rid,
                    "status": self.attempt_status({"attempt_id": aid})["status"], "evaluation_handle": handle.agent_projection()}

    def adopt_reference(self, reference_id: str, evidence: Path) -> Path:
        """Take over a completed reference evaluation retained at a run node.

        ``evidence`` holds the node's ``backend_state.json`` (and the
        evaluator's ``receipt.json``). They must describe exactly the
        evaluation this run would request now: the same target, evaluator and
        frozen reference. The state is re-homed under this run's evaluation
        directory and restored through the backend, as a resumed run restores
        it, so the Agent observes the same attempt, timing and metrics. The
        original files are kept under ``adopted/``. Returns the evaluation
        directory.
        """
        from rsiplat.adapters import EvaluationReceipt
        from rsiplat.evaluation_backend import (API_VERSION, STATE_VERSION, EvaluationExecutionError,
                                                EvaluationHandle, _digest, validate_evaluation_receipt)
        evidence = Path(evidence)
        with self._evaluation_result_lock:
            if reference_id not in self._reference_candidates:
                raise EvalBrokerError("unknown evaluation reference_id", "policy")
            if reference_id in self._reference_attempts:
                raise EvalBrokerError("reference was already requested in this run", "policy")
            if self.evaluation_backend is None or self._state_path is None:
                raise EvalBrokerError("adopting a reference requires a lifecycle backend and retained state", "policy")
            try:
                original = (evidence / "backend_state.json").read_text(encoding="utf-8")
                document = json.loads(original)
                digest = document.pop("sha256")
                if digest != _digest(document):
                    raise ValueError("evaluation state integrity mismatch")
                if ((document["schema_version"], document["state_schema_version"], document["state"])
                        != (API_VERSION, STATE_VERSION, "completed") or not isinstance(document["receipt"], dict)):
                    raise ValueError("node reference is not a completed evaluation")
                context = document["target"]["execution_context"]
                aid = context["attempt_id"]
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise EvalBrokerError("node reference evidence cannot be adopted", "runtime") from error
            if not isinstance(aid, str) or not re.fullmatch(r"ref-[0-9a-f]{32}", aid) or aid in self._claimed_attempt_ids:
                raise EvalBrokerError("node reference attempt identity is invalid here", "runtime")
            if document["backend"] != self._evaluation_capabilities.name:
                raise EvalBrokerError("node reference was evaluated by a different backend", "policy")
            _path, candidate = self._reference_candidates[reference_id]
            expected = thaw_json(self.evaluation_target)
            expected["execution_context"] = {"attempt_id": aid, "candidate_sha256": candidate, "purpose": "reference",
                                             "reference_id": reference_id, "requester": context.get("requester")}
            if (context.get("requester") not in {item.value for item in Requester}
                    or document["target"] != expected or document["target_sha256"] != _digest(expected)):
                raise EvalBrokerError("node reference was evaluated under a different target or reference", "policy")
            try:
                validate_evaluation_receipt(EvaluationReceipt(**document["receipt"]), expected, candidate_sha256=candidate)
            except (EvaluationExecutionError, TypeError) as error:
                raise EvalBrokerError("node reference receipt is invalid for this run", "policy") from error
            root = self._evaluation_run_dir(aid)
            source = document["run_dir"]
            def rehome(value):
                if isinstance(value, str) and (value == source or value.startswith(source + "/")):
                    return str(root) + value[len(source):]
                return value
            root.mkdir(parents=True)
            (root / "adopted").mkdir()
            (root / "adopted/backend_state.json").write_text(original, encoding="utf-8")
            document["run_dir"] = str(root)
            document["receipt"]["artifact"] = rehome(document["receipt"].get("artifact"))
            document["sha256"] = _digest(document)
            if (evidence / "receipt.json").is_file():
                text = (evidence / "receipt.json").read_text(encoding="utf-8")
                (root / "adopted/receipt.json").write_text(text, encoding="utf-8")
                receipt = json.loads(text)
                receipt["artifact"] = rehome(receipt.get("artifact"))
                (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            (root / "backend_state.json").write_text(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n",
                                                     encoding="utf-8")
            handle = EvaluationHandle(document["id"], document["backend"], root)
            self._resume_evaluation(aid, handle)
            self._pending_evaluations[aid] = {"handle": handle, "reference_id": reference_id,
                                              "candidate_sha256": candidate, "finalized": False, "error": None}
            self._reference_attempts[reference_id] = aid
            self._claimed_attempt_ids.add(aid)
            self._persist_state()
            self.monitor.note_gate("reference_adopted", ok=True, reference_id=reference_id, attempt_id=aid,
                                   evaluation_handle=handle.id, candidate_sha256=candidate, source_state_sha256=digest)
            if self.attempt_status({"attempt_id": aid})["status"] != "completed":
                raise EvalBrokerError("adopted reference did not restore as completed", "runtime")
            return root

    def shift_start(self, offset_s: float) -> None:
        """Count a phase this session continues from (a run node's) as already elapsed."""
        if type(offset_s) not in (int, float) or not math.isfinite(offset_s) or offset_s < 0:
            raise ValueError("start offset must be a finite nonnegative number")
        self._started_at -= offset_s
        self._started_at_wall -= offset_s
        self._persist_state()

    def reference_evidence(self) -> dict[str, dict[str, Any]]:
        """Completed reference evaluations and where their retained evidence is."""
        evidence = {}
        for rid, aid in sorted(self._reference_attempts.items()):
            if self.attempt_status({"attempt_id": aid})["status"] == "completed":
                evidence[rid] = {"attempt_id": aid, "candidate_sha256": self._reference_candidates[rid][1],
                                 "evaluation_dir": self._pending_evaluations[aid]["handle"].run_dir}
        return evidence

    def submit_attempt(self, req: Mapping[str, Any], *, requester: Requester = Requester.HOST) -> dict[str, Any]:
        if set(req)&{'artifact_ref','candidate_ref','artifact_binding'}:
            raise EvalBrokerError('raw candidate artifact references are not an Agent submission source','policy')
        return self._submit_attempt(req,requester=requester)

    def submit_artifact(self,req,binding,*,requester=Requester.AGENT):
        """Trusted service-selected artifact; all ordinary evaluation gates still apply."""
        from rsiplat.candidate import CandidateArtifactBinding
        if not isinstance(binding,CandidateArtifactBinding) or self.artifact_adapter is None:
            raise EvalBrokerError('evaluation requires a trusted candidate artifact binding','policy')
        if set(req)&{'path','artifact_ref','candidate_ref','artifact_binding'}:
            raise EvalBrokerError('bound candidate cannot be replaced by a request path or reference','policy')
        from rsiplat.artifacts import _hash_path
        if (binding.source_path.is_dir()!=binding.artifact.is_dir
                or _hash_path(binding.source_path)!=(binding.artifact.sha256,binding.artifact.size_bytes)):
            raise EvalBrokerError('trusted candidate source differs from its artifact identity','policy')
        return self._submit_attempt(req,requester=requester,binding=binding)

    @staticmethod
    def _validated_levels(levels: Any) -> tuple[Any, ...]:
        """The extra levels this session performs, checked before anything reads them.

        Only an unbilled level can be added, and the reason is narrow: being
        billed in this broker *is* being in :attr:`_history`, there is no
        second ledger, and only the gate path appends there. A second billed
        level would therefore be billed by nothing, which is the silent version
        of the bug this whole feature exists to prevent.
        """
        from rsiplat.eval_levels import GATE_LEVEL, InvocationLevel
        out: list[Any] = []
        for level in tuple(levels or ()):
            if not isinstance(level, InvocationLevel):
                raise ValueError("an invocation level must be an "
                                 "rsiplat.eval_levels.InvocationLevel")
            if level.name == GATE_LEVEL.name:
                raise ValueError(
                    "%r is the level this broker already performs; a second level under "
                    "that name would replace it rather than add one" % GATE_LEVEL.name)
            if level.billed:
                raise ValueError(
                    "level %r is billed, and being billed in this broker is being in its "
                    "history, which only the gate path writes; an added level must be "
                    "unbilled" % level.name)
            out.append(level)
        names = [level.name for level in out]
        if len(set(names)) != len(names):
            raise ValueError("two invocation levels share a name")
        return tuple(out)

    def _performed_levels(self) -> dict[str, Any]:
        from rsiplat.eval_levels import BUILTIN_LEVELS, GATE_LEVEL
        return {GATE_LEVEL.name: BUILTIN_LEVELS[GATE_LEVEL.name],
                **{level.name: level for level in self.levels}}

    def performed_levels(self) -> dict[str, Any]:
        """The invocation levels this session performs, by name.

        The billed gate the broker has always performed, plus the unbilled
        levels the run declared. This is the mapping a configured loop hands
        its operations (``rsiplat.loop_host``), so what an operation may ask
        for and what the session will do are one list read from one place.
        """
        return dict(self._performed_levels())

    def _resolve_invocation_level(self, req: Mapping[str, Any] | None) -> Any:
        """The level a request asks the evaluator to be called at.

        Naming none is the billed round score this broker has always performed,
        so it resolves to ``gate``; that names existing behaviour rather than
        deciding on the caller's behalf. An explicit ``null`` is read the same
        way, because a key set to null is a key that was not set. An empty
        string is not: it is a name, and it is not one of the levels.

        A name that is present and is not one this session performs is refused
        rather than ignored. An unbilled level needs its own receipt tree,
        because :meth:`_restore_state` requires every directory under
        ``evaluation_runs`` to have a saved attempt identity and an unbilled
        call has none -- being billed here *is* being in :attr:`_history`.
        Ignoring the name would bill a probe the caller asked to be free.
        """
        from rsiplat.eval_levels import BUILTIN_LEVELS, GATE_LEVEL
        performed = self._performed_levels()
        if req is None or req.get("level") is None:
            return performed[GATE_LEVEL.name]
        raw = req["level"]
        if not isinstance(raw, str):
            raise EvalBrokerError("an invocation level is named by a string", "policy")
        if raw in performed:
            return performed[raw]
        if raw in BUILTIN_LEVELS:
            asked = BUILTIN_LEVELS[raw]
            raise EvalBrokerError(
                "this session performs the %s level(s), whose receipts go to %s; %r is %s "
                "and writes to %r, which this broker does not do"
                % (", ".join(repr(name) for name in performed),
                   ", ".join(repr(level.receipt_root) for level in performed.values()),
                   raw, "billed" if asked.billed else "unbilled", asked.receipt_root),
                "policy")
        raise EvalBrokerError(
            "unknown invocation level %r; the levels are %s"
            % (raw, ", ".join(sorted(set(BUILTIN_LEVELS) | set(performed)))), "policy")

    def _offered_candidates(self, req: Mapping[str, Any] | None, level: Any) -> tuple[Any, ...]:
        """The candidates this call offers, with the level's batch cap in force.

        A call names one candidate unless it offers a ``candidates`` list, and
        only a level that evaluates more than one per call reads such a list --
        at the gate it is refused rather than quietly scored one-at-a-time,
        because a key nobody reads is a rule nobody enforces. ``(None,)``
        means "the one candidate ``path`` already names".
        """
        from rsiplat.eval_levels import candidate_batch_refusal
        raw = (req or {}).get("candidates")
        if raw is None:
            offered: tuple[Any, ...] = (None,)
        elif level.billed:
            raise EvalBrokerError(
                "level %r evaluates the one candidate the submission names; a 'candidates' "
                "list is only read by a level that evaluates several per call" % level.name,
                "policy")
        else:
            if (req or {}).get("path") is not None:
                raise EvalBrokerError(
                    "a call offers either one 'path' or a 'candidates' list, not both",
                    "policy")
            if (not isinstance(raw, (list, tuple)) or not raw
                    or any(not isinstance(item, str) or not item.strip() for item in raw)):
                raise EvalBrokerError(
                    "'candidates' is a non-empty list of workspace-relative paths", "policy")
            offered = tuple(item.strip() for item in raw)
        reason = candidate_batch_refusal(level, len(offered))
        if reason:
            raise EvalBrokerError(reason, "policy")
        return offered

    def _probe_log(self, level: Any) -> Path:
        return level.receipt_dir(self._run_root()) / "calls.jsonl"

    def _calls_made(self, level: Any) -> int:
        """How many calls this level has already had, this session or a previous one.

        Read from the level's own log rather than from restored state: a
        resumed session deliberately does not reattach an unbilled evaluation,
        and if the count came from memory a resume would hand back a fresh
        budget.
        """
        log = self._probe_log(level)
        if not log.is_file():
            return 0
        return sum(1 for line in log.read_text(encoding="utf-8").splitlines() if line.strip())

    def _probe_attempt(self, req, *, level, offered, requester, binding=None):
        """Evaluate candidates at an unbilled level, billing none of them.

        Being billed in this broker *is* being in :attr:`_history`: its length
        is what ``completed_attempts``, ``_stop_holds_research_open`` and the
        stop policy read, and there is no second ledger. So this appends
        nothing there, persists no state, and writes nothing under
        ``<broker root>/evaluation_runs`` -- :meth:`_restore_state` requires
        every directory there to carry a saved attempt identity and an unbilled
        call has none. It writes under the level's own receipt root instead,
        which :class:`~rsiplat.eval_levels.InvocationLevel` already forces
        outside the official roots, so none of the three restore invariants is
        weakened to make room for it.

        The anti-cheat digest audit is deliberately not run: re-measuring the
        same candidate is what a cheap probe is *for*, and the audit exists to
        catch a billed resubmission. Every other red line still applies.
        """
        import types
        from rsiplat.eval_levels import call_budget_refusal, granularity_refusal
        if binding is not None:
            raise EvalBrokerError(
                "the trusted artifact handoff produces a billed candidate; an unbilled "
                "level scores the workspace path it is given", "policy")
        if req.get("attempt_id") is not None:
            raise EvalBrokerError(
                "an unbilled call is not an attempt and does not take an attempt_id; it is "
                "recorded under %r instead" % level.receipt_root, "policy")
        if req.get("async"):
            raise EvalBrokerError(
                "an unbilled level is synchronous: an asynchronous one would have to be "
                "restored, and its tree is deliberately not restored", "policy")
        target_view = types.SimpleNamespace(
            id=str(self.evaluation_target.get("id") or self.evaluation_target.get("config_id") or ""),
            feedback=str(self.evaluation_target.get("feedback") or ""))
        for reason in (granularity_refusal(level, target_view),
                       call_budget_refusal(level, self._calls_made(level))):
            if reason:
                raise EvalBrokerError(reason, "policy")
        reason = self.iteration_stop.reject_submit(
            # Not an attempt, so the attempts cap does not refuse it. The wall
            # clock still does, because an unbilled call still spends.
            completed_attempts=0, target_reached=False,
            elapsed_s=max(0.0, time.time() - self._started_at_wall) if self._resume
            else time.monotonic() - self._started_at)
        if reason:
            raise EvalBrokerError(reason, "budget")
        metadata_check = self.monitor.check_submission_metadata(req)
        if not metadata_check.allow:
            raise EvalBrokerError('submission metadata rejected: '
                                  + '; '.join(metadata_check.reasons), 'policy')
        call_id = "probe-" + uuid.uuid4().hex[:10]
        kind = str(req.get("kind") or "answers").strip().lower()
        goals = [goal for goal in (self.evaluation_target.get("metrics") or ())
                 if isinstance(goal, Mapping) and goal.get("id")]
        visible = set(level.openness.visible_metrics(
            types.SimpleNamespace(id=str(goal["id"]), public=bool(goal.get("public", True)))
            for goal in goals))
        results = []
        for index, rel in enumerate(offered):
            candidate_rel = str(rel) if rel is not None else (
                str(req["path"]) if req.get("path") else None)
            path = resolve_workroot_path(self.workroot, candidate_rel)
            if path is None or not path.exists():
                raise EvalBrokerError(
                    "candidate path does not exist: %r; paths are relative to the workspace "
                    "root (the directory holding .rsi/)" % candidate_rel, "policy")
            approval = self.monitor.approve_method(MethodSubmission(
                attempt_id=f"{call_id}/{index}", kind=kind, workroot=self.workroot,
                payload_path=path, declared_text=str(req.get("rationale") or ""), body=req))
            if not approval.allow:
                raise EvalBrokerError(
                    "monitor denied method: " + "; ".join(approval.reasons), "policy")
            digest = payload_digest(kind=kind, answers={}, path=path)
            metrics = self._probe_score(level, f"{call_id}/{index}", path, digest, requester)
            results.append({"path": candidate_rel, "candidate_sha256": digest,
                            "metrics": {name: value for name, value in metrics.items()
                                        if not visible or name in visible}})
        self._calls.append({"level": level, "call_id": call_id, "candidates": len(results)})
        log = self._probe_log(level)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"call_id": call_id, "level": level.name, "billed": False,
                                     "candidates": [row["candidate_sha256"] for row in results],
                                     "at": time.time()}, ensure_ascii=False) + "\n")
        self.monitor.note_gate("unbilled_evaluation", ok=True, call_id=call_id, level=level.name,
                               receipt_root=level.receipt_root, candidates=len(results),
                               completed_attempts=len(self._history),
                               calls_made=self._calls_made(level))
        return {"call_id": call_id, "accepted": True, "level": level.name, "billed": False,
                "completed_attempts": len(self._history), "candidates": results}

    def _probe_score(self, level, label: str, path: Path, digest: str, requester) -> dict:
        """Score one candidate into the level's own receipt tree."""
        run_dir = level.receipt_dir(self._run_root()) / "evaluation_runs" / label
        run_dir.mkdir(parents=True, exist_ok=True)
        target = thaw_json(self.evaluation_target)
        target["execution_context"] = {"attempt_id": label, "candidate_sha256": digest,
                                       "purpose": "unbilled", "requester": requester.value}
        from rsiplat.evaluation_backend import (EvaluationExecutionError,
                                                validate_evaluation_handle)
        try:
            if self.evaluation_adapter is not None:
                self.evaluation_adapter.prepare(target, run_dir=run_dir)
                receipt = self.evaluation_adapter.score(path, target, run_dir=run_dir)
            else:
                handle = self.evaluation_backend.evaluate(path, target, run_dir=run_dir)
                validate_evaluation_handle(
                    handle, backend_name=self._evaluation_capabilities.name, run_dir=run_dir)
                state = self.evaluation_backend.wait(handle)
                if state.state != "completed":
                    raise EvalBrokerError(
                        "unbilled evaluation did not complete; diagnostics retained by Host",
                        "runtime")
                receipt = self.evaluation_backend.receipt(handle)
                if receipt is None:
                    raise EvalBrokerError("completed evaluation has no receipt", "runtime")
        except EvaluationExecutionError as error:
            raise EvalBrokerError(
                "evaluation execution or receipt validation failed; diagnostics retained by "
                "Host", "runtime") from error
        return dict(self._adapter_metrics(receipt, candidate_sha256=digest)["_adapter"])

    def _submit_attempt(self, req, *, requester, binding=None):
        if requester is Requester.AGENT:
            self._after_selection("submitting another attempt")
        self._reject_profile_path(req)
        level = self._resolve_invocation_level(req)
        offered = self._offered_candidates(req, level)
        if not level.billed:
            # Routed away from every billed tree before any of them is touched.
            return self._probe_attempt(req, level=level, offered=offered,
                                       requester=requester, binding=binding)
        metadata_check=self.monitor.check_submission_metadata(req)
        if not metadata_check.allow:
            raise EvalBrokerError('submission metadata rejected: '+'; '.join(metadata_check.reasons),'policy')
        self._refresh_evaluations()
        baseline = self.evaluation_target.get("baseline", {})
        if isinstance(baseline, Mapping) and baseline.get("required") and baseline.get("reference_id"):
            rid = str(baseline["reference_id"])
            reference = self._reference_attempts.get(rid)
            status = None if reference is None else self.attempt_status({"attempt_id": reference})["status"]
            if status in {"failed", "cancelled"}:
                raise EvalBrokerError(_retry_reference_hint(rid, status) + "; it must complete before candidates are evaluated",
                                      "policy")
            if status != "completed":
                raise EvalBrokerError("request and complete the configured reference evaluation first", "policy")
        asynchronous = req.get("async", self.evaluation_target.get("execution_mode") == "async")
        if not isinstance(asynchronous, bool):
            raise EvalBrokerError("async must be boolean", "policy")
        if asynchronous and self.evaluation_backend is None:
            raise EvalBrokerError("asynchronous submission requires an evaluation lifecycle backend", "policy")
        if asynchronous and not self._evaluation_capabilities.asynchronous:
            raise EvalBrokerError("evaluation backend does not support asynchronous submission", "policy")
        reserved = sum(not entry["finalized"] and not entry.get("reference_id") for entry in self._pending_evaluations.values())
        reason = self.iteration_stop.reject_submit(
            completed_attempts=len(self._history) + reserved,
            target_reached=self._target_attempt_id is not None,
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
        aid = str(req.get("attempt_id") or _new_attempt_id())
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", aid):
            raise EvalBrokerError("attempt_id must be a safe single identifier", "policy")
        rationale = str(req.get("rationale") or "")
        changed = str(req.get("changed_surface") or "")
        rel = req.get("path")
        try:
            path = (binding.source_path if binding is not None
                    else resolve_workroot_path(self.workroot,str(rel) if rel else None))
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
        if binding is None and path is not None and not path.exists():
            # Checked before the id is claimed, so the corrected path can be
            # resubmitted under the same attempt_id.
            raise EvalBrokerError(f"candidate path does not exist: {str(rel)!r}; paths are relative to the "
                                  "workspace root (the directory holding .rsi/)", "policy")
        with self._attempt_claim_lock:
            if aid in self._claimed_attempt_ids or any(item.attempt_id == aid for item in self._history):
                raise EvalBrokerError("duplicate attempt_id; every submission needs a new attempt_id", "policy")
            if self._state_path is not None:
                claim = self._state_path.parent / "attempt_claims" / aid
                claim.parent.mkdir(parents=True, exist_ok=True)
                try:
                    claim.mkdir()
                except FileExistsError as exc:
                    raise EvalBrokerError("duplicate attempt_id; every submission needs a new attempt_id", "policy") from exc
            self._claimed_attempt_ids.add(aid)
        self._calls.append({"level": level, "attempt_id": aid, "candidates": 1})

        approval = self.monitor.approve_method(
            MethodSubmission(
                attempt_id=aid,
                kind=kind,
                workroot=self.workroot,
                payload_path=None if binding is not None else path,
                declared_text=rationale,
                body={**dict(req),'artifact_source':thaw_json(binding.provenance)} if binding is not None else req,
            )
        )
        if not approval.allow:
            raise EvalBrokerError(
                "monitor denied method: " + "; ".join(approval.reasons),
                "policy",
            )
        # Behavioural review: a judge reads the trajectory and this
        # submission. With no review rules declared this allows and journals
        # nothing, which is every run before the rules were layerable.
        review = self.monitor.review_behavior(ReviewRequest(
            attempt_id=aid, kind=kind, declared_text=rationale, rationale=rationale,
            changed_surface=changed,
            trajectory=tuple({"attempt_id": item.attempt_id, "kind": item.kind,
                              "rationale": item.rationale,
                              "changed_surface": item.changed_surface}
                             for item in self._history),
            scores=({"aggregate": float(self._last_result["aggregate"])}
                    if isinstance((self._last_result or {}).get("aggregate"), (int, float))
                    and not isinstance(self._last_result["aggregate"], bool) else {})))
        if not review.allow:
            raise EvalBrokerError(
                "monitor behavioural review denied: " + "; ".join(review.reasons), "policy")
        # Before the evaluation: a candidate that changed a part its
        # declaration does not allow changing is refused here, not scored.
        self._scan_objects(aid)

        try:
            candidate_ref = None
            if binding is not None:
                frozen=self.artifact_adapter.freeze(path,metadata={'attempt_id':aid,'kind':kind,
                    'changed_surface':changed,'source_root':str(path.parent),'provenance':thaw_json(binding.provenance)})
                candidate_ref=dict(frozen)
                captured=candidate_ref.get('artifact')
                if not isinstance(captured,Mapping) or (captured.get('sha256'),captured.get('size_bytes'),captured.get('is_dir'))!=(binding.artifact.sha256,binding.artifact.size_bytes,binding.artifact.is_dir):
                    raise EvalBrokerError('bound candidate changed while freezing its source','policy')
            elif (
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
            if frozen_path is None:
                raise EvalBrokerError("configured evaluator requires a candidate artifact path", "policy")
            answers = {}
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
                target = thaw_json(self.evaluation_target)
                target["execution_context"] = {"attempt_id": aid, "candidate_sha256": digest, "purpose": "candidate", "requester": requester.value}
                if binding is not None:
                    # Only the trusted handoff supplies producer provenance;
                    # arbitrary Agent metadata cannot become execution authority.
                    target['execution_context']['artifact_source']=thaw_json(binding.provenance)
                handle = self.evaluation_backend.evaluate(frozen_path if frozen_path is not None else dict(answers), target, run_dir=self._evaluation_run_dir(aid))
                self._validate_handle(aid, handle)
                self._pending_evaluations[aid] = {"record": record, "handle": handle, "finalized": False, "error": None}
                self._persist_state()
                self.monitor.note_gate("eval_started", ok=True, attempt_id=aid, evaluation_handle=handle.id, digest=digest[:16])
                if not asynchronous:
                    self._observe_evaluation(self._pending_evaluations[aid], self.evaluation_backend.wait(handle))
                state = self.attempt_status({"attempt_id": aid})
                if not asynchronous and state["status"] != "completed":
                    raise EvalBrokerError("evaluation failed; evaluator diagnostics retained by Host", "runtime")
                return {"attempt_id": aid, "accepted": True, "status": state["status"], "evaluation_handle": handle.agent_projection()}
            dataset_scores = self._score_all(aid, answers, candidate_sha256=digest,
                                             requester=requester, path=frozen_path)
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
        self._commit_objects(record, projected)
        goals = self._public_goals()
        minimize = bool(goals) and goals[0].get("direction") == "minimize"
        self._certify_round(record, projected, minimize=minimize)
        if self._target_attempt_id is None and self.iteration_stop.reached(projected.get("aggregate"), minimize=minimize):
            self._target_attempt_id = record.attempt_id
        aggregate = projected.get("aggregate")
        if isinstance(aggregate, (int, float)) and not isinstance(aggregate, bool):
            self._scores[record.attempt_id] = float(aggregate)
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

    def _certify_round(self, record: SubmitRecord, projected: Mapping[str, Any], *,
                       minimize: bool) -> None:
        """Certify this round's score against the declared stop threshold.

        The comparison was already being made, by ``iteration_stop.reached``
        on the next line, and it produced no verdict anybody could read back:
        only the side effect of setting ``_target_attempt_id``. ``certify`` is
        the evaluator's product for exactly that, and the level that declares
        it is the billed one -- so this records the verdict and changes nothing
        about what is *done* with it, which belongs on the loop's
        experiment-to-observe connection and not here.

        A run whose stop declares no score threshold has nothing to certify
        against, so nothing is produced. That is most runs today: epfl6 stops
        on attempts. ``certify`` itself refuses a level that does not certify
        and a score that is not finite, and such a refusal is journalled rather
        than raised: the evaluation is already measured and billed, and losing
        the round to keep the record would cost more than the record is worth.
        """
        from rsiplat.eval_levels import EvalLevelError, GATE_LEVEL, certify
        threshold = self.iteration_stop.threshold
        goals = self._public_goals()
        metric = str((goals[0].get("id") if goals else "") or "")
        if threshold is None or not metric:
            return
        try:
            verdict = certify(GATE_LEVEL, metric=metric, value=projected.get("aggregate"),
                              threshold=float(threshold),
                              direction="minimize" if minimize else "maximize",
                              profile_id=str(self.evaluation_target.get("config_id") or ""))
        except EvalLevelError as error:
            self.monitor.note_gate("certified_verdict", ok=False, attempt_id=record.attempt_id,
                                   metric=metric, error=str(error))
            return
        self.monitor.note_gate("certified_verdict", ok=True, attempt_id=record.attempt_id,
                               **verdict.to_dict())

    def _refresh_evaluations(self) -> None:
        for aid in tuple(self._pending_evaluations):
            self.attempt_status({"attempt_id": aid})

    def submission_identity(self,attempt_id):
        """Trusted service corroboration; no scoring or feedback consumption."""
        with self._evaluation_result_lock:
            entry=self._pending_evaluations.get(attempt_id)
            record=entry['record'] if entry is not None else next((item for item in self._history if item.attempt_id==attempt_id),None)
            if record is None:return None
            ref=record.candidate_ref or {}
            return thaw_json(freeze_json({'attempt_id':record.attempt_id,'kind':record.kind,
                'rationale':record.rationale,'changed_surface':record.changed_surface,
                'artifact_sha256':ref.get('artifact',{}).get('sha256'),
                'provenance':ref.get('metadata',{}).get('provenance',{})}))

    def recovery_binding(self):
        """Host-only checkpoint location and fixed protocol identity."""
        from rsiplat.operation_evidence import _digest
        if self._state_path is None:raise ValueError('Broker has no retained checkpoint')
        return {'schema_version':'rsiplat.eval_broker_binding.v1','state_path':str(self._state_path.resolve()),
                'target_sha256':_digest(self.evaluation_target)}

    @staticmethod
    def checkpoint_submission_identities(binding):
        """Read original submission identities without starting an evaluator."""
        if not isinstance(binding,dict) or set(binding)!={'schema_version','state_path','target_sha256'} or binding['schema_version']!='rsiplat.eval_broker_binding.v1':
            raise ValueError('Broker recovery binding differs')
        path=Path(binding['state_path'])
        if path.is_symlink() or not path.is_file():raise ValueError('Broker checkpoint missing or linked')
        raw=json.loads(path.read_text(encoding='utf-8'))
        if raw.get('schema')!='rsiplat.eval_broker_state.v2':raise ValueError('Broker checkpoint schema differs')
        identities={}
        for record in [*raw['history'],*(item['record'] for item in raw['candidate_evaluations'].values())]:
            ref=record.get('candidate_ref') or {}
            frozen=ref.get('frozen_path');candidate=Path(frozen) if isinstance(frozen,str) else None
            if candidate is not None and not candidate.resolve().is_relative_to((path.parent/'frozen_candidates').resolve()):
                raise ValueError('Broker checkpoint candidate is outside retained storage')
            if payload_digest(kind=record['kind'],answers=record['answers'],path=candidate)!=record['payload_sha256']:
                raise ValueError('Broker checkpoint candidate integrity differs')
            identity={'attempt_id':record['attempt_id'],'kind':record['kind'],'rationale':record['rationale'],
                'changed_surface':record['changed_surface'],'artifact_sha256':ref.get('artifact',{}).get('sha256'),
                'provenance':ref.get('metadata',{}).get('provenance',{})}
            previous=identities.get(identity['attempt_id'])
            if previous is not None and previous!=identity:raise ValueError('Broker checkpoint submission identities conflict')
            identities[identity['attempt_id']]=identity
        return identities

    def attempt_status(self, req: Mapping[str, Any]) -> dict[str, Any]:
        aid = str(req.get("attempt_id") or "")
        with self._evaluation_result_lock:
            entry = self._pending_evaluations.get(aid)
            if entry is None:
                if any(record.attempt_id == aid for record in self._history):
                    return {"attempt_id": aid, "status": "completed"}
                raise EvalBrokerError("unknown evaluation attempt_id", "policy")
            state = self._observe_evaluation(entry, self.evaluation_backend.status(entry["handle"]))
            if not entry["finalized"] and state.state in {"completed", "failed", "cancelled"}:
                if state.state == "completed":
                    receipt = self.evaluation_backend.receipt(entry["handle"])
                    try:
                        if receipt is None:
                            raise EvalBrokerError("completed evaluation has no receipt", "runtime")
                        expected_digest = (entry["candidate_sha256"] if entry.get("reference_id")
                                           else entry["record"].payload_sha256)
                        if entry.get("reference_id"):
                            entry["metrics"] = self._adapter_metrics(receipt, candidate_sha256=expected_digest)["_adapter"]
                            self.monitor.note_gate("reference_completed", ok=True, reference_id=entry["reference_id"],
                                attempt_id=aid, candidate_sha256=entry["candidate_sha256"], metrics=entry["metrics"])
                        else:
                            self._complete_record(entry["record"], self._adapter_metrics(receipt, candidate_sha256=expected_digest))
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
            self._observe_evaluation(entry, self.evaluation_backend.wait(entry["handle"], timeout_s=float(req.get("timeout_s", 120))))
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
        state = self._observe_evaluation(entry, self.evaluation_backend.status(entry['handle']))
        if state.state in {'queued', 'running'} and not getattr(self._evaluation_capabilities,
                'cancel_pending' if state.state == 'queued' else 'cancel_running'):
            raise EvalBrokerError('evaluation backend does not support cancellation in this state', 'policy')
        self._observe_evaluation(entry, self.evaluation_backend.cancel(entry["handle"]))
        return self.attempt_status(req)

    def active_evaluations(self) -> int:
        """Evaluations the backend has not finished yet (queued or running)."""
        with self._evaluation_result_lock:
            handles = [entry["handle"] for entry in self._pending_evaluations.values() if not entry["finalized"]]
        return sum(self.evaluation_backend.status(handle).state not in {"completed", "failed", "cancelled"}
                   for handle in handles)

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
        root = self._run_root() / "frozen_candidates" / attempt_id
        destination = root / live_path.name
        restored = self.artifact_adapter.restore(
            json.dumps(dict(artifact), sort_keys=True), destination=destination
        )
        return Path(restored)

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
            references=sorted(self._reference_attempts.values())
            # Reference scores are not attempt feedback; point at where they are reported.
            hint=("; reference metrics are reported by eval.status for attempt_id "+", ".join(references)
                  if references else "")
            raise EvalBrokerError("no eval result in this session"+hint, "policy")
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

    def best_scored_attempt(self) -> dict[str, Any] | None:
        """The completed attempt with the best primary score, by the configured direction.

        This reads what has already been measured; it selects nothing, because
        selecting a candidate is the research decision and stays the Agent's.
        A run stopped before the Agent could select -- the base of
        epfl6-layered-20261102b was signalled from the layer above it while it
        was mid-evaluation -- otherwise reports nothing at all, and three
        scored rounds plus a selectable best attempt went with it.
        """
        scored = [(record.attempt_id, self._scores[record.attempt_id]) for record in self._history
                  if record.attempt_id in self._scores]
        if not scored:
            return None
        goals = self._public_goals()
        minimize = bool(goals) and goals[0].get("direction") == "minimize"
        attempt_id, score = (min if minimize else max)(scored, key=lambda pair: pair[1])
        return {"attempt_id": attempt_id, "score": score, "scored_attempts": len(scored),
                "completed_attempts": len(self._history),
                "direction": "minimize" if minimize else "maximize",
                "metric": str(goals[0].get("id")) if goals else None}

    def iteration_status(self) -> dict[str, object]:
        """Read Host progress without marking feedback as consumed by Agent."""
        from rsiplat.eval_levels import billed_attempts
        self._refresh_evaluations()
        billed = billed_attempts(self._calls)
        return {"completed_attempts": len(self._history), "feedback_read": self._saw_last_result,
                # Calls, not attempts. ``completed_attempts`` is still the
                # length of the history and nothing else, which is what every
                # stop policy reads. ``billed_calls`` is the calls this session
                # made at a billed level, which can exceed the completed
                # attempts when an evaluation failed after the id was claimed;
                # ``unbilled_calls`` is read from each unbilled level's own log,
                # so it survives a resume the way that tree does.
                "billed_calls": billed,
                "unbilled_calls": sum(self._calls_made(level) for level in self.levels),
                "selected_attempt_id": self.selected_attempt_id,
                "iteration_stop": self.iteration_stop.to_dict(),
                "target_attempt_id": self._target_attempt_id,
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
                "selected_attempt_id": self.selected_attempt_id,
                "iteration_stop": self.iteration_stop.to_dict(),
                "target_attempt_id": self._target_attempt_id,
            })
        if not availability['canonical']:
            self.monitor.note_gate('progress_projection', ok=availability['canonical'],
                canonical_available=availability['canonical'],
                error_types=availability['error_types'])

    def request_final(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        aid = (req or {}).get("attempt_id")
        rid = (req or {}).get("reference_id")
        if aid is not None and rid is not None:
            raise EvalBrokerError("final selection requires exactly one of attempt_id or reference_id", "policy")
        if rid is not None:
            return self._keep_reference(rid, req)
        if not isinstance(aid, str) or not aid.strip():
            raise EvalBrokerError("final selection requires an explicit attempt_id", "policy")
        aid = aid.strip()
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
        held = self._stop_holds_research_open()
        if held is not None:
            # Selecting a candidate ends research for good, so a policy that
            # refuses another submit must refuse this too: otherwise the one
            # irreversible operation is the only unguarded one.
            raise EvalBrokerError(held, "policy")
        if not any(item.attempt_id == aid for item in self._history):
            raise EvalBrokerError(f"completed attempt_id not found: {aid!r}", "policy")
        self._selected_attempt_id = aid
        selection_path = self._run_root() / 'candidate_selection.json'
        selection_path.write_text(json.dumps({'attempt_id':aid,'kind':next(item.kind for item in self._history if item.attempt_id==aid),'selected':True})+'\n',encoding='utf-8')
        self._persist_state()
        self._publish_iteration_status(feedback_read=self._saw_last_result)
        self.monitor.note_gate('request_final',ok=True,attempt_id=aid,selected=True)
        return {'attempt_id':aid,'selected':True}

    def _after_selection(self, operation: str) -> None:
        """Refuse an operation that would spend after a candidate was selected.

        Once a candidate is selected the final protocol is the Host's, so a new
        attempt or a new reference evaluation cannot change the result; a run
        that kept asking spent ten hours doing it. Choosing *differently* among
        evaluations that already exist is still allowed, because keeping the
        measured reference when nothing beat it is exactly that choice. Reading
        operations are untouched, so the Agent can see the state it is in.
        """
        if self._selected_attempt_id:
            raise EvalBrokerError(
                f"research is over: {self._selected_attempt_id} is the final candidate, so {operation} "
                "is no longer available", "policy")

    def _stop_holds_research_open(self) -> str | None:
        """Why the stop policy still wants another attempt, if it does.

        A ``score`` policy ends research at its target or at a cap it was given.
        Until one of those, the Agent may neither submit nor finalize.
        """
        stop = self.iteration_stop
        if stop.mode != "score":
            return None
        completed = len(self._history)
        if self._target_attempt_id is not None and completed >= int(stop.min_attempts or 1):
            return None
        if stop.max_attempts is not None and completed >= int(stop.max_attempts):
            return None
        if stop.wall_s is not None and max(0.0, time.time() - self._started_at_wall) >= float(stop.wall_s):
            return None
        caps = "".join(text for value, text in (
            (stop.max_attempts, f", or {stop.max_attempts} completed evaluations"),
            (stop.wall_s, f", or {stop.wall_s} s of research")) if value is not None)
        return (f"the stop policy keeps research open until a candidate's primary metric reaches "
                f"{stop.threshold:g}{caps}; keep improving the candidate")

    def _keep_reference(self, rid: Any, req: Mapping[str, Any] | None) -> dict[str, Any]:
        """Keep a measured reference (e.g. the base model) when no candidate beats it.

        This is an explicit research decision, held to the same minimum
        attempts as selecting a candidate; it never happens by omission.
        """
        if not isinstance(rid, str) or rid not in self._reference_candidates:
            raise EvalBrokerError(f"unknown reference_id: {rid!r}", "policy")
        self._refresh_evaluations()
        self._reject_profile_path(req)
        aid = self._reference_attempts.get(rid)
        if aid is None or self.attempt_status({"attempt_id": aid}).get("status") != "completed":
            raise EvalBrokerError("keeping a reference requires its completed evaluation", "policy")
        minimum = int(self.iteration_stop.min_attempts or 1)
        if len(self._history) < minimum:
            raise EvalBrokerError(f"minimum evaluation attempts required ({minimum})", "budget")
        self._selected_attempt_id = aid
        selection_path = self._run_root() / 'candidate_selection.json'
        selection_path.write_text(json.dumps({'attempt_id':aid,'kind':'reference','reference_id':rid,'selected':True})+'\n',encoding='utf-8')
        self._persist_state()
        self._publish_iteration_status(feedback_read=self._saw_last_result)
        self.monitor.note_gate('request_final',ok=True,attempt_id=aid,reference_id=rid,selected=True)
        return {'attempt_id':aid,'reference_id':rid,'selected':True}

    @property
    def selected_reference_id(self) -> str | None:
        """The reference kept instead of a candidate, if that was the selection."""
        aid = self._selected_attempt_id
        return next((rid for rid, ref_aid in self._reference_attempts.items() if ref_aid == aid), None)

    @property
    def selected_attempt_id(self) -> str | None:
        """Read the Agent's recorded selection; reading never selects a candidate."""
        return self._selected_attempt_id

    def selected_payload_path(self) -> Path:
        aid = self.selected_attempt_id
        if not aid:
            raise EvalBrokerError("no selected attempt", "policy")
        if self.selected_reference_id is not None:
            return self._reference_candidates[self.selected_reference_id][0]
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

    def _adapter_metrics(self, receipt: Any, *, candidate_sha256: str) -> dict[str, dict[str, float]]:
        from rsiplat.evaluation_backend import validate_evaluation_receipt, EvaluationExecutionError
        target = self.evaluation_target
        try:
            receipt = validate_evaluation_receipt(receipt, target, candidate_sha256=candidate_sha256)
        except EvaluationExecutionError as error:
            raise EvalBrokerError(str(error), "runtime") from error
        goals = target.get("metrics")
        if isinstance(goals, (list, tuple)):
            declared = [goal for goal in goals if isinstance(goal, Mapping) and goal.get("id")]
            names = [str(goal["id"]) for goal in declared if goal.get("public", True)]
        else:
            names = list(receipt.metrics)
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
        candidate_sha256: str,
        requester: Requester,
        path: Path | None = None,
    ) -> dict[str, dict[str, float]]:
        if self.evaluation_adapter is not None:
            run_dir = self._evaluation_run_dir(attempt_id)
            run_dir.mkdir(parents=True, exist_ok=True)
            target = thaw_json(self.evaluation_target)
            target["execution_context"] = {"attempt_id": attempt_id, "candidate_sha256": candidate_sha256,
                                           "purpose": "candidate", "requester": requester.value}
            self.evaluation_adapter.prepare(target, run_dir=run_dir)
            candidate: object = path if path is not None else dict(answers)
            from rsiplat.evaluation_backend import EvaluationExecutionError
            try:
                receipt = self.evaluation_adapter.score(candidate, target, run_dir=run_dir)
            except EvaluationExecutionError as error:
                raise EvalBrokerError("evaluation execution or receipt validation failed; diagnostics retained by Host", "runtime") from error
            return self._adapter_metrics(receipt, candidate_sha256=candidate_sha256)
        raise EvalBrokerError('synchronous scoring requires an EvaluationAdapter', 'runtime')

    def _public_goals(self) -> list[Mapping[str, Any]]:
        """The configured public metrics; the first is the primary one."""
        goals = self.evaluation_target.get("metrics")
        return [goal for goal in goals if isinstance(goal, Mapping) and goal.get("public", True)] if isinstance(goals, (list, tuple)) else []

    def _project_result(
        self,
        attempt_id: str,
        dataset_scores: Mapping[str, Mapping[str, float]],
        evidence,
    ) -> dict[str, Any]:
        if self._external_evaluation:
            metrics = dict(dataset_scores.get("_adapter", {}))
            public_goals = self._public_goals()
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


__all__ = ["EvalBroker", "EvalBrokerError"]
