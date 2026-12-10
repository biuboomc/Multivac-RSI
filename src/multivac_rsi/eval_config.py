"""Unified evaluation configuration and open-source evaluator catalog.

The config describes *what the run initially tries to achieve*; an adapter
describes *how Host evaluates it*.  Hidden data, evaluator commands and
credentials remain Host-owned.  This module deliberately does not import any
third-party evaluation package, so a task package can validate its contract on
a control machine before selecting an evaluator image.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi import library_catalog
from multivac_rsi.iteration_stop import STOP_MODES, IterationStop
from multivac_rsi import legacy_identifiers


SCHEMA_VERSION = "multivac_rsi.evaluation_config.v1"
DIRECTIONS = frozenset({"maximize", "minimize"})
OWNERSHIPS = frozenset({"agent_owned"})
#: How much of a result may flow back: one scalar, one figure per instance, or
#: nothing. ``per_task`` is ``eval_levels.ScoreGranularity.PER_TASK`` -- a target
#: declaring it is what ``granularity_refusal`` checks a per-task invocation
#: level against, and what ``targets_needing_per_task`` lists the absence of.
FEEDBACKS = frozenset({"aggregate", "per_task", "none"})


@dataclass(frozen=True)
class MetricGoal:
    id: str
    direction: str = "maximize"
    target: float | None = None
    minimum_delta: float | None = None
    weight: float = 1.0
    public: bool = True

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("metric id is required")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"invalid metric direction: {self.direction!r}")
        if self.weight <= 0:
            raise ValueError("metric weight must be positive")

    def to_dict(self, *, agent: bool = False) -> dict[str, object]:
        out: dict[str, object] = {
            "id": self.id,
            "direction": self.direction,
            "weight": self.weight,
        }
        if self.target is not None:
            out["target"] = self.target
        if self.minimum_delta is not None:
            out["minimum_delta"] = self.minimum_delta
        if not agent:
            out["public"] = self.public
        return out


@dataclass(frozen=True)
class EvaluationTarget:
    id: str
    modality: str
    adapter: str
    suite: str
    split: str = ""
    metrics: tuple[MetricGoal, ...] = ()
    candidate_kind: str = "weights"
    feedback: str = "aggregate"
    stop: Mapping[str, object] = field(default_factory=dict)
    resources: Mapping[str, object] = field(default_factory=dict)
    input_contract: Mapping[str, object] = field(default_factory=dict)
    evaluator_runtime: Mapping[str, object] = field(default_factory=dict)
    public: bool = True
    backend_api_version: str | None = None
    execution_mode: str = "sync"
    required_capabilities: tuple[str, ...] = ()
    phase: str = 'iteration'

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.suite.strip():
            raise ValueError("evaluation target id and suite are required")
        if not isinstance(self.modality, str) or not self.modality.strip():
            raise ValueError("evaluation modality must be a nonempty name")
        if not self.adapter.strip():
            raise ValueError("evaluation adapter is required")
        if not self.metrics:
            raise ValueError(f"evaluation target {self.id!r} needs at least one metric")
        if self.execution_mode not in {"sync", "async"}:
            raise ValueError("evaluation execution_mode must be sync or async")
        if self.feedback not in FEEDBACKS:
            raise ValueError("evaluation feedback must be one of "
                             + ", ".join(sorted(FEEDBACKS)))
        if self.phase not in {'iteration', 'final'}:
            raise ValueError('evaluation phase must be iteration or final')
        from multivac_rsi.evaluation_backend import evaluation_requirement_errors
        requirements = {'execution_mode': self.execution_mode, 'required_capabilities': self.required_capabilities}
        if self.backend_api_version is not None:
            requirements['backend_api_version'] = self.backend_api_version
        errors = evaluation_requirement_errors(requirements)
        if errors:
            raise ValueError('; '.join(errors))
        object.__setattr__(self, 'required_capabilities', tuple(self.required_capabilities))

    def agent_projection(self) -> dict[str, object]:
        """Safe initial goal; never includes evaluator paths or resource secrets."""
        allowed_input = {
            str(k): v for k, v in self.input_contract.items()
            if str(k) in {"modalities", "tools", "environment", "max_steps", "supports_images", "supports_video"}
        }
        return {
            "id": self.id,
            "modality": self.modality,
            "suite": self.suite,
            "split": self.split,
            "candidate_kind": self.candidate_kind,
            "feedback": self.feedback,
            "metrics": [m.to_dict(agent=True) for m in self.metrics if m.public],
            "stop": dict(self.stop),
            "input_contract": allowed_input,
            "execution_mode": self.execution_mode,
            "required_capabilities": list(self.required_capabilities),
            "phase": self.phase,
            **({"backend_api_version": self.backend_api_version} if self.backend_api_version else {}),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            **self.agent_projection(),
            "adapter": self.adapter,
            "metrics": [m.to_dict() for m in self.metrics],
            "resources": dict(self.resources),
            "input_contract": dict(self.input_contract),
            "evaluator_runtime": dict(self.evaluator_runtime),
            "public": self.public,
        }


@dataclass(frozen=True)
class UnifiedEvaluationConfig:
    config_id: str
    benchmark: str
    targets: tuple[EvaluationTarget, ...]
    baseline: Mapping[str, object] = field(default_factory=dict)
    ownership: str = "agent_owned"
    version: str = SCHEMA_VERSION
    source_path: str | None = None
    composition: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if legacy_identifiers.current(self.version) != SCHEMA_VERSION:
            raise ValueError(f"unsupported evaluation config schema: {self.version!r}")
        if not self.config_id.strip() or not self.benchmark.strip():
            raise ValueError("evaluation config_id and benchmark are required")
        if not self.targets:
            raise ValueError("evaluation config needs at least one target")
        if not any(t.phase=='iteration' for t in self.targets):
            raise ValueError('evaluation config needs an iteration target')
        if self.ownership not in OWNERSHIPS:
            raise ValueError(f"invalid evaluation ownership: {self.ownership!r}")
        ids = [t.id for t in self.targets]
        if len(ids) != len(set(ids)):
            raise ValueError("evaluation target ids must be unique")

    @property
    def primary(self) -> EvaluationTarget:
        return next(t for t in self.targets if t.phase=='iteration')

    @property
    def final_targets(self) -> tuple[EvaluationTarget, ...]:
        return tuple(t for t in self.targets if t.phase=='final')

    def execution_target(self, phase='iteration') -> dict[str, object]:
        """Compile all goals into one lifecycle; single-target shape is unchanged."""
        if phase not in {'iteration','final'}:
            raise ValueError('invalid evaluation phase')
        targets=tuple(t for t in self.targets if t.phase==phase)
        if not targets:
            raise ValueError('no evaluation targets in selected phase')
        primary=targets[0]
        if len(targets)==1:
            if self.composition and phase=='iteration':
                raise ValueError('composition configuration requires multiple evaluation targets')
            return primary.to_dict()
        from multivac_rsi.evaluation_group import group_fingerprint
        if len({t.candidate_kind for t in targets})!=1:
            raise ValueError('evaluation group targets must accept the same candidate kind')
        stops=[dict(t.stop) for t in targets if t.stop]
        if stops and any(s!=stops[0] for s in stops):
            raise ValueError('evaluation group requires one common iteration stop configuration')
        children=[t.to_dict() for t in targets]
        adapter=str(self.composition.get('adapter') or 'evaluation_group').strip()
        runtime=dict(self.composition.get('evaluator_runtime') or {})
        if 'targets' in runtime:
            raise ValueError('composition cannot override configured evaluation targets')
        if adapter=='evaluation_group':
            if runtime:
                raise ValueError('default evaluation group has no additional runtime options; select a user compositor for other policies')
            runtime['fingerprint']=group_fingerprint(children)
        elif not isinstance(runtime.get('fingerprint'),str) or not runtime['fingerprint'].strip():
            raise ValueError('user evaluation compositor requires a protocol fingerprint')
        runtime['targets']=children
        per_task=[t.id for t in targets if t.feedback=='per_task']
        if per_task:
            # A group namespaces its members' *metrics*; per-instance rows have
            # no such namespace here, so composing them would silently report
            # one member's instances as the group's. Refused rather than
            # downgraded to aggregate, which is what this used to do.
            raise ValueError('evaluation group does not compose per-task feedback yet: '
                             + ', '.join(sorted(per_task)))
        metrics=[{**m.to_dict(),'id':t.id+'/'+m.id,
                  'public':t.public and m.public and t.feedback!='none'} for t in targets for m in t.metrics]
        if len({m['id'] for m in metrics})!=len(metrics):
            raise ValueError('evaluation group metric namespaces collide')
        baseline=dict(self.baseline)
        if baseline.get('metric') and baseline['metric'] not in {m['id'] for m in metrics}:
            matches=[t.id+'/'+m.id for t in targets for m in t.metrics if m.id==baseline['metric']]
            if len(matches)!=1:
                raise ValueError('evaluation group baseline metric must name an unambiguous target/metric')
            baseline['metric']=matches[0]
        return {'id':self.config_id,'adapter':adapter,'modality':primary.modality,
                'suite':self.benchmark,'split':'','candidate_kind':primary.candidate_kind,
                'feedback':'aggregate' if any(m['public'] for m in metrics) else 'none',
                'metrics':metrics,'baseline':baseline,'stop':stops[0] if stops else {},
                'resources':{},'input_contract':{},'execution_mode':'async',
                'backend_api_version':'multivac_rsi.evaluation_backend.v1',
                'required_capabilities':sorted({'asynchronous'} | {c for t in targets for c in t.required_capabilities}),
                'evaluator_runtime':runtime}

    def agent_projection(self) -> dict[str, object]:
        return {
            "config_id": self.config_id,
            "benchmark": self.benchmark,
            "ownership": self.ownership,
            "baseline": {
                str(k): v for k, v in self.baseline.items()
                if str(k) in {"required", "comparison", "metric", "reference_id"}
            },
            "targets": [t.agent_projection() for t in self.targets if t.public],
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.version,
            "config_id": self.config_id,
            "benchmark": self.benchmark,
            "ownership": self.ownership,
            "baseline": dict(self.baseline),
            "targets": [t.to_dict() for t in self.targets],
            **({'composition':dict(self.composition)} if self.composition else {}),
        }


def _metric(raw: Mapping[str, Any]) -> MetricGoal:
    return MetricGoal(
        id=str(raw.get("id") or "").strip(),
        direction=str(raw.get("direction") or "maximize").strip(),
        target=None if raw.get("target") is None else float(raw["target"]),
        minimum_delta=(None if raw.get("minimum_delta") is None else float(raw["minimum_delta"])),
        weight=float(raw.get("weight", 1.0)),
        public=bool(raw.get("public", True)),
    )


def from_mapping(raw: Mapping[str, Any], *, source_path: str | None = None) -> UnifiedEvaluationConfig:
    version = str(raw.get("schema_version") or SCHEMA_VERSION)
    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list):
        raise ValueError("evaluation config targets must be a list")
    targets: list[EvaluationTarget] = []
    for index, item in enumerate(targets_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"targets[{index}] must be an object")
        metrics_raw = item.get("metrics")
        if not isinstance(metrics_raw, list):
            raise ValueError(f"targets[{index}].metrics must be a list")
        metrics = tuple(_metric(m) for m in metrics_raw if isinstance(m, Mapping))
        modality = item.get('modality', '')
        if not isinstance(modality, str):
            raise ValueError('evaluation modality must be a name')
        targets.append(EvaluationTarget(
            id=str(item.get("id") or "").strip(),
            modality=modality.strip().lower(),
            adapter=str(item.get("adapter") or "").strip(),
            suite=str(item.get("suite") or "").strip(),
            split=str(item.get("split") or ""),
            metrics=metrics,
            candidate_kind=str(item.get("candidate_kind") or "weights"),
            feedback=str(item.get("feedback") or "aggregate"),
            stop=dict(item.get("stop") or {}) if isinstance(item.get("stop") or {}, Mapping) else {},
            resources=dict(item.get("resources") or {}) if isinstance(item.get("resources") or {}, Mapping) else {},
            input_contract=dict(item.get("input_contract") or {}) if isinstance(item.get("input_contract") or {}, Mapping) else {},
            evaluator_runtime=dict(item.get("evaluator_runtime") or {}) if isinstance(item.get("evaluator_runtime") or {}, Mapping) else {},
            public=bool(item.get("public", True)),
            backend_api_version=None if item.get("backend_api_version") is None else str(item["backend_api_version"]),
            execution_mode=str(item.get("execution_mode") or "sync"),
            required_capabilities=item.get("required_capabilities", ()),
            phase=str(item.get('phase','iteration')),
        ))
    baseline = raw.get("baseline")
    composition=raw.get('composition',{})
    if not isinstance(composition,Mapping) or not isinstance(composition.get('evaluator_runtime',{}),Mapping):
        raise ValueError('evaluation composition and its runtime must be objects')
    return UnifiedEvaluationConfig(
        config_id=str(raw.get("config_id") or raw.get("id") or "").strip(),
        benchmark=str(raw.get("benchmark") or "").strip(),
        targets=tuple(targets),
        baseline=dict(baseline) if isinstance(baseline, Mapping) else {},
        ownership=str(raw.get("ownership") or "agent_owned"),
        version=version,
        source_path=source_path,
        composition=dict(composition),
    )


def load_evaluation_config(source: str | Path | Mapping[str, Any]) -> UnifiedEvaluationConfig:
    if isinstance(source, Mapping):
        return from_mapping(source)
    path = Path(source)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("evaluation config must be a JSON object")
    return from_mapping(raw, source_path=str(path))


def validate_evaluation_config(config: UnifiedEvaluationConfig, *, adapter_names: set[str] | None = None) -> list[str]:
    """Return configuration errors without importing or running an evaluator."""
    errors: list[str] = []
    known = adapter_names or set()
    for target in config.targets:
        if known and target.adapter not in known:
            errors.append(f"unknown adapter {target.adapter!r} for target {target.id!r}")
        if target.candidate_kind == "" or target.feedback == "":
            errors.append(f"target {target.id!r} needs candidate_kind and feedback")
        stop_mode = str(target.stop.get("mode") or "").strip()
        if stop_mode not in STOP_MODES:
            errors.append(f"target {target.id!r} has invalid stop mode {stop_mode!r}")
        if target.adapter == "command":
            runtime = target.evaluator_runtime
            command = runtime.get("command") if isinstance(runtime, Mapping) else None
            fingerprint = runtime.get("fingerprint") if isinstance(runtime, Mapping) else None
            if not isinstance(command, (list, tuple)) or "{receipt}" not in " ".join(str(x) for x in command):
                errors.append(f"target {target.id!r} command adapter needs {{receipt}} command placeholder")
            runtime_image = runtime.get("image") if isinstance(runtime, Mapping) else None
            if not str(fingerprint or runtime_image or "").strip():
                errors.append(f"target {target.id!r} command adapter needs evaluator fingerprint/image")
        if target.evaluator_runtime:
            runtime = target.evaluator_runtime
            image = str(runtime.get("image") or "").strip()
            fingerprint = str(runtime.get("fingerprint") or "").strip()
            entrypoint = str(runtime.get("entrypoint") or "").strip()
            dependency_lock = str(runtime.get("dependency_lock") or "").strip()
            if image:
                from multivac_rsi.agent_cpu import is_digest_pinned_image
                if not is_digest_pinned_image(image, allow_local_id=True):
                    errors.append(f"target {target.id!r} evaluator image must be digest-pinned")
            if not fingerprint:
                errors.append(f"target {target.id!r} evaluator fingerprint is required")
            if not entrypoint:
                errors.append(f"target {target.id!r} evaluator entrypoint is required")
            if not dependency_lock:
                errors.append(f"target {target.id!r} dependency_lock is required")
    return errors


def validate_ownership_config(config: UnifiedEvaluationConfig, *, task_extra: Mapping[str, object]) -> list[str]:
    """Validate startup requirements for the current Agent-owned runtime.

    ``agent_owned`` is a runtime claim, so the task package must also provide
    an explicit resumable stop policy. Evidence is still required at closing;
    this check only prevents an incomplete configuration from starting.
    """
    raw = task_extra.get("iteration_stop") if isinstance(task_extra, Mapping) else None
    if not isinstance(raw, Mapping):
        return ["agent_owned tasks require task_spec.extra.iteration_stop"]
    mode = str(raw.get("mode") or "").strip()
    if mode not in STOP_MODES:
        return [f"agent_owned iteration_stop has invalid mode {mode!r}"]
    if mode == "attempts":
        try:
            minimum = int(raw.get("min_attempts", 1))
            maximum = int(raw.get("max_attempts", 0))
        except (TypeError, ValueError):
            return ["agent_owned attempts stop requires integer min_attempts/max_attempts"]
        if minimum < 1 or maximum < minimum:
            return ["agent_owned attempts stop requires max_attempts >= min_attempts >= 1"]
    if mode == "wall_time":
        try:
            if int(raw.get("wall_s", 0)) < 1:
                return ["agent_owned wall_time stop requires positive wall_s"]
        except (TypeError, ValueError):
            return ["agent_owned wall_time stop requires integer wall_s"]
    if mode == "score":
        try:
            IterationStop.from_mapping(raw)
        except (TypeError, ValueError) as exc:
            return [f"agent_owned score stop: {exc}"]
    return []


@dataclass(frozen=True)
class AdapterDescriptor:
    """How an evaluation adapter scores, beside what :mod:`multivac_rsi.library_catalog` says it is.

    The shape -- which modalities it scores, which candidate kinds it accepts --
    is evaluation's own business. How far the library has been taken, and what
    code it resolves to, live once in the catalog, because this table carried
    three entry points naming modules that did not exist and nothing read it.
    """

    id: str
    project: str
    modalities: tuple[str, ...]
    candidate_kinds: tuple[str, ...]
    status: str = "descriptor_only"
    host_entrypoint: str = ""
    notes: str = ""


#: Upstream benchmark suites that are descriptor-only (no installed distribution/EP).
_DESCRIPTOR_ONLY_SHAPES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("agentbench", ("agent",), ("code", "weights", "final_model")),
)


def _descriptor_for(
    identifier: str,
    modalities: tuple[str, ...],
    kinds: tuple[str, ...],
    catalog_by_id: Mapping[str, library_catalog.LibraryEntry],
    *,
    fallback_project: str | None = None,
    fallback_entrypoint: str = "",
) -> AdapterDescriptor | None:
    entry = catalog_by_id.get(identifier)
    if entry is not None:
        if entry.role != "eval":
            return None
        return AdapterDescriptor(
            entry.id, entry.project, modalities, kinds,
            status=entry.status, host_entrypoint=entry.entrypoint, notes=entry.notes,
        )
    return AdapterDescriptor(
        identifier, fallback_project or identifier, modalities, kinds,
        status="implemented", host_entrypoint=fallback_entrypoint,
    )


def adapter_catalog() -> tuple[AdapterDescriptor, ...]:
    from multivac_rsi import plugin_reference

    catalog_by_id = {item.id: item for item in library_catalog.CATALOG}
    by_id: dict[str, AdapterDescriptor] = {}

    for ep in sorted(plugin_reference.installed("multivac_rsi.evaluation_adapters"), key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", "")))):
        try:
            reg = ep.load()
        except ImportError:
            continue
        caps_obj = getattr(reg, "capabilities", None)
        caps = caps_obj() if callable(caps_obj) else caps_obj
        if caps is None or not getattr(caps, "name", None):
            continue
        adapter_id = str(caps.name)
        if adapter_id in by_id:
            continue
        dist = getattr(ep, "dist", None)
        project = str(dist.metadata["Name"]) if dist is not None else adapter_id
        desc = _descriptor_for(
            adapter_id,
            tuple(sorted(str(m) for m in caps.modalities)),
            tuple(sorted(str(k) for k in caps.candidate_kinds)),
            catalog_by_id,
            fallback_project=project,
            fallback_entrypoint=f"registered:multivac_rsi.evaluation_adapters:{ep.name}",
        )
        if desc is not None:
            by_id[adapter_id] = desc

    for ep in sorted(plugin_reference.installed("multivac_rsi.task_evaluations"), key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", "")))):
        try:
            cls = ep.load()
        except ImportError:
            continue
        shape_fn = getattr(cls, "evaluation_shape", None)
        if not callable(shape_fn):
            continue
        shape = shape_fn()
        if isinstance(shape, AdapterDescriptor):
            if shape.id not in by_id:
                by_id[shape.id] = shape
            continue
        shape_id = str(shape[0])
        if shape_id in by_id:
            continue
        modalities = tuple(sorted(str(m) for m in shape[1]))
        kinds = tuple(sorted(str(k) for k in shape[2]))
        dist = getattr(ep, "dist", None)
        project = str(dist.metadata["Name"]) if dist is not None else shape_id
        desc = _descriptor_for(
            shape_id,
            modalities,
            kinds,
            catalog_by_id,
            fallback_project=project,
            fallback_entrypoint=f"registered:multivac_rsi.task_evaluations:{ep.name}",
        )
        if desc is not None:
            by_id[shape_id] = desc

    for ep in sorted(plugin_reference.installed("multivac_rsi.environments"), key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", "")))):
        try:
            reg = ep.load()
        except ImportError:
            continue
        shape_fn = getattr(reg, "descriptor_shape", None)
        shape = shape_fn() if callable(shape_fn) else shape_fn
        if not isinstance(shape, tuple) or len(shape) != 2:
            continue
        env_id = str(getattr(ep, "name", "")).strip()
        if not env_id or env_id in by_id:
            continue
        modalities = tuple(sorted(str(m) for m in shape[0]))
        kinds = tuple(sorted(str(k) for k in shape[1]))
        dist = getattr(ep, "dist", None)
        project = str(dist.metadata["Name"]) if dist is not None else env_id
        desc = _descriptor_for(
            env_id,
            modalities,
            kinds,
            catalog_by_id,
            fallback_project=project,
            fallback_entrypoint=f"registered:multivac_rsi.environments:{ep.name}",
        )
        if desc is not None:
            by_id[env_id] = desc

    for identifier, modalities, kinds in _DESCRIPTOR_ONLY_SHAPES:
        if identifier not in by_id and identifier in catalog_by_id:
            desc = _descriptor_for(identifier, modalities, kinds, catalog_by_id)
            if desc is not None:
                by_id[identifier] = desc

    return tuple(by_id.values())


class _DynamicAdapterCatalog(Sequence):
    """Live sequence view over dynamically discovered evaluation adapters."""

    def __getitem__(self, index):
        return adapter_catalog()[index]

    def __len__(self) -> int:
        return len(adapter_catalog())

    def __iter__(self):
        return iter(adapter_catalog())

    def __reversed__(self):
        return reversed(adapter_catalog())

    def __contains__(self, value) -> bool:
        return value in adapter_catalog()

    def index(self, value, start: int = 0, stop: int | None = None) -> int:
        entries = adapter_catalog()
        return entries.index(value, start) if stop is None else entries.index(value, start, stop)

    def count(self, value) -> int:
        return adapter_catalog().count(value)

    def __repr__(self) -> str:
        return repr(adapter_catalog())


OPEN_SOURCE_ADAPTERS: Sequence[AdapterDescriptor] = _DynamicAdapterCatalog()


__all__ = [
    "AdapterDescriptor", "EvaluationTarget", "MetricGoal", "OPEN_SOURCE_ADAPTERS",
    "SCHEMA_VERSION", "UnifiedEvaluationConfig", "adapter_catalog",
    "from_mapping", "load_evaluation_config", "validate_evaluation_config",
    "validate_ownership_config",
]
