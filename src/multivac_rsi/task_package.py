"""Task configuration package: single manifest loads Host + agent surfaces.

Hard red line: agent-visible projection must never include EvalProfile gold,
dataset paths, score_backend implementations, role-policy tables, secrets,
or verifier artifacts. Host binds profiles and backends; the agent sees only
goal/budget summaries, allowed targets, and brief-named readable files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.eval_contract import EvalProfile, load_eval_profile
from multivac_rsi.eval_config import UnifiedEvaluationConfig, load_evaluation_config, validate_ownership_config
from multivac_rsi.improvement_object import ImprovementObjectError, ObjectDeclaration, load_declarations
from multivac_rsi.monitor import MonitorRuleSet, load_monitor_rules
from multivac_rsi.run_intent import RunIntent, RunIntentError, load_run_intent
from multivac_rsi.spec import AgentTaskView, TaskSpec
from multivac_rsi.targets import TargetMode, TargetScope

MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = "1.0.0"
#: What a package folder may declare itself to be (``manifest.package_kind``):
#: a research task, the platform machinery a run drives it with, or a package
#: still being built -- which ``load_task_package`` refuses to launch.
PACKAGE_KINDS: frozenset[str] = frozenset({"task", "control", "draft"})

# Keys that must never appear in agent-facing package projections.
HOST_ONLY_FIELD_KEYS: frozenset[str] = frozenset(
    {
        "eval_profiles",
        "eval_profile_paths",
        "profile_path",
        "dataset_path",
        "dataset_paths",
        "gold",
        "answer",
        "answers",
        "heldout",
        "held_out",
        "sealed_split",
        "score_backend_impl",
        "score_backend_factory",
        "verifier",
        "reward.json",
        "capability_raw",
        "role_policy",
        "roles",
        "secrets",
        "secret_names",
        "heval_role_policy",
        "official_receipt",
        "monitor_rules",
        "hidden",
    }
)

AGENT_VISIBLE_PACKAGE_KEYS: frozenset[str] = frozenset(
    {
        "package_id",
        "schema_version",
        "goal_summary",
        "budget_summary",
        "allowed_targets",
        "opening_brief",
        "readable_files",
        "score_backend_name",
        "task",
        "feedback",
        "compute_mode",
        "isolation_label",
        "evaluation_goals",
        "run_intent",
    }
)


class TaskPackageError(ValueError):
    """Invalid or incomplete task configuration package."""


def _resolve_rel(root: Path, rel: str | Path, *, label: str) -> Path:
    text = str(rel).strip()
    if not text:
        raise TaskPackageError(f"{label} path is empty")
    p = Path(text)
    if p.is_absolute():
        raise TaskPackageError(f"{label} must be package-relative, got absolute {text!r}")
    if ".." in p.parts:
        raise TaskPackageError(f"{label} escapes package root: {text!r}")
    full = (root / p).resolve()
    try:
        full.relative_to(root.resolve())
    except ValueError as exc:
        raise TaskPackageError(f"{label} escapes package root: {text!r}") from exc
    if not full.is_file():
        raise TaskPackageError(f"{label} not found: {text}")
    return full


def _load_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TaskPackageError(f"{path.name} must be a JSON object")
    return raw


def _parse_target_scope(raw: Mapping[str, Any] | None) -> TargetScope:
    if not raw:
        return TargetScope(mode=TargetMode.OPEN, fixed_ids=())
    mode_s = str(raw.get("mode") or "open").strip().lower()
    try:
        mode = TargetMode(mode_s)
    except ValueError as exc:
        raise TaskPackageError(f"unknown target_scope.mode {mode_s!r}") from exc
    ids = raw.get("fixed_ids") or raw.get("ids") or ()
    return TargetScope(mode=mode, fixed_ids=tuple(str(x) for x in ids))


@dataclass(frozen=True)
class TaskPackageHostView:
    """Host/HEVAL private surface loaded from an explicit package directory."""

    root: Path
    manifest: Mapping[str, Any]
    task_spec: TaskSpec
    eval_profiles: tuple[EvalProfile, ...]
    eval_profile_paths: tuple[Path, ...]
    opening_brief_text: str
    opening_brief_path: Path | None
    target_scope: TargetScope
    score_backend_name: str
    monitor_rules: MonitorRuleSet
    role_policy_present: bool
    evaluation_config: UnifiedEvaluationConfig | None = None
    run_intent: RunIntent | None = None
    #: What a round of this task changes, declared part by part (see
    #: ``multivac_rsi.improvement_object``). A run binds each object to a root and
    #: the Broker versions them; an empty tuple leaves the task unversioned.
    improvement_objects: tuple[ObjectDeclaration, ...] = ()

    @property
    def primary_profile(self) -> EvalProfile:
        if not self.eval_profiles:
            raise TaskPackageError("package has no eval profiles")
        return self.eval_profiles[0]


@dataclass(frozen=True)
class TaskPackageAgentView:
    """Agent-safe projection of a task package (no gold / paths / policy table)."""

    package_id: str
    schema_version: str
    goal_summary: str
    budget_summary: Mapping[str, Any]
    allowed_targets: tuple[str, ...]
    opening_brief: str
    readable_files: tuple[str, ...]
    score_backend_name: str
    task: Mapping[str, Any]
    feedback: str
    compute_mode: str
    isolation_label: str
    evaluation_goals: Mapping[str, Any] = field(default_factory=dict)
    run_intent: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "package_id": self.package_id,
            "schema_version": self.schema_version,
            "goal_summary": self.goal_summary,
            "budget_summary": dict(self.budget_summary),
            "allowed_targets": list(self.allowed_targets),
            "opening_brief": self.opening_brief,
            "readable_files": list(self.readable_files),
            "score_backend_name": self.score_backend_name,
            "task": dict(self.task),
            "feedback": self.feedback,
            "compute_mode": self.compute_mode,
            "isolation_label": self.isolation_label,
            "evaluation_goals": dict(self.evaluation_goals),
            "run_intent": dict(self.run_intent),
        }
        return {k: v for k, v in d.items() if k in AGENT_VISIBLE_PACKAGE_KEYS}


@dataclass(frozen=True)
class TaskPackage:
    """Loaded configuration package with explicit Host vs agent split."""

    host: TaskPackageHostView
    agent: TaskPackageAgentView

    @property
    def root(self) -> Path:
        return self.host.root

    @property
    def task_spec(self) -> TaskSpec:
        return self.host.task_spec

    @property
    def primary_profile(self) -> EvalProfile:
        return self.host.primary_profile


def _budget_summary(spec: TaskSpec) -> dict[str, Any]:
    b = spec.budget
    return {
        "wall_s": b.wall_s,
        "gpu_s": b.gpu_s,
        "llm_tokens": b.llm_tokens,
        "lease_count": b.lease_count,
        "max_concurrent_leases": b.max_concurrent_leases,
        "max_gpu_per_lease": b.max_gpu_per_lease,
        "max_concurrent_gpus": b.max_concurrent_gpus,
        "max_concurrent_eval_gpus": b.max_concurrent_eval_gpus,
        "max_cpu_per_lease": b.max_cpu_per_lease,
        "max_concurrent_weight_sets": b.max_concurrent_weight_sets,
    }


def _agent_task_blob(view: AgentTaskView) -> dict[str, Any]:
    return {
        "task_id": view.task_id,
        "goal": view.goal,
        "domain": view.domain,
        "feedback": view.feedback.value,
        "compute_mode": view.compute_mode.value,
        "requestable_roles": sorted(r.value for r in view.requestable_roles),
        "gpu_max": {r.value: int(g) for r, g in view.gpu_max.items()},
        "default_image": view.default_image,
        "isolation_label": view.isolation_label,
        "extra": dict(view.extra),
    }


def _default_readable_files(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    raw = manifest.get("readable_files")
    if isinstance(raw, (list, tuple)) and raw:
        return tuple(str(x) for x in raw)
    return (".rsi/inventory.json",)


def _synthesize_run_intent(
    *,
    manifest: Mapping[str, Any],
    task_spec: TaskSpec,
    evaluation_config: UnifiedEvaluationConfig | None,
    monitor_rules: MonitorRuleSet,
) -> RunIntent:
    """Build the generic startup intent from existing package declarations."""
    if evaluation_config is not None:
        primary = evaluation_config.primary
        evaluation = {
            "config_id": evaluation_config.config_id,
            "benchmark": evaluation_config.benchmark,
            "modality": primary.modality,
            "adapter": primary.adapter,
            "suite": primary.suite,
            "split": primary.split,
            "metrics": [metric.to_dict() for metric in primary.metrics],
            "candidate_kind": primary.candidate_kind,
            "feedback": primary.feedback,
            "baseline": dict(evaluation_config.baseline),
            "stop": dict(primary.stop),
            "resources": dict(primary.resources),
            "input_contract": dict(primary.input_contract),
            "evaluator_runtime": dict(primary.evaluator_runtime),
            "execution_mode": primary.execution_mode,
            "required_capabilities": list(primary.required_capabilities),
            **({"backend_api_version": primary.backend_api_version} if primary.backend_api_version else {}),
        }
        if len(evaluation_config.targets)>1:
            evaluation={**evaluation_config.execution_target(),'config_id':evaluation_config.config_id,
                        'benchmark':evaluation_config.benchmark}
            evaluation.setdefault('baseline',dict(evaluation_config.baseline))
        ownership = evaluation_config.ownership
        candidate_kind = primary.candidate_kind
        stop = dict(task_spec.extra.get("iteration_stop") or primary.stop or {"mode": "agent_decides"})
        evaluation_adapter = str(evaluation['adapter'])
    else:
        evaluation = {
            "config_id": str(manifest.get("package_id") or task_spec.task_id),
            "modality": "unknown",
            "adapter": str(manifest.get("score_backend") or ""),
            "suite": task_spec.domain,
            "candidate_kind": str(task_spec.extra.get("candidate_kind") or "weights"),
            "feedback": task_spec.feedback.value,
            "metrics": [],
        }
        ownership = "agent_owned"
        candidate_kind = str(evaluation["candidate_kind"])
        stop = dict(task_spec.extra.get("iteration_stop") or {"mode": "agent_decides"})
        evaluation_adapter = str(evaluation["adapter"])
    adapters: dict[str, object] = {
        "evaluation": {"name": evaluation_adapter},
    }
    for kind in ("compute", "environment", "artifact", "serving", "agent_driver", "agent_harness"):
        value = manifest.get(f"{kind}_adapter") or task_spec.extra.get(f"{kind}_adapter")
        if value:
            adapters[kind] = {"name": str(value)}
    return RunIntent.from_mapping({
        "schema_version": "multivac_rsi.run_intent.v1",
        "run_id": task_spec.run_id,
        "task_id": task_spec.task_id,
        "ownership": ownership,
        "candidate_kind": candidate_kind,
        "evaluation": evaluation,
        "loop": {"protocol": [
            "observe", "propose_or_modify", "execute", "submit_candidate",
            "evaluate", "receive_projected_feedback", "continue_or_stop",
        ]},
        "adapters": adapters,
        "stop": stop,
        "monitor": {"required": True, "configured": bool(monitor_rules),
            **({'required_submission_fields':list(monitor_rules.required_submission_fields)}
                if monitor_rules.required_submission_fields else {})},
        "visibility": {"feedback": task_spec.feedback.value},
    })


def load_task_package(path: str | Path) -> TaskPackage:
    """Load a task package from an explicit directory or manifest.json path.

    No implicit GPQA / MiniCPM / model defaults. Every profile and backend
    name must be listed in the manifest with package-relative paths.
    """
    given = Path(path)
    if given.is_file():
        if given.name != MANIFEST_NAME:
            raise TaskPackageError(
                f"task package entry must be a directory or {MANIFEST_NAME}, got {given.name!r}"
            )
        root = given.parent.resolve()
        manifest_path = given.resolve()
    elif given.is_dir():
        root = given.resolve()
        manifest_path = root / MANIFEST_NAME
    else:
        raise TaskPackageError(f"task package path not found: {path}")

    if not manifest_path.is_file():
        raise TaskPackageError(f"missing {MANIFEST_NAME} under {root}")

    manifest = _load_json(manifest_path)
    schema = str(manifest.get("schema_version") or "").strip()
    if not schema:
        raise TaskPackageError("manifest.schema_version required")

    # ``package_kind`` says what the folder is for: a research task, the platform
    # machinery a run drives it with ("control"), or a package still being built
    # ("draft"), which is exempt from the task format and has no profiles or
    # evaluation to bind yet. Nothing here used to read it, so a draft loaded
    # like a task and failed later on whichever file it had not written yet.
    # Case and surrounding space are not part of the kind, and a kind nobody
    # here knows is refused rather than treated as a task.
    named = manifest.get("package_kind")
    kind = (str(named).strip().casefold() if named is not None else "task") or "task"
    if kind not in PACKAGE_KINDS:
        raise TaskPackageError(
            f"manifest.package_kind {named!r} is not one of {', '.join(sorted(PACKAGE_KINDS))}"
        )
    if kind == "draft" and not manifest.get("task_spec"):
        # ``draft`` means the eight-file format is not required yet
        # (docs/TASK_PACKAGE_FORMAT.md), and two shipped drafts are launched by
        # example configurations, so the kind alone cannot refuse a run. A draft
        # that has not even named a task spec has nothing to launch, and saying
        # that it is still being built beats a missing-field error.
        raise TaskPackageError(
            f"{manifest.get('package_id') or root.name} is a draft package with no task_spec: "
            "it is still being built, so it cannot be launched"
        )

    task_rel = manifest.get("task_spec")
    if not task_rel:
        raise TaskPackageError("manifest.task_spec path required (no implicit TaskSpec)")
    task_path = _resolve_rel(root, task_rel, label="task_spec")
    task_spec = TaskSpec.load(task_path)

    evaluation_config: UnifiedEvaluationConfig | None = None
    eval_config_rel = manifest.get("evaluation_config")
    if isinstance(eval_config_rel, str) and eval_config_rel.strip():
        evaluation_config = load_evaluation_config(_resolve_rel(root, eval_config_rel, label="evaluation_config"))
    elif isinstance(eval_config_rel, dict):
        evaluation_config = load_evaluation_config(eval_config_rel)

    profile_rels = manifest.get("eval_profiles")
    if not profile_rels:
        single = manifest.get("eval_profile")
        profile_rels = [single] if single else None
    if not profile_rels and not (evaluation_config is not None and evaluation_config.execution_target().get('backend_api_version')):
        raise TaskPackageError(
            "manifest.eval_profiles (or eval_profile) required; "
            "no implicit GPQA / fixture profile default"
        )
    if profile_rels is None:
        profile_rels = []
    if not isinstance(profile_rels, (list, tuple)):
        raise TaskPackageError("manifest.eval_profiles must be a list of relative paths")

    profiles: list[EvalProfile] = []
    profile_paths: list[Path] = []
    for rel in profile_rels:
        pp = _resolve_rel(root, rel, label="eval_profile")
        profiles.append(load_eval_profile(pp))
        profile_paths.append(pp)

    brief_text = ""
    brief_path: Path | None = None
    brief_rel = manifest.get("opening_brief")
    if brief_rel:
        brief_path = _resolve_rel(root, brief_rel, label="opening_brief")
        brief_text = brief_path.read_text(encoding="utf-8")
    elif isinstance(manifest.get("opening_brief_text"), str):
        brief_text = str(manifest["opening_brief_text"])

    scope_raw: Mapping[str, Any] | None = None
    scope_rel = manifest.get("target_scope")
    if isinstance(scope_rel, str) and scope_rel.strip():
        scope_raw = _load_json(_resolve_rel(root, scope_rel, label="target_scope"))
    elif isinstance(manifest.get("target_scope"), dict):
        scope_raw = dict(manifest["target_scope"])
    target_scope = _parse_target_scope(scope_raw)

    backend_name = str(manifest.get("score_backend") or "").strip()
    if not backend_name and not profiles and evaluation_config is not None:
        backend_name = evaluation_config.primary.adapter
    if not backend_name:
        raise TaskPackageError(
            "manifest.score_backend name required (no implicit backend default)"
        )

    rules = MonitorRuleSet.defaults()
    rules_rel = manifest.get("monitor_rules")
    if isinstance(rules_rel, str) and rules_rel.strip():
        rules = load_monitor_rules(_resolve_rel(root, rules_rel, label="monitor_rules"),
                                   declared_by="task")
    elif isinstance(manifest.get("monitor_rules"), dict):
        rules = load_monitor_rules(manifest["monitor_rules"], declared_by="task")

    if "recursive_rsi" in manifest:
        raise TaskPackageError("manifest recursive_rsi was retired; a multi-layer run is a run config "
                               "whose evaluation is the layer plugin (docs/MULTILAYER_RSI.md)")

    objects_rel = manifest.get("improvement_objects")
    raw_objects: Any = objects_rel
    if isinstance(objects_rel, str) and objects_rel.strip():
        raw_objects = json.loads(
            _resolve_rel(root, objects_rel, label="improvement_objects").read_text(encoding="utf-8"))
    try:
        improvement_objects = load_declarations(raw_objects, declared_by="task")
    except (ImprovementObjectError, TypeError, KeyError, ValueError) as exc:
        raise TaskPackageError(f"invalid improvement_objects: {exc}") from exc

    run_intent: RunIntent
    run_intent_rel = manifest.get("run_intent")
    if isinstance(run_intent_rel, str) and run_intent_rel.strip():
        try:
            run_intent = load_run_intent(_resolve_rel(root, run_intent_rel, label="run_intent"))
        except (RunIntentError, ValueError, OSError, json.JSONDecodeError) as exc:
            raise TaskPackageError(f"invalid run_intent: {exc}") from exc
    elif isinstance(run_intent_rel, Mapping):
        try:
            run_intent = load_run_intent(run_intent_rel)
        except (RunIntentError, ValueError) as exc:
            raise TaskPackageError(f"invalid run_intent: {exc}") from exc
    else:
        try:
            run_intent = _synthesize_run_intent(
                manifest=manifest,
                task_spec=task_spec,
                evaluation_config=evaluation_config,
                monitor_rules=rules,
            )
        except (RunIntentError, ValueError) as exc:
            raise TaskPackageError(f"cannot synthesize run_intent: {exc}") from exc

    if evaluation_config is not None and len(evaluation_config.targets)>1:
        expected_group=evaluation_config.execution_target()
        if 'baseline' not in expected_group:
            expected_group['baseline']=dict(evaluation_config.baseline)
        actual_group=run_intent.to_dict()['evaluation']
        for field in ('adapter','candidate_kind','metrics','baseline'):
            if actual_group.get(field)!=expected_group.get(field):
                raise TaskPackageError('run_intent differs from configured evaluation group: '+field)
        if actual_group.get('evaluator_runtime',{}).get('fingerprint')!=expected_group.get('evaluator_runtime',{}).get('fingerprint'):
            raise TaskPackageError('run_intent differs from configured evaluation group protocol')

    declared_fields=run_intent.monitor.get('required_submission_fields')
    required_fields=list(rules.required_submission_fields)
    if declared_fields is not None and (not isinstance(declared_fields,(list,tuple)) or list(declared_fields)!=required_fields):
        raise TaskPackageError('run_intent submission requirements differ from Monitor rules')
    if required_fields:
        run_intent=replace(run_intent,monitor={**dict(run_intent.monitor),'required_submission_fields':required_fields})

    # The initial objective is safe Agent-facing metadata. Keep evaluator
    # implementation, paths and hidden data in the Host view, but merge the
    # declared metric/stop target into TaskSpec.extra so AgentContext and the
    # opening brief expose the same initial goal consistently.
    extra = dict(task_spec.extra)
    extra["iteration_stop"] = dict(run_intent.stop)
    task_spec = replace(task_spec, extra=extra)
    if evaluation_config is not None:
        extra = dict(task_spec.extra)
        extra["evaluation_goals"] = evaluation_config.agent_projection()
        extra["run_intent"] = run_intent.agent_projection()
        task_spec = replace(task_spec, extra=extra)
    else:
        extra = dict(task_spec.extra)
        extra["run_intent"] = run_intent.agent_projection()
        task_spec = replace(task_spec, extra=extra)

    if evaluation_config is not None:
        ownership_errors = validate_ownership_config(evaluation_config, task_extra=task_spec.extra)
        if ownership_errors:
            raise TaskPackageError("; ".join(ownership_errors))

    package_id = str(manifest.get("package_id") or task_spec.task_id).strip()
    agent_view = task_spec.agent_view()
    allowed = tuple(target_scope.fixed_ids) if target_scope.mode is TargetMode.FIXED else ()

    host = TaskPackageHostView(
        root=root,
        manifest=dict(manifest),
        task_spec=task_spec,
        eval_profiles=tuple(profiles),
        eval_profile_paths=tuple(profile_paths),
        opening_brief_text=brief_text,
        opening_brief_path=brief_path,
        target_scope=target_scope,
        score_backend_name=backend_name,
        monitor_rules=rules,
        role_policy_present=bool(task_spec.roles),
        evaluation_config=evaluation_config,
        run_intent=run_intent,
        improvement_objects=improvement_objects,
    )
    agent = TaskPackageAgentView(
        package_id=package_id,
        schema_version=schema,
        goal_summary=task_spec.goal,
        budget_summary=_budget_summary(task_spec),
        allowed_targets=allowed,
        opening_brief=brief_text,
        readable_files=_default_readable_files(manifest),
        score_backend_name=backend_name,
        task=_agent_task_blob(agent_view),
        feedback=agent_view.feedback.value,
        compute_mode=agent_view.compute_mode.value,
        isolation_label=agent_view.isolation_label,
        evaluation_goals=(evaluation_config.agent_projection() if evaluation_config else {}),
        run_intent=run_intent.agent_projection(),
    )
    # A declared observation channel is checked here, at load, so a malformed
    # declaration fails before any run is configured around it.
    from multivac_rsi.observation import ObservationError, load_package_declaration
    try:
        load_package_declaration(root, manifest)
    except ObservationError as error:
        raise TaskPackageError(str(error)) from error
    # Enforce agent/host split at load time (Review gate): reject packages that
    # smuggle host-only markers into the agent-visible surface or opening brief.
    assert_no_host_leak(agent.to_dict(), context="task package agent view")
    assert_no_host_leak(agent.opening_brief, context="opening_brief")
    return TaskPackage(host=host, agent=agent)


def assert_no_host_leak(blob: str | Mapping[str, Any], *, context: str = "agent view") -> None:
    """Fail if host-only markers appear in an agent-facing serialization."""
    text = blob if isinstance(blob, str) else json.dumps(blob, ensure_ascii=False)
    lowered = text.lower()
    for key in ("gold", "heldout", "reward.json", "profile_path", "dataset_path"):
        if key in lowered:
            # allow checker labels like exact-answer
            if key == "gold" and "golden" in lowered and "gold" not in text.lower().replace("golden", ""):
                continue
            raise TaskPackageError(f"{context} must not contain host-only marker {key!r}")


__all__ = [
    "AGENT_VISIBLE_PACKAGE_KEYS",
    "HOST_ONLY_FIELD_KEYS",
    "MANIFEST_NAME",
    "SCHEMA_VERSION",
    "TaskPackage",
    "TaskPackageAgentView",
    "TaskPackageError",
    "TaskPackageHostView",
    "assert_no_host_leak",
    "load_task_package",
]
