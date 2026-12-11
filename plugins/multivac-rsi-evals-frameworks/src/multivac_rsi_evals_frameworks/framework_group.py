"""One external evaluation framework, adapted once, as a group of evaluation plugins.

A framework such as lm-evaluation-harness knows hundreds of tasks. Adapting it
one benchmark at a time would put a plugin per benchmark into some
distribution; adapting it once makes every task it knows selectable by name:
``evaluation.plugin = "lm-eval"`` with ``options.tasks``, or the shorthand
``"lm-eval:<task>"`` (``multivac_rsi.task_evaluation.resolve_task_evaluation``).

This module is what every such group shares. A framework's group subclasses
:class:`FrameworkTaskGroup` and declares a :class:`FrameworkGroupSpec` for its
evaluation adapter, modality/candidate-kind/execution constraints, member binding,
native options key, and optional protocol fingerprint function. No task name is
written here or in a subclass -- the configuration names tasks and the
framework accepts or refuses them (docs/EVALUATION_PLUGIN_GROUPS.md).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import re
from typing import Callable, Mapping

from multivac_rsi.evaluation_backend import EvaluationCapabilities

#: Default task/member name pattern; frameworks like lighteval/swebench extend safely.
_DEFAULT_MEMBER_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,199}"
_DIGEST = re.compile(r"(?:@sha256:[a-f0-9]{64}|^sha256:[a-f0-9]{64})$")
_LEASE_FIELDS = {"gpu", "gpu_mem_gb", "cpu", "mem_gb", "disk_gb", "timeout_s", "label"}
_TERMINAL = {"completed", "failed", "cancelled"}
_SHELL_META = frozenset(";&$`\n\r\0'\"()<>\\!*?")
_SHARED_INIT_PARAMS = (
    "tasks", "image", "metrics", "python", "runtime", "version", "env", "lease",
    "ready_timeout_s", "execution", "task_index", "score_only", "baseline_reference",
    "candidate_kind", "modality", "timeout_s", "split", "assets",
)
_SHARED_DEFAULTS = {
    "tasks": None,
    "image": None,
    "metrics": None,
    "python": "/usr/bin/python3",
    "runtime": None,
    "version": None,
    "env": None,
    "lease": None,
    "ready_timeout_s": 3600,
    "execution": None,
    "task_index": None,
    "score_only": False,
    "baseline_reference": None,
    "candidate_kind": None,
    "modality": None,
    "timeout_s": 7200,
    "split": None,
    "assets": None,
}


@dataclass(frozen=True)
class FrameworkGroupSpec:
    """Declarative specification of one framework's task group."""

    group: str
    adapter: str
    default_modality: str = "llm"
    allowed_modalities: frozenset[str] = frozenset({"llm"})
    default_candidate_kind: str = "final_model"
    allowed_candidate_kinds: frozenset[str] = frozenset({"final_model", "weights"})
    default_execution: str = "compute"
    allow_local_execution: bool = False
    local_candidate_kinds: frozenset[str] = frozenset()
    native_key: str = "runtime"
    single_member: bool = False
    member_pattern: str = _DEFAULT_MEMBER_PATTERN
    member_binding: str = "suite"
    fingerprint_fn: Callable[[Mapping[str, object]], str] | None = None
    group_managed_fields: frozenset[str] = frozenset(
        {"fingerprint", "image", "python", "timeout_s", "env", "command", "version"}
    )
    include_image: bool = False
    include_python: bool = True


def _validate_member(member: object, *, label: str, pattern: str) -> str:
    if not isinstance(member, str) or not member:
        raise ValueError(label + " task names must be distinct framework task identifiers")
    if (
        ".." in member
        or member[0] in ("/", "|")
        or member[-1] in ("/", "|")
        or any(sep in member for sep in ("//", "||", "/|", "|/"))
    ):
        raise ValueError(label + " task names cannot contain disallowed path or separator characters: " + repr(member))
    if any(ch.isspace() or ch in _SHELL_META for ch in member):
        raise ValueError(label + " task names cannot contain disallowed whitespace or shell characters: " + repr(member))
    if not re.fullmatch(pattern, member):
        raise ValueError(label + " task names must be distinct framework task identifiers")
    return member


def _signature_for_spec(spec: FrameworkGroupSpec) -> inspect.Signature:
    params = []
    for name in _SHARED_INIT_PARAMS:
        params.append(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=_SHARED_DEFAULTS[name]))
    if spec.native_key and spec.native_key != "runtime":
        params.append(inspect.Parameter(spec.native_key, inspect.Parameter.KEYWORD_ONLY, default=None))
    return inspect.Signature(params)


class FrameworkTaskGroup:
    """Shared configuration, preflight and score-only behaviour of a framework's task group.

    The plugin builds the evaluation target; it does not run the framework. The
    target names the framework's existing evaluation adapter, so receipts,
    feedback and the Broker are the ones every other evaluation uses, and
    ``execution: "compute"`` sends the scoring to one ``heval`` lease in the
    framework's digest-pinned image (``multivac_rsi.evaluation_execution``).
    """

    #: The option the ``GROUP:MEMBER`` shorthand fills.
    member_option = "tasks"
    spec = FrameworkGroupSpec(group="", adapter="")
    adapter = ""
    group = ""
    modality = "llm"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        spec = getattr(cls, "spec", None)
        if isinstance(spec, FrameworkGroupSpec) and spec.group:
            cls.group = spec.group
            cls.adapter = spec.adapter
            cls.modality = spec.default_modality
            cls.__signature__ = _signature_for_spec(spec)

    def __init__(self, **kwargs):
        spec = self.spec
        allowed = set(_SHARED_INIT_PARAMS)
        if spec.native_key:
            allowed.add(spec.native_key)
        unexpected = sorted(set(kwargs) - allowed)
        if unexpected:
            raise TypeError(f"{type(self).__name__}() got an unexpected keyword argument {unexpected[0]!r}")
        merged = {**_SHARED_DEFAULTS, **kwargs}
        runtime_arg = merged.get("runtime")
        native_arg = merged.get(spec.native_key) if spec.native_key != "runtime" else None
        if native_arg is not None and runtime_arg is not None:
            raise ValueError(f"{spec.group} options set either {spec.native_key} or runtime, not both")
        raw_native = native_arg if native_arg is not None else runtime_arg
        if raw_native is not None and not isinstance(raw_native, Mapping):
            raise ValueError(f"{spec.group} {spec.native_key} options must be a mapping")
        native = dict(raw_native or {})
        version = merged.get("version")
        if version is not None and (not isinstance(version, str) or not version.strip()):
            raise ValueError(f"{spec.group} version must be an explicit version string")
        self.version = version
        self._configure(
            tasks=merged["tasks"],
            image=merged["image"],
            metrics=merged["metrics"],
            python=merged["python"],
            env={} if merged["env"] is None else merged["env"],
            lease=merged["lease"],
            ready_timeout_s=merged["ready_timeout_s"],
            execution=merged["execution"],
            task_index=merged["task_index"],
            score_only=merged["score_only"],
            baseline_reference=merged["baseline_reference"],
            candidate_kind=merged["candidate_kind"],
            modality=merged["modality"],
            timeout_s=merged["timeout_s"],
            split=merged["split"],
            native=native,
            assets=merged["assets"],
        )

    @classmethod
    def evaluation_shape(cls):
        return (cls.spec.adapter, cls.spec.allowed_modalities, cls.spec.allowed_candidate_kinds)

    def _default_execution(self, *, candidate_kind: str, native: Mapping[str, object]) -> str:
        return self.spec.default_execution

    def _prepare_native(self, *, candidate_kind: str, execution: str, native: dict[str, object],
                        lease: dict[str, object]) -> None:
        return None

    def _configure(self, *, tasks, image, metrics, python, env, lease, ready_timeout_s, execution,
                   task_index, score_only, candidate_kind, modality, timeout_s, split, native,
                   baseline_reference, assets=None):
        spec = self.spec
        label = self.group + " evaluation"
        if isinstance(tasks, str):
            tasks = [tasks]
        if not isinstance(tasks, (list, tuple)) or not tasks:
            raise ValueError(label + " needs at least one task in options.tasks (or " + self.group + ":TASK)")
        validated_tasks = [_validate_member(task, label=label, pattern=spec.member_pattern) for task in tasks]
        if len(set(validated_tasks)) != len(validated_tasks):
            raise ValueError(label + " task names must be distinct framework task identifiers")
        if spec.single_member and len(validated_tasks) != 1:
            raise ValueError(label + f" accepts a single member in tasks (got {len(validated_tasks)})")
        self.tasks = tuple(validated_tasks)

        selected_modality = spec.default_modality if modality is None else str(modality).strip().lower()
        if selected_modality not in spec.allowed_modalities:
            raise ValueError(label + " unsupported modality " + repr(selected_modality))
        self.modality = selected_modality

        selected_kind = spec.default_candidate_kind if candidate_kind is None else str(candidate_kind)
        if selected_kind not in spec.allowed_candidate_kinds:
            raise ValueError(label + " unsupported candidate_kind " + repr(selected_kind))
        self.candidate_kind = selected_kind

        native_dict = dict(native or {})
        clash = sorted(set(native_dict) & set(spec.group_managed_fields))
        if clash:
            raise ValueError(self.group + " options set " + ", ".join(clash) + " at the group level, not under " + spec.native_key)
        if spec.member_binding == "profile.kind" and isinstance(native_dict.get("profile"), Mapping) and "kind" in native_dict["profile"]:
            raise ValueError(f"{self.group} sets profile.kind from tasks, not under {spec.native_key}.profile")

        lease = dict(lease or {})
        if set(lease) - _LEASE_FIELDS:
            raise ValueError(label + " lease takes only " + ", ".join(sorted(_LEASE_FIELDS)))
        lease.setdefault("timeout_s", timeout_s + 1800 if type(timeout_s) is int else 9000)

        if execution is None:
            execution = self._default_execution(candidate_kind=selected_kind, native=native_dict)
        if execution not in ("compute", "local"):
            raise ValueError(label + " execution must be compute (one heval lease) or local")

        self._prepare_native(candidate_kind=selected_kind, execution=execution, native=native_dict, lease=lease)

        if type(timeout_s) is not int or timeout_s <= 0:
            raise ValueError(label + " timeout_s must be a positive integer")
        self.timeout_s = timeout_s
        if type(lease["timeout_s"]) is not int or lease["timeout_s"] < timeout_s:
            raise ValueError(label + " lease timeout_s cannot be shorter than the scorer's timeout_s")
        self.lease = lease

        # Data the framework reads in the lease (checked before local execution allowance so asset
        # transport rules produce their direct error message).
        assets = dict(assets or {})
        if assets and execution != "compute":
            raise ValueError(label + " assets travel into a lease; they need execution compute")
        if any(not isinstance(spec_item, Mapping) or set(spec_item) != {"source", "sha256"} for spec_item in assets.values()):
            raise ValueError(label + " assets map names to {source, sha256}")
        self.assets = {str(name): dict(spec_item) for name, spec_item in assets.items()}

        local_allowed = spec.allow_local_execution or (selected_kind in spec.local_candidate_kinds)
        if execution == "local" and not local_allowed:
            raise ValueError(label + f" does not allow execution='local' for candidate_kind={selected_kind!r}; use execution='compute'")
        self.execution = execution

        if execution == "compute" and native_dict.get("api_key_env") is not None:
            raise ValueError(label + " api_key_env cannot be used with execution='compute' (isolated compute leases do not forward host secrets)")

        if execution == "compute":
            if not isinstance(image, str) or not _DIGEST.search(image.strip()):
                raise ValueError(label + " image must be digest-pinned (@sha256:<64 hex>)")
            self.image = image.strip()
        elif image is not None:
            if not isinstance(image, str) or not _DIGEST.search(image.strip()):
                raise ValueError(label + " image must be digest-pinned (@sha256:<64 hex>)")
            self.image = image.strip()
        else:
            self.image = None

        if metrics is not None and (not isinstance(metrics, (list, tuple)) or not metrics or any(
                not (isinstance(m, str) and m) and not (isinstance(m, Mapping) and isinstance(m.get("id"), str)
                                                         and m["id"]) for m in metrics)):
            raise ValueError(label + " metrics must list metric ids or {id, direction} objects")
        self.metrics = None if metrics is None else [
            {"id": m, "direction": "maximize"} if isinstance(m, str) else dict(m) for m in metrics]
        if not isinstance(python, str) or not python.strip():
            raise ValueError(label + " python must name the image's interpreter")
        self.python = python
        if not isinstance(env, Mapping) or any(not isinstance(k, str) or not k or not isinstance(v, str)
                                               for k, v in env.items()):
            raise ValueError(label + " env must map names to strings")
        self.env = dict(env)
        if type(ready_timeout_s) is not int or ready_timeout_s <= 0:
            raise ValueError(label + " ready_timeout_s must be a positive integer")
        self.ready_timeout_s = ready_timeout_s
        if task_index is not None and (not isinstance(task_index, Mapping) or set(task_index) != {"path", "sha256"}
                                       or not re.fullmatch(r"[a-f0-9]{64}", str(task_index["sha256"]))):
            raise ValueError(label + " task_index is {path, sha256} of the framework's own task listing")
        self.task_index = None if task_index is None else dict(task_index)
        if type(score_only) is not bool:
            raise ValueError(label + " score_only must be a boolean")
        if baseline_reference is not None and (not isinstance(baseline_reference, str) or not baseline_reference):
            raise ValueError(label + " baseline_reference names one of the run's references")
        if score_only and baseline_reference is None:
            raise ValueError(label + " score_only scores the run's baseline reference; name it in "
                             "baseline_reference (one of task_setup.options.references)")
        self.baseline_reference = baseline_reference
        self.split = split
        self._explicit_fingerprint = native_dict.pop("fingerprint", None) if spec.fingerprint_fn is not None else None
        self.native = native_dict
        self.references: list[str] = []
        self.scored: dict = {}
        self.agentless = score_only
        if score_only:
            self.run_host = self._score_references
            self.final = self._report_references
        self.check_runtime(self.runtime(fingerprint=self.group + "@sha256:" + "0" * 64))

    # What a framework supplies ---------------------------------------------

    def capabilities(self):
        return EvaluationCapabilities(
            name=self.adapter,
            modalities=frozenset(self.spec.allowed_modalities),
            candidate_kinds=frozenset(self.spec.allowed_candidate_kinds),
        )

    def _bind_members(self, runtime: dict) -> None:
        binding = self.spec.member_binding
        if binding == "suite":
            return
        if binding == "datasets":
            runtime["datasets"] = list(self.tasks)
        elif binding == "tasks":
            runtime["tasks"] = ",".join(self.tasks)
        elif binding == "dataset_abbr":
            runtime["dataset_abbr"] = self.tasks[0]
        elif binding == "dataset":
            if "instances_path" not in self.native:
                runtime["dataset"] = self.tasks[0]
        elif binding == "environment":
            runtime["environment"] = self.tasks[0]
        elif binding == "metric":
            runtime["metric"] = self.tasks[0]
        elif binding == "profile.kind":
            profile = dict(runtime.get("profile") or {})
            profile["kind"] = self.tasks[0]
            runtime["profile"] = profile
        elif binding == "endpoint_type":
            runtime["endpoint_type"] = self.tasks[0]
        else:
            raise ValueError(f"unsupported member_binding {binding!r}")

    def _base_runtime(self, *, fingerprint: str | None = None) -> dict:
        rt = json.loads(json.dumps(self.native))
        self._bind_members(rt)
        if self.spec.include_image and self.image is not None:
            rt["image"] = self.image
        if self.spec.include_python:
            rt["python"] = self.python
        rt["timeout_s"] = self.timeout_s
        if self.env:
            rt["env"] = dict(self.env)
        if self.version is not None:
            rt["version"] = self.version
        if fingerprint is not None:
            rt["fingerprint"] = fingerprint
        return rt

    def runtime(self, *, fingerprint: str) -> dict:
        """The adapter's ``evaluator_runtime`` without the execution transport."""
        if self.spec.fingerprint_fn is None:
            return self._base_runtime(fingerprint=fingerprint)
        rt = self._base_runtime()
        target = {"suite": ",".join(self.tasks), "candidate_kind": self.candidate_kind, "evaluator_runtime": rt}
        if self.split is not None:
            target["split"] = self.split
        expected = self.spec.fingerprint_fn(target)
        if self._explicit_fingerprint is not None and self._explicit_fingerprint != expected:
            raise ValueError(f"{self.group} evaluator protocol fingerprint differs: expected {expected}, got {self._explicit_fingerprint}")
        rt["fingerprint"] = expected
        return rt

    def check_runtime(self, runtime: Mapping, *, metrics=None) -> None:
        """Refuse a runtime the framework's adapter would refuse, before any lease."""
        from multivac_rsi.evaluation_runtime import default_evaluation_registry

        cleaned = dict(runtime)
        cleaned.pop("execution", None)
        target = {
            "adapter": self.adapter,
            "modality": self.modality,
            "candidate_kind": self.candidate_kind,
            "suite": ",".join(self.tasks),
            "evaluator_runtime": cleaned,
        }
        if self.split is not None:
            target["split"] = self.split
        effective_metrics = metrics if metrics is not None else self.metrics
        if effective_metrics is not None:
            target["metrics"] = effective_metrics
        if self.spec.fingerprint_fn is not None:
            rt_for_fp = dict(cleaned)
            fp_given = rt_for_fp.get("fingerprint")
            expected = self.spec.fingerprint_fn({**target, "evaluator_runtime": rt_for_fp})
            if fp_given is not None and fp_given != expected:
                raise ValueError(f"{self.group} evaluator protocol fingerprint differs")
        if effective_metrics is not None or self.spec.fingerprint_fn is None:
            default_evaluation_registry().create("evaluation", self.adapter, target=target)

    # The preflight's view (multivac_rsi.evaluation_preflight) -------------------

    def evaluation_capabilities(self):
        return self.capabilities()

    def evaluation_fields(self):
        return {"adapter": self.adapter, "modality": self.modality, "candidate_kind": self.candidate_kind,
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"]}

    # Lifecycle ------------------------------------------------------------------

    def _check_index(self):
        if self.task_index is None:
            return None
        path = Path(str(self.task_index["path"]))
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.task_index["sha256"]:
            raise ValueError(self.group + " task index differs from its configured sha256: " + str(path))
        listed = set(json.loads(data.decode("utf-8")).get("tasks") or ())
        missing = [task for task in self.tasks if task not in listed]
        if missing:
            raise ValueError(self.group + " task index does not list " + ", ".join(missing))
        return self.task_index["sha256"]

    def runtime_packages(self):
        """The packages a compute worker needs beside multivac_rsi: the adapters, and this groups own."""
        from multivac_rsi.evaluation_runtime import adapter_package
        from multivac_rsi.plugin_trees import top_level
        return sorted({adapter_package(self.adapter), top_level(type(self))} - {"multivac_rsi"})

    def required_gpu_leases(self):
        """The ``heval`` lease this group scores in, when ``execution`` is compute and gpu > 0."""
        if self.execution != "compute":
            return ()
        gpu = int((self.lease or {}).get("gpu") or 0)
        if gpu <= 0:
            return ()
        return ({"gpu": gpu, "role": "heval",
                 "label": "the scoring lease (execution compute)"},)

    def prepare(self, context):
        from multivac_rsi.evaluation_execution import execution_config, runtime_source_identity
        index = self._check_index()
        from multivac_rsi.evaluation_execution import _identity
        for name, spec_item in self.assets.items():
            if _identity(spec_item["source"]) != spec_item["sha256"]:
                raise ValueError(self.group + " asset " + name + " differs from its configured sha256")
        evaluation = context.package.host.run_intent.to_dict()["evaluation"]
        metrics = self.metrics if self.metrics is not None else [dict(m) for m in evaluation.get("metrics", ())]
        if not metrics:
            raise ValueError(self.group + " evaluation needs metrics: options.metrics or the package's")
        protocol = {"group": self.group, "adapter": self.adapter, "image": self.image, "python": self.python,
                    "tasks": list(self.tasks), "native": self.native, "env": self.env,
                    "timeout_s": self.timeout_s, "split": self.split, "task_index_sha256": index,
                    "assets": {name: spec_item["sha256"] for name, spec_item in sorted(self.assets.items())}}
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        runtime = self.runtime(fingerprint=self.group + "-protocol@sha256:" + digest)
        self.check_runtime(runtime, metrics=metrics)
        if self.execution == "compute":
            from multivac_rsi.config_snapshot import thaw_json
            packages = self.runtime_packages()
            runtime["execution"] = thaw_json(execution_config({
                "transport": "compute", "python": self.python, "ready_timeout_s": self.ready_timeout_s,
                "lease": {"role": "heval", "image": self.image, **self.lease}, "assets": self.assets,
                "runtime_packages": packages, "runtime_source_sha256": runtime_source_identity(packages)}))
        fields = {**self.evaluation_fields(), "suite": ",".join(self.tasks), "metrics": metrics,
                  "evaluator_runtime": runtime}
        if self.split is not None:
            fields["split"] = self.split
        if self.baseline_reference is not None:
            fields["baseline"] = {"required": False, "reference_id": self.baseline_reference,
                                  "comparison": "matched_reference", "metric": metrics[0]["id"]}
        return fields

    def bind(self, context, registry, workspace):
        return None

    def reference_bound(self, reference_id, path):
        if reference_id not in self.references:
            self.references.append(reference_id)

    # Score-only runs --------------------------------------------------------------

    def _score_references(self, context) -> dict:
        """In place of an Agent session: score every bound reference, one at a time."""
        host = context.host
        broker = host.evaluation_session()
        if not self.references:
            raise ValueError(self.group + " score_only needs at least one configured reference to score")
        for reference_id in self.references:
            status = broker.submit_reference({"reference_id": reference_id})
            while status["status"] not in _TERMINAL:
                if host.budget.remaining().wall_s <= 0:
                    break
                status = broker.wait_attempt({"attempt_id": status["attempt_id"], "timeout_s": 60})
            self.scored[reference_id] = dict(status)
            host.trajectory_journal().append("score_only_reference", reference_id=reference_id,
                                             attempt_id=status.get("attempt_id"), status=status["status"])
        ok = all(row["status"] == "completed" for row in self.scored.values())
        return {"ok": ok, "stop": "references_scored", "host": "platform"}

    def _report_references(self, context, broker) -> dict:
        ok = bool(self.scored) and all(row["status"] == "completed" for row in self.scored.values())
        return {"ok": ok, "score_only": True, "group": self.group, "tasks": list(self.tasks),
                "metrics": {rid: dict(row.get("metrics") or {}) for rid, row in self.scored.items()
                            if row["status"] == "completed"},
                "references": {rid: {key: row.get(key) for key in ("attempt_id", "status", "error", "reason")
                                     if row.get(key) is not None}
                               for rid, row in self.scored.items()}}
