"""One external evaluation framework, adapted once, as a group of evaluation plugins.

A framework such as lm-evaluation-harness knows hundreds of tasks. Adapting it
one benchmark at a time would put a plugin per benchmark into some
distribution; adapting it once makes every task it knows selectable by name:
``evaluation.plugin = "lm-eval"`` with ``options.tasks``, or the shorthand
``"lm-eval:<task>"`` (``multivac_rsi.task_evaluation.resolve_task_evaluation``).

This module is what every such group shares. A framework's group subclasses
:class:`FrameworkTaskGroup` and supplies only what is the framework's: its
evaluation adapter's name and capabilities, how its native options become that
adapter's ``evaluator_runtime``, and how its own task registry is listed. No
task name is written here or in a subclass -- the configuration names tasks and
the framework accepts or refuses them (docs/EVALUATION_PLUGIN_GROUPS.md).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Mapping

#: A task name as a framework spells one; whether it exists is the framework's call.
_TASK = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,199}")
_DIGEST = re.compile(r"@sha256:[a-f0-9]{64}$")
_LEASE_FIELDS = {"gpu", "gpu_mem_gb", "cpu", "mem_gb", "disk_gb", "timeout_s", "label"}
_TERMINAL = {"completed", "failed", "cancelled"}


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
    #: Subclasses: the evaluation adapter in ``default_evaluation_registry``.
    adapter = ""
    #: Subclasses: the name the group is selected by, for messages and fingerprints.
    group = ""
    modality = "llm"

    def _configure(self, *, tasks, image, metrics, python, env, lease, ready_timeout_s, execution,
                   task_index, score_only, candidate_kind, timeout_s, split, native, baseline_reference,
                   assets=None):
        label = self.group + " evaluation"
        if isinstance(tasks, str):
            tasks = [tasks]
        if not isinstance(tasks, (list, tuple)) or not tasks:
            raise ValueError(label + " needs at least one task in options.tasks (or " + self.group + ":TASK)")
        if any(not isinstance(task, str) or not _TASK.fullmatch(task) for task in tasks) \
                or len(set(tasks)) != len(tasks):
            raise ValueError(label + " task names must be distinct framework task identifiers")
        self.tasks = tuple(tasks)
        if not isinstance(image, str) or not _DIGEST.search(image.strip()):
            raise ValueError(label + " image must be digest-pinned (@sha256:<64 hex>)")
        self.image = image.strip()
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
        if type(timeout_s) is not int or timeout_s <= 0:
            raise ValueError(label + " timeout_s must be a positive integer")
        self.timeout_s = timeout_s
        if execution not in ("compute", "local"):
            raise ValueError(label + " execution must be compute (one heval lease) or local")
        self.execution = execution
        lease = dict(lease or {})
        if set(lease) - _LEASE_FIELDS:
            raise ValueError(label + " lease takes only " + ", ".join(sorted(_LEASE_FIELDS)))
        lease.setdefault("timeout_s", timeout_s + 1800)
        if type(lease["timeout_s"]) is not int or lease["timeout_s"] < timeout_s:
            raise ValueError(label + " lease timeout_s cannot be shorter than the scorer's timeout_s")
        self.lease = lease
        if type(ready_timeout_s) is not int or ready_timeout_s <= 0:
            raise ValueError(label + " ready_timeout_s must be a positive integer")
        self.ready_timeout_s = ready_timeout_s
        # Data the framework reads in the lease (an offline dataset cache, say):
        # a leased unit mounts only its own run directory, so it travels with
        # the candidate, digest-pinned, and ``{asset:NAME}`` in env names it.
        assets = dict(assets or {})
        if assets and execution != "compute":
            raise ValueError(label + " assets travel into a lease; they need execution compute")
        if any(not isinstance(spec, Mapping) or set(spec) != {"source", "sha256"} for spec in assets.values()):
            raise ValueError(label + " assets map names to {source, sha256}")
        self.assets = {str(name): dict(spec) for name, spec in assets.items()}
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
        self.candidate_kind = str(candidate_kind)
        self.split = split
        self.native = dict(native or {})
        self.references: list[str] = []
        self.scored: dict = {}
        # A score-only run has no Agent: the plugin's main path scores the
        # bound references (``run_host``) and reports them (``final``). Only
        # then are the two hooks present, because the configured setup reads a
        # plugin's ``final`` as its whole final protocol.
        self.agentless = score_only
        if score_only:
            self.run_host = self._score_references
            self.final = self._report_references
        self.check_runtime(self.runtime(fingerprint=self.group + "@sha256:" + "0" * 64))

    # What a framework supplies ---------------------------------------------

    def capabilities(self):
        raise NotImplementedError

    def runtime(self, *, fingerprint: str) -> dict:
        """The adapter's ``evaluator_runtime`` without the execution transport."""
        raise NotImplementedError

    def check_runtime(self, runtime: Mapping) -> None:
        """Refuse a runtime the framework's adapter would refuse, before any lease."""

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
        """The packages a compute worker needs beside multivac_rsi: the adapters, and this groups own.

        Read from where they were imported, so a group or an adapter from any
        distribution reaches the worker the same way.
        """
        from multivac_rsi.evaluation_runtime import adapter_package
        from multivac_rsi.plugin_trees import top_level
        return sorted({adapter_package(self.adapter), top_level(type(self))} - {"multivac_rsi"})

    def required_gpu_leases(self):
        """The ``heval`` lease this group scores in, when ``execution`` is compute.

        It is the lease ``prepare`` puts in ``evaluator_runtime.execution``;
        declaring it lets the launch check compare it with the run's GPU
        ceilings, which it could not do from a field only ``prepare`` writes.
        """
        if self.execution != "compute":
            return ()
        return ({"gpu": int(self.lease.get("gpu") or 0), "role": "heval",
                 "label": "the scoring lease (execution compute)"},)

    def prepare(self, context):
        from multivac_rsi.evaluation_execution import execution_config, runtime_source_identity
        index = self._check_index()
        from multivac_rsi.evaluation_execution import _identity
        for name, spec in self.assets.items():
            if _identity(spec["source"]) != spec["sha256"]:
                raise ValueError(self.group + " asset " + name + " differs from its configured sha256")
        evaluation = context.package.host.run_intent.to_dict()["evaluation"]
        metrics = self.metrics if self.metrics is not None else [dict(m) for m in evaluation.get("metrics", ())]
        if not metrics:
            raise ValueError(self.group + " evaluation needs metrics: options.metrics or the package's")
        protocol = {"group": self.group, "adapter": self.adapter, "image": self.image, "python": self.python,
                    "tasks": list(self.tasks), "native": self.native, "env": self.env,
                    "timeout_s": self.timeout_s, "split": self.split, "task_index_sha256": index,
                    "assets": {name: spec["sha256"] for name, spec in sorted(self.assets.items())}}
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        runtime = self.runtime(fingerprint=self.group + "-protocol@sha256:" + digest)
        self.check_runtime(runtime)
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
            # The one reference a session binds is the baseline it declares.
            fields["baseline"] = {"required": False, "reference_id": self.baseline_reference,
                                  "comparison": "matched_reference", "metric": metrics[0]["id"]}
        return fields

    def bind(self, context, registry, workspace):
        # The framework's adapter is already in the registry by name, and the
        # setup gives every session the Host runtime context its lease needs.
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
