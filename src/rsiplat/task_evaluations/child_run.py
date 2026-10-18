"""A lower-layer run, scored as the evaluation of a harness for its Agent.

This is the step from one RSI layer to the next: the parent Agent's candidate is
the harness of the child Agent, and a candidate's score is what complete child
runs achieve with it (``rsiplat.child_runs``).
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time

from rsiplat.adapters import EvaluationReceipt
from rsiplat.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend

ADAPTER = "child_run"
CANDIDATE_KIND = "child_harness"
METRICS = ("child_score", "child_score_min", "child_score_max", "child_runs", "child_score_gain")
_SOURCES = ("task_evaluations/child_run.py", "child_runs.py", "run_config.py")


def validate_candidate(path) -> dict:
    """A child harness candidate: ``harness/`` for the child Agent, optional ``settings.json``.

    ``settings.json`` maps JSON pointers the child config opens (``parent_mutable``)
    to values. Nothing else is accepted.
    """
    from rsiplat.self_iteration import validate_harness
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("a child harness candidate must be a directory")
    names = {item.name for item in root.iterdir()}
    if "harness" not in names or names - {"harness", "settings.json"}:
        raise ValueError("a child harness candidate holds harness/ and optionally settings.json")
    validate_harness(root / "harness")
    settings = {}
    if "settings.json" in names:
        item = root / "settings.json"
        if item.is_symlink() or not item.is_file() or item.stat().st_size > 65536:
            raise ValueError("settings.json must be a small regular file")
        settings = json.loads(item.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("settings.json must map JSON pointers to values")
    return settings


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class ChildRunEvaluation:
    """Score a child harness by running the child run config with it.

    Each evaluation starts ``repeats`` scoring children and scores the mean of
    their values. ``score.source`` ``final`` reads the child's fixed final
    protocol (``task_finalization.metrics[score.candidate][score.metric]``);
    ``selected_attempt`` reads the primary metric the child's Broker recorded for
    the attempt its Agent selected (no extra evaluation, but the child Agent's
    own choice among its attempts). A final score with ``relative_to`` (a final
    reference of the child, such as its unchanged model) is the difference
    between the candidate and that reference in the same child run. A child
    whose Agent finished without a selected candidate scores
    ``failed_child_score`` when that is set; a child that failed to run fails
    the evaluation.

    ``patch`` is fixed by the parent config author (for example a shorter stop
    policy for the child): a JSON merge patch or a list of them, applied in
    order. ``budget`` is carved from this run for each child.
    """

    def __init__(self, *, child_config, reference_id, score, repeats=1, patch=None, budget=None, limits=None,
                 failed_child_score=None, python=None):
        from rsiplat.child_runs import ChildLimits
        if isinstance(child_config, str):
            if not Path(child_config).is_absolute():
                raise ValueError("child_config must be an absolute path (use {config_dir}) or a bound config")
            self.source = Path(child_config)
            if not self.source.is_file():
                raise ValueError("child_config is missing")
            self.source_raw = json.loads(self.source.read_text(encoding="utf-8"))
        elif isinstance(child_config, dict):
            self.source, self.source_raw = dict(child_config), dict(child_config)
        else:
            raise ValueError("child_config must be a path or a run config object")
        if not isinstance(reference_id, str) or not reference_id:
            raise ValueError("child-run evaluation requires a baseline reference_id")
        self.reference_id = reference_id
        if not isinstance(score, dict) or set(score) - {"source", "candidate", "metric", "relative_to"} \
                or "source" not in score:
            raise ValueError("score selects source (final or selected_attempt), and for final candidate and metric")
        if score["source"] == "final":
            if not isinstance(score.get("candidate"), str) or not isinstance(score.get("metric"), str):
                raise ValueError("a final score names the child's final candidate and metric")
            if not isinstance(score.get("relative_to", ""), str):
                raise ValueError("score.relative_to names a final reference of the child")
        elif score["source"] != "selected_attempt" or set(score) != {"source"}:
            raise ValueError("score.source must be final or selected_attempt")
        self.score = dict(score)
        if type(repeats) is not int or not 1 <= repeats <= 16:
            raise ValueError("repeats must be an integer from 1 to 16")
        self.repeats = repeats
        if failed_child_score is not None and (isinstance(failed_child_score, bool)
                                               or not isinstance(failed_child_score, (int, float))):
            raise ValueError("failed_child_score must be a number or null")
        self.failed_child_score = failed_child_score
        from rsiplat.child_runs import overlay_list
        self.patch, self.budget = overlay_list(patch or [], "child patch"), dict(budget or {})
        if self.budget:
            from dataclasses import fields
            from rsiplat.spec import BudgetSpec
            unknown = set(self.budget) - {f.name for f in fields(BudgetSpec)}
            if unknown:
                raise ValueError("unknown child budget fields: " + ", ".join(sorted(unknown)))
        self.limits = ChildLimits.from_mapping(limits)
        if self.limits.max_concurrent < 1:
            raise ValueError("child runs need max_concurrent >= 1")
        self.python = python
        self.service = None
        self.baseline_reference = None

    def prepare(self, context):
        from rsiplat.child_runs import validate_mutable
        validate_mutable(self.source_raw.get("parent_mutable", []))
        root = Path(__file__).parents[1]
        manifest = {"child_config": self.source_raw, "patch": self.patch, "budget": self.budget, "score": self.score,
                    "repeats": self.repeats, "failed_child_score": self.failed_child_score,
                    "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _SOURCES}}
        self.fingerprint = "child-run@sha256:" + hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND,
                "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"],
                "metrics": [{"id": "child_score", "direction": "maximize", "minimum_delta": 0.0},
                            {"id": "child_score_gain", "direction": "maximize", "public": True}],
                "evaluator_runtime": {"fingerprint": self.fingerprint, "timeout_s": self.limits.timeout_s},
                "baseline": {"required": True, "reference_id": self.reference_id,
                             "comparison": "reference_child_harness", "metric": "child_score"}}

    def bind(self, context, registry, workspace):
        from rsiplat.child_runs import ChildAction, ChildRunService
        host = context.host
        self.service = ChildRunService(host, source=self.source, patch=self.patch, budget=self.budget,
                                       limits=self.limits, python=self.python)
        host.bind_child_action(ChildAction(self.service, workspace))
        scorer = ChildRunScorer(self, Path(workspace).resolve(), host.run_dir / "heval/baseline_receipt.json")

        def adapter(target):
            if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
                raise ValueError("child-run evaluator fingerprint differs from the bound protocol")
            if any(metric.get("id") not in METRICS for metric in target.get("metrics", ())):
                raise ValueError("unsupported child-run metric")
            return scorer

        def backend(target):
            adapter(target)
            # Each evaluation runs its own children; several can be in flight.
            return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=ADAPTER,
                modalities=frozenset({"*"}), candidate_kinds=frozenset({CANDIDATE_KIND})),
                max_workers=self.limits.max_concurrent)
        registry.register("evaluation", ADAPTER, adapter)
        registry.register("evaluation_backend", ADAPTER, backend)

    def reference_bound(self, reference_id, path):
        self.baseline_reference = Path(path)

    def candidate_digest(self, path):
        from rsiplat.artifacts import path_identity
        validate_candidate(path)
        return path_identity(path)["sha256"]

    def close(self, context):
        if self.service is not None:
            self.service.close()


class ChildRunScorer:
    """Adapter: one evaluation is ``repeats`` scoring children of one candidate."""

    name = ADAPTER

    def __init__(self, plugin: ChildRunEvaluation, forbidden_agent_root: Path, baseline_receipt_path: Path):
        self.plugin, self.forbidden_agent_root = plugin, forbidden_agent_root
        self.baseline_receipt_path = baseline_receipt_path

    def _start(self, harness: Path, settings) -> str:
        from rsiplat.child_runs import ChildRunError
        while True:
            try:
                return self.plugin.service.start(purpose="scoring", harness=harness, settings=settings)
            except ChildRunError as error:
                if error.code != "busy":
                    raise
            time.sleep(30)

    def _value(self, record) -> float:
        from rsiplat.child_runs import selected_attempt_value
        score, result = self.plugin.score, record["result"]
        finalization = result.get("task_finalization") or {}
        if score["source"] == "final":
            metrics = finalization.get("metrics") or {}
            value = (metrics.get(score["candidate"]) or {}).get(score["metric"])
            if score.get("relative_to") and _number(value):
                base = (metrics.get(score["relative_to"]) or {}).get(score["metric"])
                value = value - base if _number(base) else None
        else:
            value = selected_attempt_value(Path(record["run_dir"])) if finalization.get("ok") else None
        if _number(value):
            return float(value)
        if self.plugin.failed_child_score is not None and finalization and finalization.get("ok") is False:
            return float(self.plugin.failed_child_score)
        raise EvaluationExecutionError("a scoring child run did not produce its score; see its run directory",
                                       kind="infrastructure")

    def score(self, candidate, target, *, run_dir: Path) -> EvaluationReceipt:
        context = target.get("execution_context", {})
        reference = context.get("purpose") == "reference"
        path = Path(candidate).resolve()
        if reference and (self.plugin.baseline_reference is None or path != self.plugin.baseline_reference.resolve()):
            raise ValueError("baseline must be the Host-bound reference child harness")
        if not reference and path.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        settings = validate_candidate(path)
        children = [self._start(path / "harness", settings) for _ in range(self.plugin.repeats)]
        records = [self.plugin.service.wait(child) for child in children]
        values = [self._value(record) for record in records]
        metrics = {"child_score": statistics.fmean(values), "child_score_min": min(values),
                   "child_score_max": max(values), "child_runs": float(len(values))}
        if reference:
            metrics["child_score_gain"] = 0.0
        elif self.baseline_receipt_path.is_file():
            baseline = json.loads(self.baseline_receipt_path.read_text(encoding="utf-8"))
            if baseline.get("evaluator_fingerprint") == self.plugin.fingerprint:
                metrics["child_score_gain"] = metrics["child_score"] - float(baseline["metrics"]["child_score"])
        receipt = EvaluationReceipt(ADAPTER, self.plugin.fingerprint, str(context.get("candidate_sha256") or "") or None,
            metrics, str(Path(run_dir) / "receipt.json"),
            {"purpose": "reference" if reference else "candidate", "children": children, "values": values,
             "requester": context.get("requester"), **({"reference_id": context["reference_id"]} if reference else {})})
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        if reference:
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def prepare(self, target, *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def receipt(self):
        return getattr(self, "_receipt", None)

    def project_feedback(self, receipt, *, policy):
        names = set(policy.get("metrics", ()))
        return {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}
