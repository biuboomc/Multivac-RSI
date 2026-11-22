"""RSIBench GPQA task plugin for the public evaluation lifecycle.

Private task items and checkpoint inference are owned by this plugin.
The shared Broker receives a numeric receipt for the frozen checkpoint.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

from multivac_rsi import outcome_classes
from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.eval_contract import EvalProfile
from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend


def evaluator_fingerprint(profile: EvalProfile, image: str, runtime_options: Mapping[str, object] | None = None) -> str:
    from multivac_rsi.plugin_trees import package_file
    from multivac_rsi.plugin_trees import package_file
    options = dict(runtime_options or {})
    options = {"serve_timeout_s":float(options.get("serve_timeout_s",7200)),
               "triton_cache_manager":str(options.get("triton_cache_manager","native")),
               'queue_timeout_s':float(options.get('queue_timeout_s',172800)),
               'execution_timeout_s':float(options.get('execution_timeout_s',7200))}
    manifest = {"plugin_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inference_source_sha256": hashlib.sha256(Path(__file__).with_name("rsibench_gpqa_weights.py").read_bytes()).hexdigest(),
                "cache_compat_source_sha256": hashlib.sha256(package_file("multivac_rsi/runtime_compat/triton_cache.py").read_bytes()).hexdigest(),
                "runtime_options":options,
                "items": [asdict(item) for item in profile.items], "image": image,
                "protocol": {"temperature": 0, "max_tokens": 2048, "enable_thinking": False,
                             "answer_format": "FINAL: X", "dataset_order": profile.official_eval.dataset_order}}
    return "rsibench-gpqa@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _session_tokens(run_dir: Path) -> dict:
    """Per-session token totals a harness scorer left beside the receipt, if any."""
    path = Path(run_dir) / "session_tokens.json"
    if not path.is_file():
        return {}
    try:
        return {"session_tokens": json.loads(path.read_text(encoding="utf-8"))}
    except ValueError:
        return {}


#: Per-question session status a harness scorer leaves beside the receipt
#: (``{question id: "ok" | "timeout" | "error"}``); a weights scorer leaves none.
SESSION_STATUS = "session_status.json"


def _session_status(run_dir: Path) -> dict[str, str]:
    path = Path(run_dir) / SESSION_STATUS
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return {str(key): str(item) for key, item in value.items()} if isinstance(value, dict) else {}


def item_outcome(letter: object, status: str | None = None) -> str:
    """One question's outcome class (``multivac_rsi.outcome_classes``).

    A harness session speaks first: one that ran out its deadline is a
    ``timeout``, one that failed otherwise an ``error``. Then the answer: a
    letter A-D is ``scored`` (right or wrong); no ``FINAL:`` letter at all is
    ``no_submission`` -- the questions ``invalid_answer_rate`` counts.
    """
    if status == "timeout":
        return outcome_classes.TIMEOUT
    if status is not None and status != "ok":
        return outcome_classes.ERROR
    return outcome_classes.SCORED if letter in {"A", "B", "C", "D"} else outcome_classes.NO_SUBMISSION


def item_outcomes(profile: EvalProfile, answers: Mapping[str, object],
                  statuses: Mapping[str, str] | None = None) -> dict[str, object] | None:
    """The receipt's outcome record: a class per question and ``accuracy`` over the scored ones.

    ``None`` when question ids repeat, so a record never disagrees with ``samples``.
    """
    statuses = dict(statuses or {})
    classes = {item.id: item_outcome(answers.get(item.id), statuses.get(item.id)) for item in profile.items}
    if len(classes) != len(profile.items):
        return None
    return outcome_classes.summarize(
        classes, {item.id: 1.0 if answers.get(item.id) == item.answer else 0.0 for item in profile.items},
        metric="accuracy")


class GpqaEvaluationAdapter:
    name = "rsibench_gpqa_heval"

    def __init__(self, scorer: object, profile: EvalProfile, fingerprint: str, baseline_score: float | None = None,
                 baseline_receipt_path: Path | None = None):
        self.scorer, self.profile, self.fingerprint = scorer, profile, fingerprint
        self._receipt = None
        self.baseline_score = baseline_score
        self.baseline_receipt_path = baseline_receipt_path

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt:
        if target.get("split") != self.profile.official_eval.dataset_order:
            raise ValueError("configured GPQA split differs from the private profile")
        context = target.get("execution_context", {})
        reference = context.get("purpose") == "reference"
        baseline_score = self.baseline_score
        if self.baseline_receipt_path is not None and not reference:
            baseline = json.loads(self.baseline_receipt_path.read_text(encoding="utf-8"))
            if baseline.get("evaluator_fingerprint") != self.fingerprint:
                raise ValueError("baseline was measured under a different evaluation protocol")
            reference_path = getattr(self.scorer, "baseline_reference", None)
            if reference_path is not None:
                from multivac_rsi.monitor import payload_digest
                if baseline.get("model_fingerprint") != payload_digest(kind="weights", answers={}, path=reference_path):
                    raise ValueError("baseline receipt differs from bound reference model")
            baseline_score = float(baseline["metrics"]["accuracy"])
        # A scorer that keeps per-session evidence is told where this
        # evaluation's run directory is (heval/evaluation_runs/<attempt>).
        import inspect
        try:
            where = {"run_dir": run_dir} if "run_dir" in inspect.signature(self.scorer).parameters else {}
        except (TypeError, ValueError):
            where = {}
        answers = self.scorer(Path(candidate), self.profile, baseline=True, **where) if reference else self.scorer(
            Path(candidate),self.profile,provenance=context.get('artifact_source'), **where)
        correct = sum(answers.get(item.id) == item.answer for item in self.profile.items)
        count = len(self.profile.items)
        if not count:
            raise ValueError("GPQA evaluation profile is empty")
        invalid = sum(answers.get(item.id) not in {"A", "B", "C", "D"} for item in self.profile.items)
        metrics = {"accuracy": correct / count, "invalid_answer_rate": invalid / count}
        outcomes = item_outcomes(self.profile, answers, _session_status(run_dir))
        if reference:
            metrics["accuracy_gain"] = 0.0
        elif baseline_score is not None:
            metrics["accuracy_gain"] = correct / count - baseline_score
        receipt = EvaluationReceipt(self.name, self.fingerprint, str(target.get("execution_context", {}).get("candidate_sha256") or "") or None,
                                    metrics,
                                    str(run_dir / "receipt.json"),
                                    {"samples": count, "split": self.profile.official_eval.dataset_order, "invalid_answers": invalid,
                                     "purpose": "reference" if reference else "candidate", "requester": context.get("requester"),
                                     **({"reference_id": context["reference_id"]} if reference else {}),
                                     **_session_tokens(run_dir),
                                     # Beside the metrics, never in them (``item_outcomes``).
                                     **({outcome_classes.METADATA_KEY: outcomes} if outcomes else {})})
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        if reference and self.baseline_receipt_path is not None:
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def receipt(self) -> EvaluationReceipt | None:
        return self._receipt

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        names = set(policy.get("metrics", ()))
        return {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}


def register_gpqa_evaluation(registry: object, *, scorer: object, profile: EvalProfile, image: str,
                             baseline_score: float | None = None, baseline_receipt_path: Path | None = None) -> str:
    """Explicit Host plugin registration; no task imports in shared runtime."""
    fingerprint = evaluator_fingerprint(profile, image, getattr(scorer,"runtime_fingerprint_options",None))
    def adapter(target):
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("GPQA evaluator fingerprint differs from bound profile/image/protocol")
        if target.get("split") != profile.official_eval.dataset_order:
            raise ValueError("configured GPQA split differs from the private profile")
        names = {"accuracy", "invalid_answer_rate"} | ({"accuracy_gain"} if baseline_score is not None or baseline_receipt_path is not None else set())
        if any(metric.get("id") not in names for metric in target.get("metrics", ())):
            raise ValueError("unsupported GPQA metric")
        return GpqaEvaluationAdapter(scorer, profile, fingerprint, baseline_score, baseline_receipt_path)
    def backend(target):
        adapter(target)  # Verify the bound protocol before accepting execution.
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=GpqaEvaluationAdapter.name,
            modalities=frozenset({"llm"}), candidate_kinds=frozenset({"weights"})))
    registry.register("evaluation", GpqaEvaluationAdapter.name, adapter)
    registry.register("evaluation_backend", GpqaEvaluationAdapter.name, backend)
    return fingerprint
