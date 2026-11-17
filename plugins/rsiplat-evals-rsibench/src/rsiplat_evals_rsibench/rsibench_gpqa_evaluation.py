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

from rsiplat.adapters import EvaluationReceipt
from rsiplat.eval_contract import EvalProfile
from rsiplat.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend


def evaluator_fingerprint(profile: EvalProfile, image: str, runtime_options: Mapping[str, object] | None = None) -> str:
    from rsiplat.plugin_trees import package_file
    from rsiplat.plugin_trees import package_file
    options = dict(runtime_options or {})
    options = {"serve_timeout_s":float(options.get("serve_timeout_s",7200)),
               "triton_cache_manager":str(options.get("triton_cache_manager","native")),
               'queue_timeout_s':float(options.get('queue_timeout_s',172800)),
               'execution_timeout_s':float(options.get('execution_timeout_s',7200))}
    manifest = {"plugin_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inference_source_sha256": hashlib.sha256(Path(__file__).with_name("rsibench_gpqa_weights.py").read_bytes()).hexdigest(),
                "cache_compat_source_sha256": hashlib.sha256(package_file("rsiplat/runtime_compat/triton_cache.py").read_bytes()).hexdigest(),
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
                from rsiplat.monitor import payload_digest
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
                                     **_session_tokens(run_dir)})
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
