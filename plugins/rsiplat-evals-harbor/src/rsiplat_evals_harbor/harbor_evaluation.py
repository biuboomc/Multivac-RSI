"""Harbor scoring for the public evaluation lifecycle.

One adapter serves every Harbor evaluation (``harbor_weights``: a checkpoint;
``harbor_harness``: an Agent harness on fixed weights). The Broker receives a
numeric receipt for the frozen candidate: Harbor's
reported mean reward as ``accuracy``, the share of trials that raised as
``errored_trial_rate``, and the gain over the bound reference when one exists.

The receipt also names what produced the number where the scorer had a choice:
``delivery``, the mechanism a candidate harness reached the model through. Two
deliveries are two protocols (the fingerprint differs), so their scores are
never compared, and a reader of a receipt can tell which one it is.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

from rsiplat.adapters import EvaluationReceipt
from rsiplat.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend

NAME = "harbor_weights"
METRICS = frozenset({"accuracy", "accuracy_gain", "errored_trial_rate"})


def evaluator_fingerprint(protocol: Mapping[str, object], *, extra_sources=()) -> str:
    """Identity of the evaluation: its code, the staged runtime and the protocol.

    ``extra_sources`` names further modules (beside this one) whose code decides
    what is scored, such as ``harbor_harness.py`` for a harness candidate.
    """
    from rsiplat_evals_harbor.harbor_weights import runtime_manifest
    manifest = {"plugin_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scorer_source_sha256": hashlib.sha256(Path(__file__).with_name("harbor_weights.py").read_bytes()).hexdigest(),
                "runtime_sources": runtime_manifest(), "protocol": protocol}
    if extra_sources:
        manifest["extra_sources"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                     for name in sorted(extra_sources)}
    return "harbor@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()


class HarborEvaluationAdapter:
    name = NAME

    def __init__(self, scorer, split, fingerprint, baseline_receipt_path=None, name=NAME,
                 baseline_reference_id=None):
        self.scorer, self.split, self.fingerprint = scorer, split, fingerprint
        self.name = name
        self.baseline_receipt_path = baseline_receipt_path
        self.baseline_reference_id = baseline_reference_id
        self._receipt = None

    def prepare(self, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _baseline(self):
        if self.baseline_receipt_path is None or not Path(self.baseline_receipt_path).is_file():
            return None
        baseline = json.loads(Path(self.baseline_receipt_path).read_text(encoding="utf-8"))
        if baseline.get("evaluator_fingerprint") != self.fingerprint:
            raise ValueError("baseline was measured under a different evaluation protocol")
        return float(baseline["metrics"]["accuracy"])

    def score(self, candidate, target, *, run_dir):
        if target.get("split") != self.split:
            raise ValueError("configured Harbor split differs from the bound dataset")
        self.prepare(target, run_dir=run_dir)
        context = target.get("execution_context", {})
        reference = context.get("purpose") == "reference"
        baseline_score = None if reference else self._baseline()
        try:
            scores = (self.scorer(Path(candidate), baseline=True) if reference
                      else self.scorer(Path(candidate), provenance=context.get("artifact_source")))
        except (OSError, RuntimeError) as error:
            raise EvaluationExecutionError(str(error), kind="infrastructure") from error
        total = int(scores["n_total"])
        if total <= 0:
            raise ValueError("Harbor job reported no trials")
        if int(scores["n_errored_trials"]) >= total:
            # Not a score of zero: no trial ever reached the candidate (v02gpu-c2-aime26-20261115a
            # recorded a 0.0 reference from 120 trials that all failed to start their sandbox).
            kinds = ", ".join(sorted(scores.get("errors_by_type") or {})) or "unknown"
            raise EvaluationExecutionError(f"every Harbor trial errored ({total}/{total}: {kinds})",
                                           kind="infrastructure")
        metrics = {"accuracy": float(scores["harbor_score"]),
                   "errored_trial_rate": int(scores["n_errored_trials"]) / total}
        if reference:
            metrics["accuracy_gain"] = 0.0
        elif baseline_score is not None:
            metrics["accuracy_gain"] = metrics["accuracy"] - baseline_score
        receipt = EvaluationReceipt(self.name, self.fingerprint, str(context.get("candidate_sha256") or "") or None, metrics,
                                    str(run_dir / "receipt.json"),
                                    {"trials": total, "split": self.split, "errors_by_type": scores.get("errors_by_type", {}),
                                     "host_evidence": scores.get("generation"), "purpose": "reference" if reference else "candidate",
                                     "requester": context.get("requester"),
                                     # How the candidate reached the model, when the scorer has a
                                     # choice of mechanisms: a score says nothing without it.
                                     **({"delivery": str(scores["delivery"])} if scores.get("delivery") else {}),
                                     # How many prompts the token proxy cut, and whether each kept
                                     # its system message (``harbor_weights.proxy_prompts``).
                                     **({"proxy_prompts": dict(scores["proxy_prompts"])}
                                        if isinstance(scores.get("proxy_prompts"), Mapping) else {}),
                                     **({"reference_id": context["reference_id"]} if reference else {})})
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        if reference and self.baseline_receipt_path is not None and self._is_gain_baseline(context):
            Path(self.baseline_receipt_path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.baseline_receipt_path).write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def _is_gain_baseline(self, context):
        """Whether this reference is the one candidates' ``accuracy_gain`` is measured against.

        A run may declare several references -- a no-harness control arm beside
        the compared reference -- and each is measured as itself. Only the
        configured ``baseline.reference_id`` becomes the baseline receipt;
        otherwise the arm measured last would silently become what every
        candidate is compared with.
        """
        return self.baseline_reference_id is None or context.get("reference_id") == self.baseline_reference_id

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy):
        names = set(policy.get("metrics", ())) if policy.get("feedback", "aggregate") == "aggregate" else set()
        return {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}


def register_harbor_evaluation(registry, *, scorer, protocol, split, baseline_receipt_path=None, max_parallel=1,
                               name=NAME, candidate_kind="weights", extra_sources=(), baseline_reference_id=None):
    """Register one Harbor evaluation under ``name``; ``candidate_kind`` is what it scores.

    ``baseline_reference_id`` names the reference whose measurement becomes the
    gain baseline; other references the run declares are measured as themselves.
    ``None`` keeps the earlier behaviour, where the last reference measured wins.
    """
    fingerprint = evaluator_fingerprint(protocol, extra_sources=extra_sources)

    def adapter(target):
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("Harbor evaluator fingerprint differs from the bound protocol")
        if target.get("split") != split:
            raise ValueError("configured Harbor split differs from the bound dataset")
        if any(metric.get("id") not in METRICS for metric in target.get("metrics", ())):
            raise ValueError("unsupported Harbor metric")
        return HarborEvaluationAdapter(scorer, split, fingerprint, baseline_receipt_path, name=name,
                                       baseline_reference_id=baseline_reference_id)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=name, modalities=frozenset({"llm"}),
                                                                         candidate_kinds=frozenset({candidate_kind})),
                                         max_workers=max_parallel)
    registry.register("evaluation", name, adapter)
    registry.register("evaluation_backend", name, backend)
    return fingerprint
