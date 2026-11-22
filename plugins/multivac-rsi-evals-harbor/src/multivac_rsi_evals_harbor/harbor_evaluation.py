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

from multivac_rsi import outcome_classes
from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend

NAME = "harbor_weights"
METRICS = frozenset({"accuracy", "accuracy_gain", "errored_trial_rate"})
#: The Harbor exception that says the candidate ran out of its own time. Harbor
#: still runs the verifier afterwards, so such a trial carries a reward (0 on
#: AIME) and counts in ``accuracy`` as a wrong answer, as before.
TIMEOUT_EXCEPTIONS = frozenset({"AgentTimeoutError"})


def trial_results(job_dir):
    """Each trial's exception type and reward, from the ``result.json`` Harbor writes per trial.

    ``{trial name: {"exception_type": str | None, "reward": float | None}}``,
    or ``None`` when the job directory cannot be read. Harbor removes a retried
    attempt's directory, so what is left is one entry per counted trial.
    """
    rows = {}
    try:
        paths = sorted(Path(job_dir).glob("*/result.json"))
        for path in paths:
            value = json.loads(path.read_text(encoding="utf-8"))
            name = value.get("trial_name") if isinstance(value, Mapping) else None
            if not isinstance(name, str) or not name or name in rows:
                return None
            failure = value.get("exception_info")
            kind = failure.get("exception_type") if isinstance(failure, Mapping) else None
            verdict = value.get("verifier_result")
            rewards = verdict.get("rewards") if isinstance(verdict, Mapping) else None
            reward = None
            if isinstance(rewards, Mapping):
                reward = rewards.get("reward", next(iter(rewards.values())) if len(rewards) == 1 else None)
            if isinstance(reward, bool) or not isinstance(reward, (int, float)):
                reward = None
            rows[name] = {"exception_type": str(kind) if kind is not None else None,
                          "reward": float(reward) if reward is not None else None}
    except (OSError, ValueError, AttributeError):
        return None
    return rows


def trial_outcome(row):
    """One trial's outcome class (``multivac_rsi.outcome_classes``).

    ``scored``: the trial raised nothing and the verifier wrote a reward (an
    AIME answer that is missing or wrong is scored 0 by the task's own
    verifier). ``timeout``: the agent ran out of its time
    (:data:`TIMEOUT_EXCEPTIONS`). ``error``: anything else that raised -- a
    sandbox, a verifier or a reward file fault, an API usage limit -- or a
    trial that raised nothing yet has no reward.
    """
    kind = row.get("exception_type")
    if kind is None:
        return outcome_classes.SCORED if row.get("reward") is not None else outcome_classes.ERROR
    return outcome_classes.TIMEOUT if kind in TIMEOUT_EXCEPTIONS else outcome_classes.ERROR


def trial_outcomes(scores):
    """The receipt's outcome record, or ``None`` when Harbor's trial records do not account for every trial.

    Beside the metrics, never in them: ``accuracy`` stays Harbor's own mean,
    with a timed-out trial counted as the wrong answer it was scored.
    """
    rows = scores.get("trial_results")
    if not isinstance(rows, Mapping) or not rows or len(rows) != int(scores.get("n_total") or 0):
        return None
    classes = {name: trial_outcome(row) for name, row in rows.items()}
    return outcome_classes.summarize(classes, {name: row["reward"] for name, row in rows.items()
                                               if row.get("reward") is not None}, metric="accuracy")


def evaluator_fingerprint(protocol: Mapping[str, object], *, extra_sources=()) -> str:
    """Identity of the evaluation: its code, the staged runtime and the protocol.

    ``extra_sources`` names further modules (beside this one) whose code decides
    what is scored, such as ``harbor_harness.py`` for a harness candidate.
    """
    from multivac_rsi_evals_harbor.harbor_weights import runtime_manifest
    manifest = {"plugin_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scorer_source_sha256": hashlib.sha256(Path(__file__).with_name("harbor_weights.py").read_bytes()).hexdigest(),
                "runtime_sources": runtime_manifest(), "protocol": protocol}
    if extra_sources:
        manifest["extra_sources"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                     for name in sorted(extra_sources)}
    return "harbor@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()


class HarborEvaluationAdapter:
    name = NAME

    def __init__(self, scorer, splits, fingerprint, baseline_receipt_path=None, name=NAME,
                 baseline_reference_id=None):
        #: Every split this evaluation scores, each on its own dataset. One of
        #: them is the gate's; the others are what a final or report target names.
        self.splits = (splits,) if isinstance(splits, str) else tuple(splits)
        self.scorer, self.fingerprint = scorer, fingerprint
        self.name = name
        self.baseline_receipt_path = baseline_receipt_path
        self.baseline_reference_id = baseline_reference_id
        self._receipt = None

    def prepare(self, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _baseline_path(self, split):
        """Where this split's gain baseline is kept.

        One split keeps the configured path, so nothing moves for the runs that
        have one. Several splits each keep their own file beside it: a gain is
        the difference between two numbers measured on the same problems, and a
        held-out split's reference is not the gate's.
        """
        if self.baseline_receipt_path is None or len(self.splits) == 1:
            return self.baseline_receipt_path
        path = Path(self.baseline_receipt_path)
        return path.with_name("%s-%s%s" % (path.stem, split, path.suffix))

    def _baseline(self, split):
        path = self._baseline_path(split)
        if path is None or not Path(path).is_file():
            return None
        baseline = json.loads(Path(path).read_text(encoding="utf-8"))
        if baseline.get("evaluator_fingerprint") != self.fingerprint:
            raise ValueError("baseline was measured under a different evaluation protocol")
        if baseline.get("metadata", {}).get("split") not in (None, split):
            raise ValueError("baseline was measured on a different split")
        return float(baseline["metrics"]["accuracy"])

    def score(self, candidate, target, *, run_dir):
        split = target.get("split")
        if split not in self.splits:
            raise ValueError("configured Harbor split differs from the bound datasets")
        self.prepare(target, run_dir=run_dir)
        context = target.get("execution_context", {})
        reference = context.get("purpose") == "reference"
        baseline_score = None if reference else self._baseline(split)
        try:
            scores = (self.scorer(Path(candidate), baseline=True, split=split) if reference
                      else self.scorer(Path(candidate), provenance=context.get("artifact_source"), split=split))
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
        outcomes = trial_outcomes(scores)
        if reference:
            metrics["accuracy_gain"] = 0.0
        elif baseline_score is not None:
            metrics["accuracy_gain"] = metrics["accuracy"] - baseline_score
        receipt = EvaluationReceipt(self.name, self.fingerprint, str(context.get("candidate_sha256") or "") or None, metrics,
                                    str(run_dir / "receipt.json"),
                                    {"trials": total, "split": split, "errors_by_type": scores.get("errors_by_type", {}),
                                     "host_evidence": scores.get("generation"), "purpose": "reference" if reference else "candidate",
                                     "requester": context.get("requester"),
                                     # How the candidate reached the model, when the scorer has a
                                     # choice of mechanisms: a score says nothing without it.
                                     **({"delivery": str(scores["delivery"])} if scores.get("delivery") else {}),
                                     # How many prompts the token proxy cut, and whether each kept
                                     # its system message (``harbor_weights.proxy_prompts``).
                                     **({"proxy_prompts": dict(scores["proxy_prompts"])}
                                        if isinstance(scores.get("proxy_prompts"), Mapping) else {}),
                                     **({"reference_id": context["reference_id"]} if reference else {}),
                                     # Each trial's class (``trial_outcomes``); absent when Harbor's
                                     # trial records do not cover every trial, so it reads unclassified.
                                     **({outcome_classes.METADATA_KEY: outcomes} if outcomes else {})})
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        if reference and self.baseline_receipt_path is not None and self._is_gain_baseline(context):
            path = Path(self._baseline_path(split))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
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


def register_harbor_evaluation(registry, *, scorer, protocol, split, splits=None, baseline_receipt_path=None,
                               max_parallel=1, name=NAME, candidate_kind="weights", extra_sources=(),
                               baseline_reference_id=None):
    """Register one Harbor evaluation under ``name``; ``candidate_kind`` is what it scores.

    ``split`` is the split the gate scores and ``splits`` every split this
    evaluation accepts -- one dataset per split, so a run may gate on one year's
    problems and hold another's out. It defaults to ``(split,)``, which is one
    split and nothing else, as before.

    ``baseline_reference_id`` names the reference whose measurement becomes the
    gain baseline; other references the run declares are measured as themselves.
    ``None`` keeps the earlier behaviour, where the last reference measured wins.
    """
    accepted = tuple(splits) if splits else (split,)
    if split not in accepted:
        raise ValueError("the gate's split must be one this evaluation accepts")
    fingerprint = evaluator_fingerprint(protocol, extra_sources=extra_sources)

    def adapter(target):
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("Harbor evaluator fingerprint differs from the bound protocol")
        if target.get("split") not in accepted:
            raise ValueError("configured Harbor split differs from the bound datasets")
        if any(metric.get("id") not in METRICS for metric in target.get("metrics", ())):
            raise ValueError("unsupported Harbor metric")
        return HarborEvaluationAdapter(scorer, accepted, fingerprint, baseline_receipt_path, name=name,
                                       baseline_reference_id=baseline_reference_id)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=name, modalities=frozenset({"llm"}),
                                                                         candidate_kinds=frozenset({candidate_kind})),
                                         max_workers=max_parallel)
    registry.register("evaluation", name, adapter)
    registry.register("evaluation_backend", name, backend)
    return fingerprint
