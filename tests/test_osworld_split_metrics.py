"""A target may only demand a metric the round that answers it can produce.

The OSWorld evaluators declare ``overall_score_gain`` on every target, because
until now a run scored every round on one split and the gain against that
split's reference round was always defined. A run that scores its attempts on a
practice split and its final arms on a held-out one has no reference round on
the held-out split, so ``score`` reports no gain there -- and
``final_target`` carries the gate's metric declaration to the final and report
targets unchanged. The receipt validator then refuses every final arm for a
missing metric, after the run has already spent all its attempts.

Caught in review of ``v02/osworld-weights-27b`` before any run was launched.
The framework has no way to express "this metric only on that split", so the
held-out targets declare the metric they are measured on, and these tests hold
that declaration in place.
"""
import json
from pathlib import Path

import pytest

from rsiplat.adapters import EvaluationReceipt
from rsiplat.evaluation_backend import EvaluationExecutionError, validate_evaluation_receipt
from rsiplat.evaluation_preflight import final_target, run_targets

ROOT = Path(__file__).resolve().parents[1]
GAIN = "overall_score_gain"


def _osworld_configs():
    """Every shipped configuration whose evaluation is one of the OSWorld plugins."""
    found = []
    for path in sorted((ROOT / "examples/run_configs").glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        options = (((config.get("task_setup") or {}).get("options") or {}))
        evaluation = (options.get("evaluation") or {})
        if "osworld" not in str(evaluation.get("plugin") or ""):
            continue
        found.append((path, options, evaluation.get("options") or {}))
    assert found, "no OSWorld run configuration found; this test has lost its subject"
    return found


def _prepared(evaluation_options, declared_metrics):
    """The evaluation target the plugin's ``prepare`` returns.

    Both OSWorld evaluators append ``overall_score_gain`` when the configured
    metrics do not already name it, so the prepared gate target always has it.
    """
    metrics = [dict(metric) for metric in declared_metrics]
    if not any(metric.get("id") == GAIN for metric in metrics):
        metrics.append({"id": GAIN, "direction": "maximize", "public": True})
    return {"adapter": "osworld", "split": str(evaluation_options.get("split") or ""),
            "metrics": metrics, "evaluator_runtime": {"fingerprint": "fp"}}


@pytest.mark.parametrize("case", _osworld_configs(), ids=lambda case: case[0].stem)
def test_no_osworld_target_demands_a_gain_its_own_split_cannot_produce(case):
    """v02/osworld-weights-27b review: the held-out arms would all have been refused."""
    path, options, evaluation_options = case
    gate = str(evaluation_options.get("split") or "")
    prepared = _prepared(evaluation_options, evaluation_options.get("metrics") or ())
    targets = run_targets(prepared, final_config=options.get("final"),
                          probe_config=options.get("probe"))
    for role, target in targets:
        demanded = {str(metric.get("id")) for metric in target.get("metrics", ())
                    if isinstance(metric, dict)}
        if str(target.get("split") or "") == gate:
            continue
        assert GAIN not in demanded, (
            "%s target %r scores split %r, which has no reference round, so the evaluator "
            "reports no %s there and the receipt validator will refuse the arm"
            % (path.stem, role, target.get("split"), GAIN))
        assert demanded, "%s target %r declares no metric at all" % (path.stem, role)


@pytest.mark.parametrize("case", _osworld_configs(), ids=lambda case: case[0].stem)
def test_a_held_out_receipt_passes_the_validator_the_run_will_meet(case):
    """The shape ``score`` returns on a split with no reference round, validated."""
    path, options, evaluation_options = case
    gate = str(evaluation_options.get("split") or "")
    prepared = _prepared(evaluation_options, evaluation_options.get("metrics") or ())
    final_config = options.get("final") or {}
    overlays = [(None, final_target(prepared, final_config))]
    for name, overlay in (final_config.get("report_targets") or {}).items():
        overlays.append((name, final_target(prepared, final_config, overlay)))
    for name, target in overlays:
        if str(target.get("split") or "") == gate:
            continue
        # Exactly what the scorer builds on a held-out split: the aggregate
        # metrics, and no gain, because no reference round ran there.
        receipt = EvaluationReceipt("osworld", "fp", "cafe", {"overall_score": 0.25},
                                    str(path), {"gain_basis": "none: a held-out split's arms "
                                                              "are compared with each other"})
        validated = validate_evaluation_receipt(receipt, {**target, "evaluator_runtime":
                                                          {"fingerprint": "fp"}})
        assert GAIN not in validated.metrics
        # ... and the same receipt against a target that does demand the gain is
        # the refusal this branch would have hit on every final arm.
        with pytest.raises(EvaluationExecutionError, match="missing configured metrics"):
            validate_evaluation_receipt(
                receipt, {**target, "evaluator_runtime": {"fingerprint": "fp"},
                          "metrics": [*target.get("metrics", ()),
                                      {"id": GAIN, "direction": "maximize", "public": True}]})


@pytest.mark.parametrize("case", _osworld_configs(), ids=lambda case: case[0].stem)
def test_a_lease_served_osworld_target_is_sent_no_host_credential(case):
    """A served target is reached over plain HTTP at a lease address.

    Its vLLM is started without ``--api-key``, so naming a key environment
    variable on that driver would put a Host credential on the wire and buy
    nothing. Both of these runs serve their own Driver and their own target, so
    a correct configuration of this shape names no credential at all.
    """
    path, options, evaluation_options = case
    driver = evaluation_options.get("driver") or {}
    if not evaluation_options.get("serve"):
        return
    assert not driver.get("api_key_env"), (
        "%s serves its OSWorld target on a lease and would send %s to it"
        % (path.stem, driver.get("api_key_env")))
    assert "api_key_env" not in json.dumps(evaluation_options), (
        "%s names a key environment variable somewhere under its lease-served evaluation"
        % path.stem)
