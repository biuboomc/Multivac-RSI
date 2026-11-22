"""A target may only demand a metric the round that answers it can produce.

The OSWorld evaluators declare ``overall_score_gain`` on every target, because
a run used to score every round on one split where the gain against that
split's reference round was always defined. A run that scores its attempts on a
practice split and its final arms on a held-out one had no reference round on
the held-out split, so ``score`` reported no gain there -- and ``final_target``
carries the gate's metric declaration to the final and report targets
unchanged. The receipt validator then refused every final arm for a missing
metric, after the run had already spent all its attempts. Caught in review of
``v02/osworld-weights-27b`` before any run was launched.

**Which rounds can produce a gain changed.** An adapter candidate is served
beside the base it was trained from -- one server, two names -- so a weights
round can measure the base again in its own round and report the paired
difference, on any split. A harness candidate has no such second name, and
neither does a full-checkpoint candidate served alone.

So the rule these tests hold is no longer "never on a held-out split". It is:
a held-out target may demand the gain exactly when the run's own rounds there
can produce one -- the weights evaluator with an adapter candidate -- and must
not otherwise. The second test holds the other half: a receipt that is missing
the gain is refused by a target that demands it, which is what stops a run
whose pairing failed from being promoted on some other comparison.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.evaluation_backend import EvaluationExecutionError, validate_evaluation_receipt
from multivac_rsi.evaluation_preflight import final_target, run_targets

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


def _pairs_its_own_base(path: Path, evaluation: dict) -> bool:
    """Whether this run's held-out rounds can measure their own base.

    Two things have to hold. The weights evaluator serves an adapter beside
    the base under a second name, so it can measure both in one round; and the
    run's candidate has to be an adapter, because a full checkpoint is served
    alone with no second name beside it.
    """
    config = json.loads(path.read_text(encoding="utf-8"))
    form = str(((config.get("self_iteration") or {}).get("weights") or {}).get("form") or "")
    return "osworld_weights" in str(evaluation.get("plugin") or "") and form == "adapter"


@pytest.mark.parametrize("case", _osworld_configs(), ids=lambda case: case[0].stem)
def test_no_osworld_target_demands_a_gain_its_own_split_cannot_produce(case):
    """v02/osworld-weights-27b review: the held-out arms would all have been refused."""
    path, options, evaluation_options = case
    gate = str(evaluation_options.get("split") or "")
    evaluation = (((json.loads(path.read_text(encoding="utf-8")).get("task_setup") or {})
                   .get("options") or {}).get("evaluation") or {})
    paired = _pairs_its_own_base(path, evaluation)
    prepared = _prepared(evaluation_options, evaluation_options.get("metrics") or ())
    targets = run_targets(prepared, final_config=options.get("final"),
                          probe_config=options.get("probe"))
    # Counted, because every assertion below is inside the loop and behind a
    # ``continue``: a configuration that lost its held-out targets altogether
    # would have passed this test by having nothing to check.
    seen = 0
    for role, target in targets:
        demanded = {str(metric.get("id")) for metric in target.get("metrics", ())
                    if isinstance(metric, dict)}
        if str(target.get("split") or "") == gate:
            continue
        seen += 1
        if not paired:
            assert GAIN not in demanded, (
                "%s target %r scores split %r, where this run measures no base of its own, so "
                "the evaluator reports no %s there and the receipt validator will refuse the arm"
                % (path.stem, role, target.get("split"), GAIN))
        assert demanded, "%s target %r declares no metric at all" % (path.stem, role)
    if len(evaluation_options.get("task_profiles") or ()) > 1:
        assert seen, "%s declares more than one split and no target on any but its gate" % path.stem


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
    evaluation = (((json.loads(path.read_text(encoding="utf-8")).get("task_setup") or {})
                   .get("options") or {}).get("evaluation") or {})
    paired = _pairs_its_own_base(path, evaluation)
    for name, target in overlays:
        if str(target.get("split") or "") == gate:
            continue
        # Exactly what the scorer builds on a held-out split: the aggregate
        # metrics, plus the paired difference where the round measured its own
        # base, and nothing where it could not.
        metrics = {"overall_score": 0.25}
        if paired:
            metrics[GAIN] = 0.05
        receipt = EvaluationReceipt("osworld", "fp", "cafe", metrics, str(path),
                                    {"gain_basis": "paired_same_round_base" if paired else
                                     "none: this run measures no base of its own here"})
        validated = validate_evaluation_receipt(receipt, {**target, "evaluator_runtime":
                                                          {"fingerprint": "fp"}})
        assert (GAIN in validated.metrics) is paired
        # ... and a receipt missing the gain, against a target that demands it,
        # is refused. That is the refusal a run whose pairing failed has to
        # hit: there is no comparison for promotion to fall back to.
        unpaired = EvaluationReceipt("osworld", "fp", "cafe", {"overall_score": 0.25},
                                     str(path), {"gain_basis": "unpaired"})
        with pytest.raises(EvaluationExecutionError, match="missing configured metrics"):
            validate_evaluation_receipt(
                unpaired, {**target, "evaluator_runtime": {"fingerprint": "fp"},
                           "metrics": [*[metric for metric in target.get("metrics", ())
                                         if str(metric.get("id")) != GAIN],
                                       {"id": GAIN, "direction": "maximize", "public": True}]})


@pytest.mark.parametrize("case", _osworld_configs(), ids=lambda case: case[0].stem)
def test_a_lease_served_osworld_target_is_sent_no_host_credential(case):
    """A served target is reached with its own server's key, not with a Host credential.

    Its vLLM is now started with one -- generated per round, carried in the
    launch environment, removed with the lease -- and ``session_endpoint``
    names that variable itself for any target this round served. So a
    credential named in a configuration would be both ignored and a Host
    secret written into a run configuration, and a correct configuration of
    this shape names none at all.

    Before the key existed this test said the same thing for the opposite
    reason: there was nothing to authenticate with, because the server asked
    for nothing. That server was reachable from the whole cluster.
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
    # The variable that is used instead belongs to the plugin, and no
    # configuration may hold its value.
    from examples.task_packages.osworld_harness.adapters.target_serving import TARGET_KEY_ENV

    assert TARGET_KEY_ENV not in json.dumps(json.loads(path.read_text(encoding="utf-8")))
