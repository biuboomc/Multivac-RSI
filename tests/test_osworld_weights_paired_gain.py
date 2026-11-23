"""The weights evaluator reports the paired gain its own task package declares.

``evaluation.json`` has one ``iteration`` target and all three adapters in this
package bind it. Two of them -- the harness evaluator and the outer-harness one
-- carry ``paired_scored_gain`` in the metrics they accept and compute it with
:func:`checked_paired_scored_gain`. The weights evaluator did not, so binding it
to that target raised ``unsupported OSWorld metric`` before any lease, which is
where acceptance row #5 stopped on 2026-11-20.

It is not a metric this evaluator was unable to produce. A paired round already
runs the base over the same task set inside the same round, through the same
server, and writes that pass's own per-task records under ``paired-base/``
(``OsWorldWeightsScorer._paired_base_round``, ``record_dir=run_dir /
PAIRED_BASE_DIR``). So the reference side of a per-task pairing was on disk in
the shape ``round_task_scores`` reads; what was missing was the two lines that
read it.

Why only where a same-round base exists. ``overall_score_gain`` has a fallback
-- the mean of the bases this run measured earlier -- and ``paired_scored_gain``
cannot have one, because pairing is per task and a mean over rounds has no
per-task record to intersect with. A steering round therefore carries no paired
gain at all rather than a 0.0 that would read as "no change"; the configuration's
own scope text refuses a comparison that spans two rounds, and this keeps that
promise.
"""
import json
from pathlib import Path

import pytest

from tests.test_osworld_paired_base import (FINGERPRINT, GATE, HELD_OUT, FakeScorer, adapter,
                                            adapter_dir, full_checkpoint, results, score,
                                            stored_baseline, weights_evaluation)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/osworld_harness"
PAIRED = "paired_scored_gain"


def declared_metrics() -> list[str]:
    """The metric ids the package's own iteration target declares."""
    config = json.loads((PACKAGE / "evaluation.json").read_text(encoding="utf-8"))
    targets = [item for item in config["targets"] if item.get("phase") in (None, "iteration")]
    assert len(targets) == 1, "this test assumes one iteration target"
    return [str(metric["id"]) for metric in targets[0]["metrics"]]


class PairedScorer(FakeScorer):
    """``FakeScorer`` that also leaves the base pass's per-task records on disk.

    The real scorer writes them (``evaluate_in_parallel`` with
    ``record_dir=run_dir / PAIRED_BASE_DIR``); the paired gain is read back from
    them, so a fake that omits them would leave the read untested.
    """

    def __init__(self, *, candidate_scores, base_scores=None, base_scored=None):
        super().__init__(candidate_scores=candidate_scores, base_scores=base_scores)
        self.base_scored = base_scored

    def __call__(self, candidate, *, baseline, run_dir, split, provenance=None, pair_base=False):
        out = super().__call__(candidate, baseline=baseline, run_dir=run_dir, split=split,
                               provenance=provenance, pair_base=pair_base)
        if pair_base:
            base = Path(run_dir) / weights_evaluation.PAIRED_BASE_DIR
            for index, value in enumerate(self.base_scores):
                scored = True if self.base_scored is None else bool(self.base_scored[index])
                record = base / ("task-%d" % index) / "result.json"
                record.parent.mkdir(parents=True, exist_ok=True)
                record.write_text(json.dumps({"task_id": "t%d" % index, "score": float(value),
                                              "scored": scored}), encoding="utf-8")
        return out


class _Registry:
    def __init__(self):
        self.entries = {}

    def register(self, kind, name, value):
        self.entries[(kind, name)] = value


def bind(tmp_path, scorer):
    """The ``evaluation`` adapter the package registers, as a run binds it."""
    registry = _Registry()
    fingerprint = weights_evaluation.register_osworld_weights_evaluation(
        registry, scorer=scorer, fingerprint=FINGERPRINT, splits=(GATE, HELD_OUT),
        gate_split=GATE, baseline_receipt_path=tmp_path / "baseline.json")
    assert fingerprint == FINGERPRINT
    return registry.entries[("evaluation", weights_evaluation.ADAPTER)]


def target(metrics, *, split=GATE):
    return {"adapter": weights_evaluation.ADAPTER,
            "candidate_kind": weights_evaluation.CANDIDATE_KIND,
            "split": split,
            "evaluator_runtime": {"fingerprint": FINGERPRINT},
            "metrics": [{"id": name} for name in metrics]}


# ------------------- the binding, in the shape a run does it


def test_the_bound_evaluator_accepts_every_metric_the_package_declares(tmp_path):
    """Red before the fix: ValueError("unsupported OSWorld metric").

    This is the failure acceptance row #5 hit, and it happens at binding --
    before a card is leased and after --check-only has returned check_ok true.
    """
    factory = bind(tmp_path, PairedScorer(candidate_scores=(1.0,), base_scores=(0.0,)))
    factory(target(declared_metrics()))


def test_the_declared_set_still_contains_the_paired_gain(tmp_path):
    """Otherwise the test above would pass by the package having dropped it."""
    assert PAIRED in declared_metrics()


def test_a_metric_this_evaluator_does_not_produce_is_still_refused(tmp_path):
    factory = bind(tmp_path, PairedScorer(candidate_scores=(1.0,), base_scores=(0.0,)))
    with pytest.raises(ValueError, match="unsupported OSWorld metric"):
        factory(target([*declared_metrics(), "overall_score_squared"]))


# ------------------- the number


def test_a_paired_gate_round_reports_the_gain_over_the_tasks_both_arms_scored(tmp_path):
    scorer = PairedScorer(candidate_scores=(1.0, 0.0, 1.0), base_scores=(0.0, 0.0, 1.0))
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    receipt = score(one, tmp_path, split=GATE)
    assert receipt.metadata["pairing"]["paired"] is True
    # (1-0) + (0-0) + (1-1) over three paired tasks.
    assert receipt.metrics[PAIRED] == pytest.approx(1.0 / 3.0)
    assert receipt.metadata["paired_scored_tasks"] == 3


def test_the_paired_gain_ignores_a_task_the_base_did_not_score(tmp_path):
    """The headline averages an unscored task in as 0.0; this one pairs first."""
    scorer = PairedScorer(candidate_scores=(1.0, 1.0), base_scores=(0.0, 0.0),
                          base_scored=(True, False))
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    receipt = score(one, tmp_path, split=GATE)
    assert receipt.metrics[PAIRED] == pytest.approx(1.0)
    assert receipt.metadata["paired_scored_tasks"] == 1


def test_a_reference_round_is_its_own_base_at_zero(tmp_path):
    scorer = PairedScorer(candidate_scores=(0.5,))
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    receipt = score(one, tmp_path, split=GATE, purpose="reference",
                    candidate=full_checkpoint(tmp_path / "base"))
    assert receipt.metrics[PAIRED] == 0.0


def test_two_arms_that_share_no_scored_task_report_no_paired_gain_and_say_so(tmp_path):
    """Not 0.0, which reads as "no change" -- and not a failure either.

    The first version of this fix used ``checked_paired_scored_gain``, which
    raises on an empty intersection as the harness evaluator does, and that
    broke eighteen tests whose fake scorer leaves no base records: it turns a
    round that reports a headline gain into a failed attempt. The harness may
    raise because its reference is an earlier round whose records are the
    authority; here the base is a pass of this same round, and a base pass that
    measured nothing is already something this adapter reports rather than
    fails on. So the metric is absent and the receipt says why.
    """
    scorer = PairedScorer(candidate_scores=(1.0, 1.0), base_scores=(0.0, 0.0),
                          base_scored=(False, False))
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    receipt = score(one, tmp_path, split=GATE)
    assert receipt.metadata["pairing"]["paired"] is True
    assert "overall_score_gain" in receipt.metrics
    assert PAIRED not in receipt.metrics
    assert "scored no task in common" in receipt.metadata["gain_basis"]
    assert "paired_scored_tasks" not in receipt.metadata


def test_a_paired_round_with_no_base_records_at_all_behaves_the_same_way(tmp_path):
    """The case the eighteen broke on: a base pass that left nothing on disk."""
    scorer = FakeScorer(candidate_scores=(1.0, 1.0), base_scores=(0.0, 0.0))
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    receipt = score(one, tmp_path, split=GATE)
    assert "overall_score_gain" in receipt.metrics
    assert PAIRED not in receipt.metrics


# ------------------- where it is deliberately absent


def test_an_unpaired_steering_round_reports_no_paired_gain(tmp_path):
    """A mean over earlier rounds has no per-task reference, so there is no pairing.

    Passes before the fix as well as after: it is here so the fix cannot grow
    into reporting a cross-round number under this name.
    """
    scorer = PairedScorer(candidate_scores=(1.0,), base_scores=(0.0,))
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1,
                  baseline=stored_baseline(tmp_path, 0.0))
    first = score(one, tmp_path, split=GATE, round_name="r1")
    assert first.metadata["pairing"]["paired"] is True
    second = score(one, tmp_path, split=GATE, round_name="r2")
    assert second.metadata["pairing"]["paired"] is False
    assert "overall_score_gain" in second.metrics
    assert PAIRED not in second.metrics
