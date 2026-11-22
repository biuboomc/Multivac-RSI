"""final.repeats: one label measured k times, the mean judged and the spread reported.

A single measurement cannot tell a harness difference from evaluator noise.
Repeating the final measurement k times is how the WildClawBench paper reports
its appendix numbers, and it is what this option does: k sealed measurements of
the same candidate, the mean handed to selection and promotion, every per-run
value and the range kept beside it.
"""
import json

import pytest

from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import FakeEvaluation, _options, plugin  # noqa: F401  (fixture)
from test_final_report_targets import _run


#: An evaluator that scores a different number every measurement, so a test can
#: see which measurement was compared against which. A reference round scores
#: from its own table; a candidate round scores its own number minus the score
#: of the round the protocol said it is paired with, read from that round's own
#: receipt. Correct pairing therefore gives 0.05, 0.20 and 0.03; pairing every
#: candidate with the last reference round would give -0.15, 0.10 and 0.03.
PAIRING_EVALUATOR = """
import json
from pathlib import Path

REFERENCE = {1: 0.10, 2: 0.20, 3: 0.30}
CANDIDATE = {1: 0.15, 2: 0.40, 3: 0.33}

target = json.loads(Path("evaluation_target.json").read_text())
context = target.get("execution_context") or {}
name = Path.cwd().name
repeat = int(name.partition(".repeat-")[2] or 1)
if Path.cwd().parent.name == "final_evaluation":
    with Path(__file__).with_name("order.log").open("a") as log:
        log.write(name + chr(10))
paired = context.get("paired_reference")
if context.get("purpose") == "reference":
    score = REFERENCE[repeat]
elif paired is None:
    # The Agent's own gate measurement: nothing to pair with there.
    score = CANDIDATE[repeat]
else:
    other = json.loads((Path(paired["run_dir"]) / "receipt.json").read_text())
    score = CANDIDATE[repeat] - float(other["metrics"]["score"])
Path("receipt.json").write_text(json.dumps({"metrics": {"score": round(score, 6)}}))
"""


@pytest.fixture
def paired_plugin(monkeypatch):
    """A plugin whose metric pairs the two arms task by task."""
    created = []

    class PairedFake(FakeEvaluation):
        paired_reference_required = True

    def load(name, options):
        created.append(PairedFake(**options))
        return created[-1]

    monkeypatch.setattr(configured, "load_task_evaluation", load)
    return created


def test_each_repeat_measures_the_reference_then_the_candidate_paired_with_it(tmp_path, paired_plugin):
    final, host = _run(tmp_path, {"candidates": ["initial", "selected"], "repeats": 3},
                       evaluator=PAIRING_EVALUATOR)
    assert final["ok"] is True
    # Repeat-major: the reference and the candidate of repeat 1, then repeat 2,
    # then repeat 3. Label-major order would leave three reference rounds with
    # only the last of them to pair anything with.
    assert (tmp_path / "order.log").read_text().split() == [
        "initial", "selected",
        "initial.repeat-2", "selected.repeat-2",
        "initial.repeat-3", "selected.repeat-3"]
    # Each candidate round was compared against its own repeat of the
    # reference: 0.15-0.10, 0.40-0.20, 0.33-0.30.
    assert final["metric_repeats"]["initial"] == [{"score": 0.1}, {"score": 0.2}, {"score": 0.3}]
    assert final["metric_repeats"]["selected"] == [{"score": 0.05}, {"score": 0.2}, {"score": 0.03}]
    # and what promotion reads is the mean of those three, not one of them.
    assert final["metrics"]["selected"]["score"] == pytest.approx(0.28 / 3)
    assert final["metrics"]["initial"]["score"] == pytest.approx(0.2)
    assert final["metric_spread"]["selected"]["score"]["range"] == pytest.approx(0.17)
    # The pairing each measurement was given is on the record, not inferred.
    pairs = {}
    for path in sorted(item for item in (host.run_dir / "final_evaluation").iterdir() if item.is_dir()):
        context = json.loads((path / "evaluation_target.json").read_text())["execution_context"]
        pairs[path.name] = (context.get("paired_reference") or {}).get("receipt_label")
    assert pairs == {"initial": None, "initial.repeat-2": None, "initial.repeat-3": None,
                     "selected": "initial", "selected.repeat-2": "initial.repeat-2",
                     "selected.repeat-3": "initial.repeat-3"}


def test_one_repeat_of_a_paired_protocol_pairs_with_the_reference_itself(tmp_path, paired_plugin):
    final, _host = _run(tmp_path, {"candidates": ["initial", "selected"]}, evaluator=PAIRING_EVALUATOR)
    assert final["ok"] is True
    assert (tmp_path / "order.log").read_text().split() == ["initial", "selected"]
    assert final["metrics"] == {"initial": {"score": 0.1}, "selected": {"score": 0.05}}


def test_a_candidate_measured_before_its_reference_is_refused_before_anything_runs(tmp_path, paired_plugin):
    final, host = _run(tmp_path, {"candidates": ["selected", "initial"], "repeats": 2})
    assert final["ok"] is False
    assert final["reason"] == "fixed final protocol cannot pair its arms"
    assert "measures initial before selected" in final["error"]
    measured = [item.name for item in (host.run_dir / "final_evaluation").iterdir() if item.is_dir()]
    assert measured == []


def test_a_paired_protocol_with_two_references_cannot_say_which_is_the_pair(tmp_path, paired_plugin):
    options = _options(tmp_path)
    options["references"] = {**options["references"], "warm": {"from": "package:solver.txt", "as": "solver.txt"}}
    options["final"] = {"candidates": ["initial", "warm", "selected"]}
    setup = ConfiguredTaskSetup(**options)
    with pytest.raises(ValueError, match="exactly one reference beside selected; found initial, warm"):
        setup._paired_reference_label(["initial", "warm", "selected"])
    # One reference, measured first, is the shape this evaluation can pair.
    assert setup._paired_reference_label(["initial", "selected"]) == "initial"
    # and a protocol that measures no candidate pairs nothing.
    assert setup._paired_reference_label(["initial"]) is None


def test_a_protocol_that_pairs_nothing_keeps_every_order_it_had(tmp_path, plugin):
    # The refusal is the paired plugins' own rule, not a new rule for everyone.
    final, _host = _run(tmp_path, {"candidates": ["selected", "initial"], "repeats": 2})
    assert final["ok"] is True
    assert set(final["metrics"]) == {"initial", "selected"}


def test_three_repeats_are_three_measurements_judged_as_their_mean(tmp_path, plugin):
    final, host = _run(tmp_path, {"candidates": ["initial", "selected"], "repeats": 3})
    assert final["ok"] is True
    # What selection and promotion read is unchanged in shape: one scalar per
    # metric per label, here the mean of the three.
    assert final["metrics"] == {"initial": {"score": 0.75}, "selected": {"score": 0.75}}
    assert final["repeats"] == 3
    assert final["metric_repeats"] == {"initial": [{"score": 0.75}] * 3,
                                       "selected": [{"score": 0.75}] * 3}
    assert final["metric_spread"] == {
        "initial": {"score": {"mean": 0.75, "min": 0.75, "max": 0.75, "range": 0.0, "n": 3}},
        "selected": {"score": {"mean": 0.75, "min": 0.75, "max": 0.75, "range": 0.0, "n": 3}}}
    # Each repeat is its own sealed receipt; the first keeps the label's own
    # directory, so a reader of an older run finds what it always found.
    root = host.run_dir / "final_evaluation"
    assert sorted(item.name for item in root.iterdir() if item.is_dir()) == [
        "initial", "initial.repeat-2", "initial.repeat-3",
        "selected", "selected.repeat-2", "selected.repeat-3"]


def test_without_repeats_the_final_result_is_exactly_what_it_was(tmp_path, plugin):
    final, host = _run(tmp_path, {"candidates": ["initial", "selected"]})
    assert final["metrics"] == {"initial": {"score": 0.75}, "selected": {"score": 0.75}}
    for key in ("repeats", "metric_repeats", "metric_spread"):
        assert key not in final
    root = host.run_dir / "final_evaluation"
    assert sorted(item.name for item in root.iterdir() if item.is_dir()) == ["initial", "selected"]


@pytest.mark.parametrize("repeats", [0, -1, 33, True, 1.5, "3", None])
def test_a_repeat_count_outside_its_range_is_refused(tmp_path, repeats):
    options = _options(tmp_path)
    options["final"] = {**options["final"], "repeats": repeats}
    with pytest.raises(ValueError, match="final.repeats must be an integer from 1 to 32"):
        ConfiguredTaskSetup(**options)


def test_the_mean_and_the_spread_over_repeats(tmp_path):
    rounds = [{"score": 0.2, "rate": 1.0}, {"score": 0.8, "rate": 0.5}, {"score": 0.5, "rate": 0.75}]
    assert configured._mean_metrics(rounds) == {"score": pytest.approx(0.5), "rate": pytest.approx(0.75)}
    spread = configured._metric_spread(rounds)
    assert spread["score"] == {"mean": pytest.approx(0.5), "min": 0.2, "max": 0.8,
                               "range": pytest.approx(0.6), "n": 3}

    # A metric only some repeats report has no mean: averaging the repeats
    # that report it would compare a different set of measurements from the
    # metric beside it, and nothing in the result would say so.
    mixed = [{"score": 1.0, "note": "a"}, {"score": 0.0}]
    with pytest.raises(ValueError, match="'note' was reported by 1 of 2 repeats, not by repeat 2"):
        configured._mean_metrics(mixed)
    # The spread is beside the mean, so it reads what numbers there are.
    assert "note" not in configured._metric_spread(mixed)
    assert configured._metric_spread(mixed)["score"]["n"] == 2
    # A value no mean applies to is carried, not invented, when every repeat
    # reports it.
    assert configured._mean_metrics([{"score": 1.0, "note": "a"}, {"score": 0.0, "note": "b"}]) == {
        "score": pytest.approx(0.5), "note": "a"}
    assert configured._mean_metrics([{"score": 0.4}]) == {"score": 0.4}


def test_a_label_spelled_like_a_repeat_directory_is_refused(tmp_path, plugin):
    options = _options(tmp_path)
    options["references"] = {**options["references"],
                             "initial.repeat-2": {"from": "package:solver.txt", "as": "solver.txt"}}
    options["final"] = {"candidates": ["initial.repeat-2", "selected"], "repeats": 2}
    with pytest.raises(ValueError, match="cannot contain '.repeat-'"):
        ConfiguredTaskSetup(**options)
    # The same name is fine as a reference nobody measures in the final protocol.
    options["final"] = {"candidates": ["initial", "selected"], "repeats": 2}
    assert ConfiguredTaskSetup(**options) is not None
