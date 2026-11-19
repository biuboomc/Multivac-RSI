"""final.repeats: one label measured k times, the mean judged and the spread reported.

A single measurement cannot tell a harness difference from evaluator noise.
Repeating the final measurement k times is how the WildClawBench paper reports
its appendix numbers, and it is what this option does: k sealed measurements of
the same candidate, the mean handed to selection and promotion, every per-run
value and the range kept beside it.
"""
import pytest

from rsiplat.task_setups import configured
from rsiplat.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import _options, plugin  # noqa: F401  (fixture)
from test_final_report_targets import _run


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
    assert sorted(item.name for item in root.iterdir()) == [
        "initial", "initial.repeat-2", "initial.repeat-3",
        "selected", "selected.repeat-2", "selected.repeat-3"]


def test_without_repeats_the_final_result_is_exactly_what_it_was(tmp_path, plugin):
    final, host = _run(tmp_path, {"candidates": ["initial", "selected"]})
    assert final["metrics"] == {"initial": {"score": 0.75}, "selected": {"score": 0.75}}
    for key in ("repeats", "metric_repeats", "metric_spread"):
        assert key not in final
    root = host.run_dir / "final_evaluation"
    assert sorted(item.name for item in root.iterdir()) == ["initial", "selected"]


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

    # A metric only some repeats report is averaged over the repeats that have
    # it, and a value no mean applies to is carried, not invented.
    mixed = [{"score": 1.0, "note": "a"}, {"score": 0.0}]
    assert configured._mean_metrics(mixed) == {"score": pytest.approx(0.5), "note": "a"}
    assert "note" not in configured._metric_spread(mixed)
    assert configured._metric_spread(mixed)["score"]["n"] == 2
    assert configured._mean_metrics([{"score": 0.4}]) == {"score": 0.4}
