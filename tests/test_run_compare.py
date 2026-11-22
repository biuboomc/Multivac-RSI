"""Several runs side by side, and what a task's runs add up to."""

from __future__ import annotations

from pathlib import Path

import pytest

from multivac_rsi.run_compare import compare, reference, rollup, series


class Facts:
    """Just the descriptive fields the comparison reads."""

    def __init__(self, name, task="t", layers=1, harness="codex", model="m"):
        self.name, self.task, self.layers = name, task, layers
        self.harness, self.model = harness, model
        self.path = Path("/runs") / name


def curve(metric="accuracy", direction="maximize", points=()):
    return {"status": "ok", "metric": metric, "direction": direction,
            "points": list(points), "pending": [], "layers": [], "total_tokens": 1000}


def point(index, kind, score, best, tokens, improved=None, label=""):
    return {"index": index, "attempt_id": f"att-{index:04d}", "kind": kind, "score": score,
            "best": best, "stack_tokens": tokens, "improved": improved, "label": label}


@pytest.fixture()
def charts(monkeypatch):
    """Answer chart() from a dict keyed by run name."""
    store: dict = {}
    monkeypatch.setattr("multivac_rsi.run_compare.chart", lambda path: store.get(Path(path).name,
                                                                           {"status": "no_scores"}))
    return store


def test_a_run_that_never_beat_its_start_does_not_report_its_start_as_its_result(charts):
    """The best-so-far line begins at the reference, so its end is the reference
    when nothing improved. Reading that as the research's result would credit
    the starting model's score to the run."""
    charts["r"] = curve(points=[point(0, "reference", 0.80, 0.80, 0),
                                point(1, "candidate", 0.40, 0.80, 500, improved=False),
                                point(2, "candidate", 0.55, 0.80, 900, improved=False)])
    line = series(Path("/runs/r"), Facts("r"))
    assert line["reference"] == 0.80
    assert line["best"] == 0.80, "the best-so-far line still ends at the reference"
    assert line["best_candidate"] == 0.55, "what the research actually reached"
    # Gained is how far the run moved from its own start, so it is never
    # negative: a run that went backwards gained nothing, and the shortfall is
    # visible as best_candidate sitting below the reference.
    assert line["gained"] == 0.0


def test_gained_points_the_same_way_whichever_way_the_metric_does(charts):
    charts["up"] = curve(points=[point(0, "reference", 0.4, 0.4, 0),
                                 point(1, "candidate", 0.6, 0.6, 10, improved=True)])
    charts["down"] = curve("gap", "minimize",
                           [point(0, "reference", 2.0, 2.0, 0),
                            point(1, "candidate", 1.2, 1.2, 10, improved=True)])
    assert series(Path("/runs/up"), Facts("up"))["gained"] == pytest.approx(0.2)
    assert series(Path("/runs/down"), Facts("down", task="g"))["gained"] == pytest.approx(0.8)


def test_a_minimised_metric_reaches_its_lowest_candidate(charts):
    charts["d"] = curve("gap", "minimize", [point(0, "reference", 2.0, 2.0, 0),
                                            point(1, "candidate", 1.5, 1.5, 10, improved=True),
                                            point(2, "candidate", 1.9, 1.5, 20, improved=False)])
    assert series(Path("/runs/d"), Facts("d"))["best_candidate"] == 1.5


def test_a_run_with_no_scored_submission_is_carried_rather_than_dropped(charts):
    line = series(Path("/runs/empty"), Facts("empty"))
    assert line["status"] == "no_scores" and line["points"] == []
    result = compare([Path("/runs/empty")], {"empty": Facts("empty")})
    assert result["asked"] == 1 and result["scored"] == 0 and result["comparable"] is False


def test_the_reference_is_the_starting_models_own_score(charts):
    assert reference(curve(points=[point(0, "reference", 0.3, 0.3, 0)])) == 0.3
    assert reference(curve(points=[point(1, "candidate", 0.9, 0.9, 0)])) is None


@pytest.mark.parametrize("second, reason", [
    (dict(metric="f1"), "different metrics"),
    (dict(direction="minimize"), "different directions"),
])
def test_what_makes_two_runs_incomparable_is_named_not_averaged_over(charts, second, reason):
    charts["a"] = curve(points=[point(0, "reference", 0.4, 0.4, 0)])
    charts["b"] = curve(**{**{"metric": "accuracy", "direction": "maximize"}, **second},
                        points=[point(0, "reference", 0.4, 0.4, 0)])
    result = compare([Path("/runs/a"), Path("/runs/b")], {"a": Facts("a"), "b": Facts("b")})
    assert result["comparable"] is False
    assert any(reason in text for text in result["reasons"]), result["reasons"]


def test_two_runs_of_one_task_measured_the_same_way_are_comparable(charts):
    charts["a"] = curve(points=[point(0, "reference", 0.4, 0.4, 0),
                                point(1, "candidate", 0.5, 0.5, 10, improved=True)])
    charts["b"] = curve(points=[point(0, "reference", 0.4, 0.4, 0),
                                point(1, "candidate", 0.45, 0.45, 20, improved=True)])
    result = compare([Path("/runs/a"), Path("/runs/b")], {"a": Facts("a"), "b": Facts("b", layers=3)})
    assert result["comparable"] is True and result["reasons"] == []
    assert result["metric"] == "accuracy" and result["task"] == "t"


def test_different_starting_points_are_said_out_loud(charts):
    """Who got further and who got higher are not the same question."""
    charts["a"] = curve(points=[point(0, "reference", 0.4, 0.4, 0)])
    charts["b"] = curve(points=[point(0, "reference", 0.7, 0.7, 0)])
    result = compare([Path("/runs/a"), Path("/runs/b")], {"a": Facts("a"), "b": Facts("b")})
    assert any("different references" in text for text in result["reasons"])


def test_a_rollup_groups_a_tasks_runs_by_how_tall_the_stack_was(charts):
    charts["single"] = curve(points=[point(0, "reference", 0.30, 0.30, 0),
                                     point(1, "candidate", 0.60, 0.60, 100, improved=True)])
    charts["stacked"] = curve(points=[point(0, "reference", 0.30, 0.30, 0),
                                      point(1, "candidate", 0.35, 0.35, 900, improved=True)])
    charts["stacked2"] = curve(points=[point(0, "reference", 0.30, 0.30, 0),
                                       point(1, "candidate", 0.20, 0.30, 900, improved=False)])
    tasks = rollup([Facts("single", layers=1), Facts("stacked", layers=4),
                    Facts("stacked2", layers=4, harness="dsh")])
    assert len(tasks) == 1
    rows = {row["layers"]: row for row in tasks[0]["by_layers"]}
    assert rows[1]["runs"] == 1 and rows[4]["runs"] == 2
    assert rows[1]["best_candidate"] == 0.60 and rows[1]["gained_best"] == pytest.approx(0.30)
    assert rows[4]["best_candidate"] == 0.35 and rows[4]["gained_best"] == pytest.approx(0.05)
    # One of the two stacked runs went backwards; the count says so.
    assert rows[4]["improved_runs"] == 1
    assert rows[4]["drivers"] == ["codex / m", "dsh / m"]
    # codex drove a run at both heights, so there is something to compare.
    assert tasks[0]["shared_drivers"] == ["codex / m"]
    assert tasks[0]["has_control"] is True


def test_a_rollup_says_when_there_is_nothing_to_compare_against(charts):
    charts["only"] = curve(points=[point(0, "reference", 0.3, 0.3, 0)])
    tasks = rollup([Facts("only", layers=1)])
    assert tasks[0]["has_control"] is False


def test_a_group_whose_runs_started_differently_says_so(charts):
    charts["a"] = curve(points=[point(0, "reference", 0.30, 0.30, 0)])
    charts["b"] = curve(points=[point(0, "reference", 0.86, 0.86, 0)])
    rows = rollup([Facts("a"), Facts("b")])[0]["by_layers"]
    assert rows[0]["mixed_reference"] is True
    assert rows[0]["references"] == [0.30, 0.86]


def test_a_rollup_carries_no_fraction_of_any_ceiling(charts):
    """Every number is the metric's own; a share of some maximum would imply a
    maximum nobody measured."""
    charts["a"] = curve(points=[point(0, "reference", 0.4, 0.4, 0),
                                point(1, "candidate", 0.5, 0.5, 10, improved=True)])
    row = rollup([Facts("a")])[0]["by_layers"][0]
    assert set(row) == {"layers", "runs", "drivers", "best_candidate", "best_run", "references",
                        "mixed_reference", "gained_best", "improved_runs", "tokens"}


def test_two_stack_heights_on_different_drivers_are_not_a_control(charts):
    """Which is the state every layered task is actually in: the single-layer
    runs and the stacked ones were driven by whatever was being tried then, so
    the difference between the groups is the model as much as the height."""
    charts["one"] = curve(points=[point(0, "reference", 0.3, 0.3, 0),
                                  point(1, "candidate", 0.6, 0.6, 10, improved=True)])
    charts["four"] = curve(points=[point(0, "reference", 0.3, 0.3, 0),
                                   point(1, "candidate", 0.4, 0.4, 10, improved=True)])
    tasks = rollup([Facts("one", layers=1, harness="codex"),
                    Facts("four", layers=4, harness="dsh")])
    assert tasks[0]["shared_drivers"] == []
    assert tasks[0]["has_control"] is False, "two heights are not a comparison by themselves"
