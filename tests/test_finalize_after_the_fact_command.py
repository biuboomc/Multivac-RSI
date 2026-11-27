"""The command an operator types, and the three numbers it will not invent.

A post-hoc finalize spends money that the original run's budget did not cover,
so the bounds are the operator's and the command has no defaults for them.
These tests pin that, the two paths (one run, or a stack's lower runs), and the
exit status -- a refusal has to be distinguishable from a failure by anything
that wraps this, which is the whole point of refusing by name.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from multivac_rsi import post_hoc_finalize as post_hoc
from test_post_hoc_finalize_admission import launch_not_checked, write_run

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "finalize_after_the_fact.py"


def command():
    specification = importlib.util.spec_from_file_location("finalize_after_the_fact", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def bounds(run, *, evaluations="2", wall="600", cards="0"):
    return ["--run", str(run), "--budget-evaluations", evaluations,
            "--budget-wall-s", wall, "--budget-card-hours", cards]


def test_a_dry_run_reports_the_ending_and_spends_nothing(tmp_path, capsys, monkeypatch):
    run = write_run(tmp_path / "acc11o")
    launch_not_checked(monkeypatch)
    assert command().main(bounds(run) + ["--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "admitted, nothing written" in printed
    assert "staging_error" in printed and "not_started" in printed
    assert not run.joinpath(*post_hoc.OVERLAY_ROOT).exists()
    assert not run.joinpath(*post_hoc.POINTER_PATH).exists()


@pytest.mark.parametrize("left_out", ["--budget-evaluations", "--budget-wall-s",
                                      "--budget-card-hours"])
def test_a_bound_left_out_is_refused_and_named(tmp_path, capsys, left_out):
    run = write_run(tmp_path / "acc11o")
    argv = bounds(run) + ["--dry-run"]
    argv.pop(argv.index(left_out) + 1)
    argv.remove(left_out)
    assert command().main(argv + ["--json"]) == 2
    answer = json.loads(capsys.readouterr().out)
    assert answer["refused"] == "post_hoc_budget_not_authorized"
    assert answer["detail"]["missing"] == [left_out[len("--budget-"):].replace("-", "_")
                                           .replace("wall_s", "wall_s")]


def test_zero_card_hours_is_a_bound_and_not_a_missing_one(tmp_path, capsys, monkeypatch):
    """The one a 0-card finalize is typed with: `0` must not read as absent."""
    run = write_run(tmp_path / "acc11o")
    launch_not_checked(monkeypatch)
    assert command().main(bounds(run, cards="0") + ["--dry-run", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["budget"] == {"evaluations": 2, "wall_s": 600.0, "card_hours": 0.0}


def test_a_refusal_is_exit_two_and_names_itself(tmp_path, capsys):
    run = write_run(tmp_path / "acc11o", ended=False)
    assert command().main(bounds(run) + ["--dry-run", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["refused"] == "run_is_not_ended"


def test_a_layered_run_takes_the_stack_path_and_says_so(tmp_path, capsys, monkeypatch):
    run = write_run(tmp_path / "acc12g", layered=True, children=["l001-43f9d4"])
    state = run / "heval" / "broker_state.json"
    state.write_text(state.read_text(encoding="utf-8").replace(
        '"history":', '"history_was":').replace('"scores":', '"history": [], "scores":'),
        encoding="utf-8")
    monkeypatch.setattr(post_hoc, "finalize_after_the_fact",
                        lambda child, **kwargs: {"ok": True})
    assert command().main(bounds(run)) == 0
    printed = capsys.readouterr()
    assert "1 lower run(s)" in printed.err
    assert "lower runs finalized: 1" in printed.out
    assert "upper layer: not finalized (gate_state_missing)" in printed.out


def test_this_run_only_does_not_descend(tmp_path, capsys, monkeypatch):
    run = write_run(tmp_path / "acc12g", layered=True, children=["l001-43f9d4"])
    monkeypatch.setattr(post_hoc, "finalize_stack_after_the_fact",
                        lambda *a, **k: pytest.fail("must not descend"))
    monkeypatch.setattr(post_hoc, "finalize_after_the_fact",
                        lambda run_dir, **kwargs: {"run_dir": str(run_dir), "ok": False,
                                                   "task_finalization": {"ok": True}})
    assert command().main(bounds(run) + ["--this-run-only"]) == 0
    printed = capsys.readouterr().out
    assert "finalization ok: True" in printed
    assert "the run's own verdict is unchanged: ok=False" in printed
