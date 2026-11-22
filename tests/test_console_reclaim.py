"""Bulk reclaim: the one storage action not addressed to a run.

``release`` names a run and confirms with that run's name; ``release-group``
names a heading and confirms with the heading. Reclaim walks a whole root, so
a slip is every run under it at once -- and the two consoles are not reached
by the same people. These hold the refusal list:

  the page     may keep trajectories or the selected candidate, nothing else
  both         refuse ``now``, which collects past the grace periods so that
               nothing waits in trash and nothing can be restored
  both         confirm with the runs root's full path, typed
"""
import pytest

from multivac_rsi import storage
from multivac_rsi.storage import CONSOLE_RECLAIM, console_reclaim_refusal, reclaim_freed_bytes

ROOT = "/srv/rsi/runs"


def refusal(surface, **asked):
    return console_reclaim_refusal(surface, runs_root=ROOT, **asked)


def test_a_plan_is_free_to_look_at_from_either_console():
    assert refusal("page", keep="trajectories") is None
    assert refusal("terminal", keep="nothing", strays=True) is None


def test_the_page_may_not_delete_the_runs_themselves():
    said = refusal("page", keep="nothing")
    assert said and "keep=nothing" in said


def test_the_page_may_keep_the_selected_candidate():
    assert refusal("page", keep="selected") is None


def test_the_page_may_not_remove_strays():
    said = refusal("page", keep="trajectories", strays=True)
    assert said and "strays" in said


def test_the_terminal_may_do_both():
    assert refusal("terminal", keep="nothing") is None
    assert refusal("terminal", keep="trajectories", strays=True) is None


@pytest.mark.parametrize("surface", sorted(CONSOLE_RECLAIM))
def test_no_console_collects_past_the_grace_periods(surface):
    """``now`` is the one reclaim with no undo, so it stays at a shell."""
    said = refusal(surface, keep="trajectories", now=True)
    assert said and "restored" in said


@pytest.mark.parametrize("surface", sorted(CONSOLE_RECLAIM))
def test_applying_wants_the_runs_root_typed(surface):
    said = refusal(surface, keep="trajectories", apply=True, confirm=None)
    assert said and ROOT in said
    assert refusal(surface, keep="trajectories", apply=True, confirm="runs") is not None
    assert refusal(surface, keep="trajectories", apply=True, confirm=ROOT) is None


@pytest.mark.parametrize("surface", sorted(CONSOLE_RECLAIM))
def test_an_unknown_keep_is_refused_before_anything_else(surface):
    said = refusal(surface, keep="everything")
    assert said and "keep must be one of" in said


def test_an_unknown_surface_is_an_error_not_a_permission():
    with pytest.raises(storage.StorageError, match="unknown console surface"):
        refusal("somewhere-else", keep="trajectories")


def test_a_plan_is_shown_with_every_part_it_frees_counted_once():
    """free_bytes - free_bytes_before is zero on a dry run, so it cannot be it."""
    plan = {"dropped_bytes": 1, "relinked_bytes": 2, "deleted_bytes": 4,
            "stray_bytes": 8, "collected_bytes": 16,
            "free_bytes": 100, "free_bytes_before": 100}
    assert reclaim_freed_bytes(plan) == 31


def test_a_plan_missing_a_part_still_counts():
    assert reclaim_freed_bytes({"deleted_bytes": 5}) == 5
    assert reclaim_freed_bytes({}) == 0


def _runs(tmp_path):
    import json
    import os
    root = tmp_path / "runs"
    for name in ("a-run", "b-run", "c-pinned"):
        (root / name / "control").mkdir(parents=True)
        (root / name / "ledger.jsonl").write_text(json.dumps({"ts": 1.0}) + "\n", encoding="utf-8")
        os.utime(root / name / "ledger.jsonl", (1.0, 1.0))
    (root / "c-pinned/control/storage_pin.json").write_text("{}", encoding="utf-8")
    (root / "leftover").mkdir()
    (tmp_path / "store/objects").mkdir(parents=True)
    return root


def test_the_outline_names_every_run_and_its_refusal_without_sizing_any(tmp_path, monkeypatch):
    root = _runs(tmp_path)
    monkeypatch.setattr(storage, "_files", lambda path: pytest.fail("the outline walked a run"))
    outline = storage.reclaim_outline(root, quiet_s=60.0, active=lambda run: False)
    by_name = {row["run"]: row for row in outline}
    assert set(by_name) == {"a-run", "b-run", "c-pinned", "leftover"}
    assert by_name["a-run"]["refused"] == "" and by_name["leftover"]["stray"] is True
    assert "pinned" in by_name["c-pinned"]["refused"]


def test_the_exact_plan_says_where_it_has_got_to(tmp_path):
    root = _runs(tmp_path)
    seen = []
    storage.reclaim(root, tmp_path / "store", quiet_s=60.0, active=lambda run: False,
                    progress=lambda done, total, name: seen.append((done, total, name)))
    assert [name for _done, _total, name in seen] == [
        "a-run", "b-run", "c-pinned", "leftover", "collecting the store"]
    assert seen[0][:2] == (0, 4) and seen[-1][:2] == (4, 4)
