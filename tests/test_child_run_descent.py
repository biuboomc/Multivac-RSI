"""A layered run does its work in a child, and no console could open one.

Measured on the control host, 2026-11-10: 113 child runs under 176 top-level
runs, nesting three deep, holding 47521 trajectory rows. On
``ac001-val-ai4ai-double-20261109b`` the parent's journal is 679 rows of which
**628 are layer.await**, while the child's 256 rows carry the work -- 75
lease.exec, 54 layer.resume, 26 eval.attempt_status. A console listing only the
top level shows a reader the waiting and not the work.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.child_runs import MAX_CHILD_DEPTH, child_run_id, child_run_path, child_runs


def a_run_dir(path: Path, rows: int = 0) -> Path:
    (path / "control").mkdir(parents=True)
    (path / "control/run_config.json").write_text(json.dumps({"package": "/p"}),
                                                  encoding="utf-8")
    if rows:
        (path / "monitor_trajectory.jsonl").write_text(
            "".join(json.dumps({"event": "lease.exec", "n": i}) + "\n" for i in range(rows)),
            encoding="utf-8")
    return path


def layered(root: Path, depth: int = 2) -> Path:
    """A run whose work is `depth` levels down, the way loop_host nests them."""
    top = a_run_dir(root / "layered", rows=3)
    at = top
    for level in range(1, depth + 1):
        at = a_run_dir(at / "children" / f"l{level:03d}-abc" / "run", rows=10 * level)
    return top


def test_a_run_without_children_has_none(tmp_path):
    assert child_runs(a_run_dir(tmp_path / "plain")) == []


def test_every_nesting_level_is_found_outermost_first(tmp_path):
    top = layered(tmp_path, depth=3)
    found = child_runs(top)
    assert [child_run_id(top, child) for child in found] == [
        "children/l001-abc/run",
        "children/l001-abc/run/children/l002-abc/run",
        "children/l001-abc/run/children/l002-abc/run/children/l003-abc/run",
    ]


def test_an_id_round_trips_and_an_invented_one_does_not(tmp_path):
    """The id comes from a request, so it never builds a path by itself."""
    top = layered(tmp_path)
    child = child_runs(top)[0]
    assert child_run_path(top, child_run_id(top, child)) == child
    for invented in ("children/../../etc/run", "children/nope/run", "", "/etc"):
        assert child_run_path(top, invented) is None


def test_a_symlinked_child_is_not_followed(tmp_path):
    """A run directory is a site's evidence; a link out of it is another run."""
    top = a_run_dir(tmp_path / "top")
    elsewhere = a_run_dir(tmp_path / "elsewhere")
    (top / "children" / "l001-abc").mkdir(parents=True)
    (top / "children" / "l001-abc" / "run").symlink_to(elsewhere)
    assert child_runs(top) == []


def test_the_descent_is_bounded(tmp_path):
    top = layered(tmp_path, depth=MAX_CHILD_DEPTH + 3)
    assert len(child_runs(top)) == MAX_CHILD_DEPTH


def test_a_shallower_limit_is_honoured(tmp_path):
    top = layered(tmp_path, depth=4)
    assert len(child_runs(top, max_depth=2)) == 2
