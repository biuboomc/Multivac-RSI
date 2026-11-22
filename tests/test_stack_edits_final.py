"""A stack root's result lists the stack edits that took effect, apart from loop patches.

v02lay-s5-20261114a: the host inserted L2 at round 1 and removed it at round 3,
and its task_finalization said ``structure_patches: 0`` -- correctly, since
that counts edits of a layer's loop, but nothing else in the result said the
stack had changed. ``stack_edits`` is read from the root's own journal, the
record of an edit taking effect.
"""
import json
from types import SimpleNamespace

from multivac_rsi.task_evaluations.layer import LayerEvaluation, stack_edits

ADDED = {"ts": "2026-11-14T12:28:20Z", "event": "layer_added", "round": 1, "child_id": "l002-946a35",
         "label": "L2", "above": "L1", "adopted": "l001-081af6", "author": "operator", "height": 2,
         "version": "v0001"}
REMOVED = {"ts": "2026-11-14T13:03:31Z", "event": "layer_removed", "round": 3, "child_id": "l002-946a35",
           "label": "L2", "at": "L2", "lower": "l001-081af6", "adopted_by": "host", "author": "operator",
           "height": 1, "version": "v0002"}


def _journal(run_dir, rows):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "monitor_trajectory.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows) + "not json\n")
    return run_dir


def _sealed(run_dir, *, stack):
    plugin = LayerEvaluation(base_config={"agent": {}}, layers=[{"activation": {"plugin": "schedule"}}],
                             accepted="base", stack=stack)
    record = {"state": "completed", "returncode": 0, "run_dir": None,
              "result": {"ok": True, "stop": "selected", "task_finalization": {"ok": True}}}
    plugin.coordinator = SimpleNamespace(
        lower_record=lambda: record, lower_is_layer=True, index=2, level=2, rounds=[], activations=[],
        versions=SimpleNamespace(records=lambda: []), host=SimpleNamespace(run_dir=run_dir))
    return plugin.final(None, None)


STACK = {"host": "platform", "max_height": 2, "layer_template": {"harness": "/x/harness"}}


def test_the_root_lists_each_edit_from_its_journal(tmp_path):
    run = _journal(tmp_path / "host", [{"event": "loop_started"}, ADDED,
                                       {"event": "loop_structure_patched", "round": 2},
                                       {"event": "stack_levels_recomputed", "round": 3}, REMOVED])
    sealed = _sealed(run, stack=STACK)
    assert sealed["stack_edits"] == {"count": 2, "edits": [
        {"round": 1, "op": "insert", "label": "L2", "version": "v0001", "author": "operator"},
        {"round": 3, "op": "remove", "label": "L2", "version": "v0002", "author": "operator"}]}
    # Loop patches are counted on their own, and stack edits are never folded in.
    assert "structure_patches" in sealed


def test_no_edits_is_zero_and_an_unreadable_journal_is_unknown(tmp_path):
    assert _sealed(_journal(tmp_path / "quiet", [{"event": "loop_started"}]), stack=STACK)["stack_edits"] \
        == {"count": 0, "edits": []}
    assert stack_edits(tmp_path / "missing") is None
    assert stack_edits(None) is None


def test_a_layer_without_a_stack_reports_its_stack_edits_too(tmp_path):
    run = _journal(tmp_path / "plain", [ADDED])
    assert _sealed(run, stack=None)["stack_edits"]["count"] == 1
