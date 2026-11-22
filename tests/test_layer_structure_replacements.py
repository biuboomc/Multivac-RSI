"""A layered result says how many times the cycle below was replaced.

v02bfix-a3-20261113c: the child trajectory has two loop_structure_replaced
events (rounds 2 and 3), and the layer's task_finalization had no field for
them, so a reader of the result could not tell the configured cycle's rounds
from a replaced one's without opening the child's journal.
"""
import json
from types import SimpleNamespace

from multivac_rsi.child_runs import child_result
from multivac_rsi.monitoring.runtime import RuntimeObserver
from multivac_rsi.task_evaluations.layer import LayerEvaluation, structure_replacements


def _lower_run(path, replaced):
    path.mkdir(parents=True)
    rows = [{"ts": "2026-11-12T21:00:00Z", "event": "loop_started"}]
    rows += [{"ts": "2026-11-12T21:05:14Z", "event": "loop_structure_replaced", "round": r,
              "version": f"L0-lower-loop@v{r:04d}", "depth": 1, "operations": ["mutate"]}
             for r in replaced]
    rows += [{"ts": "2026-11-12T23:00:00Z", "event": "loop_finished"}]
    (path / "monitor_trajectory.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows) + "not json\n")
    return path


def _sealed(tmp_path, run_dir):
    plugin = LayerEvaluation(base_config={"agent": {}}, layers=[{"activation": {"plugin": "schedule"}}],
                             accepted="top")
    record = {"state": "completed", "returncode": 0, "run_dir": str(run_dir) if run_dir else None,
              "result": {"ok": True, "stop": "selected", "task_finalization": {"ok": True}}}
    plugin.coordinator = SimpleNamespace(
        lower_record=lambda: record, lower_is_layer=False, index=plugin.index, level=plugin.level,
        rounds=[], activations=[], versions=SimpleNamespace(records=lambda: []))
    return plugin.final(None, None)


def test_the_layered_finalization_counts_the_replacements_below_it(tmp_path):
    run = _lower_run(tmp_path / "child" / "run", [2, 3])
    sealed = _sealed(tmp_path, run)
    assert sealed["structure_replacements"] == 2


def test_none_replaced_is_zero_and_an_unreadable_lower_run_is_unknown(tmp_path):
    assert _sealed(tmp_path, _lower_run(tmp_path / "quiet", []))["structure_replacements"] == 0
    assert _sealed(tmp_path, None)["structure_replacements"] is None
    assert structure_replacements(tmp_path / "missing") is None


def test_the_run_result_carries_the_count(tmp_path):
    host = SimpleNamespace(run_dir=tmp_path, monitor_resources=lambda: [])
    observer = RuntimeObserver(host, interval_s=.02).start()
    observer.close(report={"ok": True, "stop": "loop_wall_deadline",
                           "task_finalization": {"ok": True, "structure_replacements": 2}})
    result = json.loads((tmp_path / "control/monitor_result.json").read_text())
    assert result["structure_replacements"] == 2
    # And a parent reading this run as its child sees it too.
    assert child_result(tmp_path)["structure_replacements"] == 2
