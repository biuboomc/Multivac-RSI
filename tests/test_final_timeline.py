"""Step 7: a stack root's result carries each layer's structure chain and its height over rounds."""
from __future__ import annotations

from types import SimpleNamespace

from multivac_rsi.task_evaluations.layer import LayerEvaluation
from tests.test_run_structure import _host
from tests.test_stack_edits_final import STACK


def _sealed(run_dir, *, stack, height=1):
    plugin = LayerEvaluation(base_config={"agent": {}}, layers=[{"activation": {"plugin": "schedule"}}],
                             accepted="base", stack=stack)
    record = {"state": "completed", "returncode": 0, "run_dir": None,
              "result": {"ok": True, "stop": "selected", "task_finalization": {"ok": True}}}
    plugin.coordinator = SimpleNamespace(
        lower_record=lambda: record, lower_is_layer=True, index=2, level=2, rounds=[], activations=[],
        versions=SimpleNamespace(records=lambda: []), host=SimpleNamespace(run_dir=run_dir),
        stack_editor=SimpleNamespace(tree=SimpleNamespace(height=height)))
    return plugin.final(None, None)


def test_a_stack_root_reports_each_layer_chain_and_its_height_over_rounds(tmp_path):
    sealed = _sealed(_host(tmp_path), stack=STACK)
    assert sealed["structure_versions"] == {"(this run)": ["v0000", "v0001"]}
    assert sealed["height_timeline"] == [{"round": 0, "height": 1}, {"round": 1, "height": 2},
                                         {"round": 3, "height": 1}]


def test_an_unedited_stack_has_one_height(tmp_path):
    (tmp_path / "quiet").mkdir()
    sealed = _sealed(tmp_path / "quiet", stack=STACK, height=3)
    assert sealed["height_timeline"] == [{"round": 0, "height": 3}]
    assert sealed["structure_versions"] == {}


def test_a_plain_layered_root_reports_its_chains_and_stack_edits_too(tmp_path):
    """v02lay-s67 (a two-layer accepted-top run, no stack host) patched its loop
    twice and its result named neither version: the keys were stack-root only."""
    plain = _sealed(_host(tmp_path), stack=None)
    assert plain["structure_versions"] == {"(this run)": ["v0000", "v0001"]}
    assert plain["stack_edits"]["count"] == 2
    (tmp_path / "quiet").mkdir()
    (tmp_path / "quiet/monitor_trajectory.jsonl").write_text("")
    quiet = _sealed(tmp_path / "quiet", stack=None)
    assert quiet["stack_edits"] == {"count": 0, "edits": []}
    assert quiet["height_timeline"] == [{"round": 0, "height": 1}]
