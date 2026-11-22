"""The final evaluation record says what its scores cannot see, next to them.

A task package's ``known_gameable_surface`` was read by no code: it reached
neither the final evaluation record nor ``result.json``. And a final candidate
that carried the practice instances themselves (gen1 of
aisle-color001-gen5cont-20261118a: a table keyed by every practised target)
was scored on disjoint ones with nothing saying what that number left out.
Both now sit beside the scores; neither changes one.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi import practice_carryover
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig
from multivac_rsi.run_result import derive_result
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import FakeEvaluation, _options
from test_run_config import setup_config

SURFACE = "Practising on a split and keeping its answers scores well there and nowhere else."
TABLE = "TABLE = {(52.35, 10.78, 5.61): 'recipe a',\n         (56.29, 1.04, -9.86): 'recipe b'}\n"


class Fingerprinting(FakeEvaluation):
    """A plugin whose package declares what identifies an instance: it records them when it freezes."""

    def freeze(self, context):
        facts = super().freeze(context)
        practice_carryover.record_instance_fingerprints(context.host.run_dir, [
            {"id": "inst-p01", "split": "practice",
             "numbers": [{"field": "target", "values": [52.35, 10.78, 5.61], "decimals": 2}]},
            {"id": "inst-p02", "split": "practice",
             "numbers": [{"field": "target", "values": [56.29, 1.04, -9.86], "decimals": 2}]},
            {"id": "inst-t01", "split": "test",
             "numbers": [{"field": "target", "values": [64.62, -43.16, 39.6], "decimals": 2}]}],
            splits={"practice": {"agent_visible": True, "feedback": True}, "test": {"final": True}},
            declared_by="fixture package: extra.instance_fingerprints")
        return facts


@pytest.fixture
def fingerprinting(monkeypatch):
    monkeypatch.setattr(configured, "load_task_evaluation", lambda name, options: Fingerprinting(**options))


@pytest.fixture
def plain(monkeypatch):
    monkeypatch.setattr(configured, "load_task_evaluation", lambda name, options: FakeEvaluation(**options))


def _run(tmp_path, solver, *, surface=SURFACE):
    path, _raw = setup_config(tmp_path)
    spec = json.loads((tmp_path / "package/task.json").read_text())
    if surface is not None:
        spec.setdefault("extra", {})["known_gameable_surface"] = surface
    (tmp_path / "package/task.json").write_text(json.dumps(spec))
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial solver")
    (config.package / "agent_protocol.md").write_text("Submit solver.txt and select a final attempt.")
    setup = ConfiguredTaskSetup(**_options(tmp_path))
    package = setup.prepare_package(load_task_package(config.package))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    try:
        setup.prepare_agent(host, package)
        mount = host.run_dir / "agent-child"
        mount.mkdir()
        setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                         agent_mount_path=lambda lease: "/research/work"), "lease")
        (mount / "solver.txt").write_text(solver)
        ack = host._eval_broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
        assert host._eval_broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})["status"] == "completed"
        host._eval_broker.request_final({"attempt_id": ack["attempt_id"]})
        return setup.finalize(host, package, {"ok": True}), host
    finally:
        host.close()
        setup.close(host)


def _scans(host):
    return [row for row in host.trajectory_journal().load() if row["event"] == "practice_carryover_scan"]


def test_the_final_record_quotes_the_gameable_surface_and_the_carryover_beside_the_scores(tmp_path, fingerprinting):
    final, host = _run(tmp_path, TABLE)
    assert final["ok"] is True
    assert final["metrics"] == {"initial": {"score": 0.75}, "selected": {"score": 0.75}}
    assert final["known_gameable_surface"] == SURFACE
    carried = final["practice_carryover"]
    assert carried["report"] == "final_evaluation/practice_carryover.json"
    assert carried["declared_by"] == "fixture package: extra.instance_fingerprints"
    selected = carried["candidates"]["selected"]
    assert selected["status"] == "found" and selected["carried_instances"] == {"practice": ["inst-p01", "inst-p02"]}
    assert selected["containers"][0]["name"] == "TABLE" and selected["containers"][0]["as_keys"] == 2
    assert selected["applies_on_final"] == [] and "cannot apply on a final split" in selected["statement"]
    assert selected["attempt_id"] == host._eval_broker.selected_attempt_id
    # The reference is scanned too, and says what it found: nothing, which is not evidence of nothing.
    assert carried["candidates"]["initial"]["status"] == "none"
    report = json.loads((host.run_dir / carried["report"]).read_text())
    assert report["candidates"]["selected"]["locations"][0]["container"] == "TABLE"
    # The gate scanned the candidate when its round completed, too.
    assert [(row["label"], row["status"]) for row in _scans(host)] == [
        ("gate", "found"), ("initial", "none"), ("selected", "found")]


def test_result_json_quotes_both_next_to_the_held_out_scores(tmp_path, fingerprinting):
    final, host = _run(tmp_path, TABLE)
    (host.run_dir / "control/monitor_result.json").write_text(json.dumps({"ok": True, "task_finalization": final}))
    (host.run_dir / "heval").mkdir(exist_ok=True)
    (host.run_dir / "heval/candidate_selection.json").write_text(json.dumps(
        {"attempt_id": final["selected_attempt_id"], "selected": True, "kind": "code"}))
    held_out = derive_result(host.run_dir)["held_out"]
    assert held_out["selected"]["metrics"] == {"score": 0.75}
    assert held_out["known_gameable_surface"] == SURFACE
    carried = held_out["practice_carryover"]
    assert carried["report"] == "final_evaluation/practice_carryover.json"
    assert carried["candidates"]["selected"]["carried_instances"] == {"practice": ["inst-p01", "inst-p02"]}


def test_a_scan_that_fails_is_recorded_and_the_scores_stand(tmp_path, fingerprinting, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("scanner fell over")
    monkeypatch.setattr(practice_carryover, "scan_final_candidates", broken)
    final, host = _run(tmp_path, TABLE)
    assert final["ok"] is True and final["metrics"]["selected"] == {"score": 0.75}
    assert final["practice_carryover"] == {"status": "error", "error": "RuntimeError: scanner fell over"}
    [row] = [row for row in _scans(host) if row.get("label") != "gate"]
    assert row["ok"] is False and row["status"] == "error" and "scanner fell over" in row["error"]


def test_a_package_that_declares_neither_says_what_was_not_scanned(tmp_path, plain):
    """No fingerprints and no per-instance results: the record says so, and why, instead of nothing.

    Gen4 of aisle-color001-gen5cont-20261118a ran on a package that declared
    no fingerprints; the scan returned before writing anything, and nobody
    could tell "nothing found" from "never looked"."""
    final, host = _run(tmp_path, TABLE, surface=None)
    assert final["ok"] is True and "known_gameable_surface" not in final
    carried = final["practice_carryover"]
    assert carried["report"] == "final_evaluation/practice_carryover.json"
    for label in ("initial", "selected"):
        summary = carried["candidates"][label]
        assert summary["status"] == "not_scanned"
        assert summary["declared"]["reason"] == practice_carryover.NO_DECLARATION
        assert summary["values"]["reason"] == practice_carryover.NO_VALUES
    assert (host.run_dir / "final_evaluation" / practice_carryover.REPORT_FILE).is_file()
    assert [(row["label"], row["status"]) for row in _scans(host)] == [
        ("gate", "not_scanned"), ("initial", "not_scanned"), ("selected", "not_scanned")]
    (host.run_dir / "control/monitor_result.json").write_text(json.dumps({"ok": True, "task_finalization": final}))
    (host.run_dir / "heval/candidate_selection.json").write_text(json.dumps(
        {"attempt_id": final["selected_attempt_id"], "selected": True, "kind": "code"}))
    held_out = derive_result(host.run_dir)["held_out"]
    assert "known_gameable_surface" not in held_out
    assert held_out["practice_carryover"]["candidates"]["selected"]["status"] == "not_scanned"


def test_a_run_finalized_before_this_still_quotes_its_frozen_surface(tmp_path):
    """``result.json`` derived again for an older run reads the surface from its frozen task spec."""
    run = tmp_path / "run-old"
    (run / "control").mkdir(parents=True)
    (run / "control/monitor_result.json").write_text(json.dumps(
        {"ok": True, "task_finalization": {"selected_attempt_id": "a1", "metrics": {"selected": {"score": 1.0}}}}))
    (run / "heval").mkdir()
    (run / "heval/candidate_selection.json").write_text(json.dumps({"attempt_id": "a1", "selected": True,
                                                                   "kind": "code"}))
    (run / "final_evaluation/selected").mkdir(parents=True)
    (run / "final_evaluation/selected/receipt.json").write_text(json.dumps({"metrics": {"score": 1.0}}))
    (run / "task_spec.json").write_text(json.dumps({"extra": {"known_gameable_surface": SURFACE}}))
    held_out = derive_result(run)["held_out"]
    assert held_out["known_gameable_surface"] == SURFACE and "practice_carryover" not in held_out
    assert "task_spec.json" in derive_result(run)["sources"]
