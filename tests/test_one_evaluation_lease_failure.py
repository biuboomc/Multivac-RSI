"""One evaluation whose lease never came up is that evaluation unmeasured, not the loop ended.

acc11o-1126a (#11's rerun), 2026-11-27: one unbilled FlashRSI probe's heval
lease went pending -> starting -> exited and was never failed, its caller's
wait ran out, and the evaluation was recorded ``failure {"kind": "unknown"}``.
The Broker raised "unbilled evaluation did not complete", the loop journalled
``loop_operation_failed`` and ended ``operation_failed``, and the run finished
``configured_loop_error`` with 8 of its 30 attempts billed and no final.

The run here is the real one end to end -- ``run_from_config``, the real
Broker, the real command evaluator behind the real threaded backend and its
``classify_failure`` -- with one thing stood in: the evaluator's lease, which
raises what ``request_ready`` raises now when a placed lease never came up.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi.compute.lease import ReadyDeadlinePassed
from multivac_rsi.run_config import RunConfig, run_from_config
from test_loop_host import OPS, PROBE_LEVEL, launch_config

#: The field's lease, so a reader can map the stand-in to the run it is from.
LEASE = "lease-3f6ead4b12b5"
STUCK = "STUCK"

PROBE_OPS = OPS + '''

def _probe(call, texts):
    names = []
    for index, text in enumerate(texts):
        name = "probe-%d-%d.txt" % (call["round"], index)
        (call["workspace"] / name).write_text(text, encoding="utf-8")
        names.append(name)
    out = call["evaluate"](candidates=names, level="probe")
    (call["workspace"] / ("probe-rows-%d.json" % call["round"])).write_text(
        json.dumps(out["candidates"]), encoding="utf-8")
    return {"observation": {"candidates": len(out["candidates"])}}


def probe_stuck_first(call):
    return _probe(call, ["STUCK baseline %d" % call["round"], "variant a", "variant b"])


def probe_stuck_second(call):
    return _probe(call, ["baseline %d" % call["round"], "STUCK variant", "variant b"])
'''


def stuck_lease(monkeypatch, marker=STUCK):
    """The command evaluator's lease never comes up for a candidate whose text says so."""
    from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter
    original = CommandEvaluationAdapter.score
    leased = {"n": 0}

    def score(self, candidate, target, *, run_dir):
        leased["n"] += 1
        path = Path(candidate)
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        if marker in text:
            error = ReadyDeadlinePassed(
                f"lease {LEASE} was not READY within its caller's 3600s "
                "(state=PROVISIONING, backend phase=starting)",
                lease_id=LEASE, state="PROVISIONING", reason=None, handle=None, node=None,
                deadline_s=3600, phase="starting", placed=True)
            error.attempts, error.failed_leases = 2, [LEASE, LEASE]
            raise error
        return original(self, candidate, target, run_dir=run_dir)
    monkeypatch.setattr(CommandEvaluationAdapter, "score", score)
    return leased


def probing(tmp_path, monkeypatch, op):
    config = launch_config(tmp_path, monkeypatch, {
        "invocation_levels": [PROBE_LEVEL],
        "loop": {"schema_version": "multivac_rsi.loop_structure.v1",
                 "positions": {"observe": [{"name": "probe", "plugin": "probe = package:ops.py:" + op,
                                            "outputs": ["observation"]}]}}})
    (tmp_path / "package" / "ops.py").write_text("import json\n" + PROBE_OPS, encoding="utf-8")
    return RunConfig.load(config.source_path)


def rows_of(run_dir, round_=1):
    [path] = list(Path(run_dir).rglob("probe-rows-%d.json" % round_))
    return json.loads(path.read_text(encoding="utf-8"))


def calls_of(run_dir):
    log = Path(run_dir) / "heval/probe_evaluation/calls.jsonl"
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def events_of(run_dir):
    return [json.loads(line) for line in
            (Path(run_dir) / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()]


def test_a_probe_whose_baseline_lease_never_came_up_is_unmeasured_and_the_loop_goes_on(
        tmp_path, monkeypatch):
    config = probing(tmp_path, monkeypatch, "probe_stuck_first")
    leased = stuck_lease(monkeypatch)

    report = run_from_config(config)

    # Not the field's ending: no operation_failed, no configured_loop_error.
    assert report["ok"] is True
    assert report["loop"]["stopped"] != "operation_failed"
    assert "loop_operation_failed" not in [row["event"] for row in events_of(config.run_dir)]
    rows = rows_of(config.run_dir)
    assert [row["unmeasured"] for row in rows] == [True, True, True]
    assert [row["attempted"] for row in rows] == [True, False, False]
    assert all(row["metrics"] == {} for row in rows)
    for row in rows:
        record = outcome_classes.read({"outcomes": row["outcomes"]})
        assert outcome_classes.unmeasured(record)
    handle = rows[0]["evaluation_handle"]
    assert handle and handle in rows[1]["reason"] and handle in rows[2]["reason"]
    # Short-circuited: the baseline's evaluation was the only one leased.
    assert leased["n"] == 1
    [call] = calls_of(config.run_dir)
    assert call["unmeasured"] == 3
    assert call["infrastructure_failure"]["kind"] == "infrastructure"
    assert call["infrastructure_failure"]["lease_id"] == LEASE


def test_a_failure_later_in_the_call_keeps_what_was_measured(tmp_path, monkeypatch):
    config = probing(tmp_path, monkeypatch, "probe_stuck_second")
    leased = stuck_lease(monkeypatch)

    report = run_from_config(config)

    assert report["ok"] is True
    rows = rows_of(config.run_dir)
    assert [row.get("unmeasured", False) for row in rows] == [False, True, True]
    assert rows[0]["metrics"] == {"score": 0.75}
    assert [row.get("attempted") for row in rows[1:]] == [True, False]
    assert leased["n"] == 2
    [call] = calls_of(config.run_dir)
    assert call["unmeasured"] == 2


# ------------------------------------------------- the billed gate, and the bound

GATE_OPS = OPS + '''

STUCK_ROUNDS = {
    "always": None,
    "first": {1},
    "reset": {1, 2, 4, 5},
    "gap": {1, 3, 4},
}


def _stuck(call, pattern):
    rounds = STUCK_ROUNDS[pattern]
    return rounds is None or call["round"] in rounds


def _candidate(call, pattern):
    text = ("STUCK " if _stuck(call, pattern) else "") + "candidate for round %d" % call["round"]
    (call["workspace"] / "cand.txt").write_text(text, encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "changed_surface": "solver"}}


def stuck_always(call):
    return _candidate(call, "always")


def stuck_first(call):
    return _candidate(call, "first")


def stuck_reset(call):
    return _candidate(call, "reset")


def stuck_gap(call):
    return _candidate(call, "gap")


def refuse_round_two(call):
    ok = call["round"] != 2
    return {"validation": {"ok": ok, "checks": {"non_empty": ok}}}
'''


def gating(tmp_path, monkeypatch, op, *, rounds, asynchronous=False, refuse_two=False):
    positions = {"change": [{"name": "mutate", "plugin": "mutate = package:ops.py:" + op,
                             "outputs": ["candidate"]}]}
    if refuse_two:
        positions["change->experiment"] = [{"name": "validate",
                                            "plugin": "validate = package:ops.py:refuse_round_two",
                                            "inputs": ["candidate"], "outputs": ["validation"]}]
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1", "rounds": rounds,
        "positions": positions}})
    (tmp_path / "package" / "ops.py").write_text(GATE_OPS, encoding="utf-8")
    if asynchronous:
        manifest_path = tmp_path / "package" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["evaluation_config"]["targets"][0]["execution_mode"] = "async"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return RunConfig.load(config.source_path)


def loop_events(run_dir, name):
    return [row for row in events_of(run_dir) if row["event"] == name]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_three_laps_that_measured_nothing_end_the_loop_by_name(tmp_path, monkeypatch, asynchronous):
    config = gating(tmp_path, monkeypatch, "stuck_always", rounds=6, asynchronous=asynchronous)
    stuck_lease(monkeypatch)

    report = run_from_config(config)

    loop = report["loop"]
    assert loop["stopped"] == "unmeasured_laps_exhausted"
    assert loop["rounds_run"] == 3
    assert "loop_operation_failed" not in [row["event"] for row in events_of(config.run_dir)]
    assert [row["in_a_row"] for row in loop_events(config.run_dir, "loop_lap_unmeasured")] == [1, 2, 3]
    [ended] = loop_events(config.run_dir, "loop_unmeasured_laps_exhausted")
    assert ended["laps"] == 3 and ended["cap"] == 3
    # The loop ended by its own bound, so it still wrote itself down and selected.
    summary = json.loads((Path(config.run_dir) / "loop/summary.json").read_text(encoding="utf-8"))
    assert summary["stopped"] == "unmeasured_laps_exhausted"


def test_one_billed_evaluation_on_failed_infrastructure_costs_its_lap_only(tmp_path, monkeypatch):
    config = gating(tmp_path, monkeypatch, "stuck_first", rounds=3)
    stuck_lease(monkeypatch)

    report = run_from_config(config)

    loop = report["loop"]
    assert loop["rounds_run"] == 3 and loop["stopped"] == ""
    assert loop["laps"][0]["refused"] is True
    assert [lap["refused"] for lap in loop["laps"][1:]] == [False, False]
    [unmeasured] = loop_events(config.run_dir, "loop_evaluation_unmeasured")
    assert unmeasured["lease_id"] == LEASE and unmeasured["evaluation_handle"]


def test_a_measured_lap_resets_the_count(tmp_path, monkeypatch):
    config = gating(tmp_path, monkeypatch, "stuck_reset", rounds=5)
    stuck_lease(monkeypatch)

    loop = run_from_config(config)["loop"]

    assert loop["rounds_run"] == 5 and loop["stopped"] == ""
    assert [row["in_a_row"] for row in loop_events(config.run_dir, "loop_lap_unmeasured")] == [1, 2, 1, 2]


def test_a_lap_with_no_evaluation_neither_counts_nor_resets(tmp_path, monkeypatch):
    """Round 2's candidate is refused before the gate: no evaluation settled."""
    config = gating(tmp_path, monkeypatch, "stuck_gap", rounds=6, refuse_two=True)
    stuck_lease(monkeypatch)

    loop = run_from_config(config)["loop"]

    assert loop["stopped"] == "unmeasured_laps_exhausted"
    assert loop["rounds_run"] == 4
    rows = loop_events(config.run_dir, "loop_lap_unmeasured")
    assert [(row["round"], row["in_a_row"]) for row in rows] == [(1, 1), (3, 2), (4, 3)]
