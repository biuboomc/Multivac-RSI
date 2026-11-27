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
