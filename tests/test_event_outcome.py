"""What came of an event is classified once, by its writer, and every view shows the same word for it.

``ok: false`` used to read as a failure everywhere. The real events below were not failures: an answer
asked for before there was one (``iea37-uiverify-202611220610``), optional evidence that was never produced,
and a run an operator stopped (``iea37-uiverify-202611220530``).
"""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from multivac_rsi import agent_cpu, agent_gate, agent_process, agent_worker, event_outcome, run_facts
from multivac_rsi.activity import GATE, read_run
from multivac_rsi.activity.feed import said
from multivac_rsi.monitor import TrajectoryJournal

SRC = Path(__file__).resolve().parents[1] / "src/multivac_rsi"
FIXTURES = Path(__file__).resolve().parent / "fixtures/activity"

#: The real events with ``ok: false`` of the two runs, as written (fields cut to the ones that say what
#: happened), and what each was.
REAL = [
    ("0530", "native_trace_retained", {"ok": False, "mode": "optional", "engine": "dsh", "from_snapshot": False,
                                       "reason": "no native trace retention receipt was written"}, "skipped"),
    ("0530", "native_checkpoint_retained", {"ok": False, "mode": "optional", "engine": "dsh",
                                            "reason": "no native checkpoint retention receipt was written"},
     "skipped"),
    ("0530", "agent_session_end", {"ok": False, "stop_reason": "controller_stop"}, "stopped"),
    ("0610", "last_result", {"ok": False, "error": "no eval result in this session"}, "none"),
    ("0610", "layer.describe", {"ok": False, "error": "this run is not a layer of a stack",
                                "code": "not_configured"}, "none"),
    ("0610", "eval.wait", {"ok": False, "error": "unknown evaluation attempt_id", "code": "policy"}, "failed"),
    ("0610", "agent_iteration_budget", {"ok": False, "narrowed": True}, None),
]


@pytest.mark.parametrize("run,event,fields,expected", REAL, ids=[f"{r}-{e}" for r, e, _, _ in REAL])
def test_the_real_events_are_what_they_were(run, event, fields, expected):
    assert event_outcome.classify(event, fields) == expected


def test_required_evidence_not_kept_is_a_failure_and_optional_evidence_that_failed_too():
    never = "no native trace retention receipt was written"
    assert event_outcome.classify("native_trace_retained", {"ok": False, "mode": "required", "reason": never}) \
        == "failed"
    assert event_outcome.classify("native_trace_retained", {"ok": False, "mode": "optional",
                                                            "reason": "archive digest mismatch"}) == "failed"


def test_a_wait_that_returned_before_the_end_is_waiting():
    assert event_outcome.classify("eval.wait", {"ok": True, "observation_timed_out": True}) == "waiting"
    assert event_outcome.classify("last_result", {"ok": True, "status": "pending"}) == "waiting"
    assert event_outcome.classify("eval.wait", {"ok": True, "status": "completed"}) == "ok"


# ------------------------------------------------------------- every stop
def _strings_at(tree: ast.AST) -> set[str]:
    """Stop names a module writes: ``{"stop": "..."}`` and ``stop=`` / ``stop_reason=`` keywords with a literal,
    and the names in ``(<deadline>, "<name>")`` pairs (the runner's time stops)."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "stop" and isinstance(value, ast.Constant) \
                        and isinstance(value.value, str):
                    found.add(value.value)
        elif isinstance(node, ast.keyword) and node.arg in ("stop", "stop_reason") \
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            found.add(node.value.value)
        elif isinstance(node, ast.Tuple) and len(node.elts) == 2 and isinstance(node.elts[0], ast.Name) \
                and node.elts[0].id.endswith("_at") and isinstance(node.elts[1], ast.Constant):
            found.add(node.elts[1].value)
    return found


def _failure_stops(tree: ast.AST) -> set[str]:
    """``own_loop._failure_stop``: the error kinds it passes through, and its default."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_failure_stop":
            return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and n.value != "error_kind"}
    raise AssertionError("own_loop has no _failure_stop")


def producer_stops() -> set[str]:
    trees = {name: ast.parse((SRC / name).read_text(encoding="utf-8"))
             for name in ("runner/main.py", "runner/own_loop.py", "agent_process.py", "agent_worker.py")}
    stops = set().union(*(_strings_at(tree) for tree in trees.values()))
    stops |= _failure_stops(trees["runner/own_loop.py"])
    # own_loop writes f"continuation_{decision.state}" for the two states it gives up on.
    source = (SRC / "runner/own_loop.py").read_text(encoding="utf-8")
    assert 'f"continuation_{decision.state}"' in source and 'decision.state in {"missing", "invalid"}' in source
    stops |= {"continuation_missing", "continuation_invalid"}
    stops |= set(agent_cpu.SESSION_FAILURE_STOPS.values()) | {"unclassified_error"}
    stops |= set(agent_process.EVIDENCE_STOPS) | set(agent_process.STARTUP_STOPS)
    stops |= {agent_worker.CONTROLLER_STOP, run_facts.OPERATOR_STOP, run_facts.CONTROLLER_SIGNAL}
    # The runner's own list of endings it treats as the session's own.
    main = (SRC / "runner/main.py").read_text(encoding="utf-8")
    assert '{"selected", "attempts", "wall_time", "score", "session_time", "agent"}' in main
    stops |= {"selected", "attempts", "wall_time", "score", "session_time", "agent"}
    return stops


def test_every_stop_a_producer_writes_is_classified():
    stops = producer_stops()
    assert len(stops) > 30, sorted(stops)  # the reader reads what it is meant to
    assert stops <= set(event_outcome.STOP_OUTCOMES), sorted(stops - set(event_outcome.STOP_OUTCOMES))


def test_the_stop_reader_finds_a_stop_added_to_a_producer():
    tree = ast.parse('def f():\n    return {"stop": "brand_new_stop", "turns": 1}\n')
    assert "brand_new_stop" in _strings_at(tree)
    assert "brand_new_stop" not in event_outcome.STOP_OUTCOMES


# ---------------------------------------------------------- the writers
def test_the_trajectory_writer_stores_the_outcome_beside_ok(tmp_path):
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=True)
    journal.append("last_result", ok=False, error=event_outcome.NO_EVAL_RESULT)
    journal.append("agent_session_end", ok=False, stop_reason="controller_stop")
    journal.append("eval.wait", ok=True, observation_timed_out=True)
    journal.append("agent_session_start", harness="dsh")
    rows = journal.load()
    assert [row.get("outcome") for row in rows] == ["none", "stopped", "waiting", None]
    assert [row["ok"] for row in rows[:3]] == [False, False, True]           # ok stays as it was
    md = (tmp_path / "monitor_trajectory.md").read_text(encoding="utf-8")
    assert "last_result | none" in md and "agent_session_end | stopped" in md and "FAIL" not in md


def test_the_gate_classifies_from_its_whole_answer_and_tells_the_trajectory(tmp_path):
    from multivac_rsi.agent_gate import AgentGateServer
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    server = AgentGateServer.__new__(AgentGateServer)
    server._audit_path, server._trajectory = tmp_path / "gate_audit.jsonl", journal
    import threading
    server._audit_lock = threading.Lock()
    answers = [
        ({"op": "eval.wait"}, {"ok": True, "result": {"status": "running", "observation_timed_out": True}}),
        ({"op": "loop.describe"}, agent_gate.AgentGateHandler(None).handle({"op": "loop.describe"})),
        ({"op": "eval.score"}, agent_gate.AgentGateHandler(None).handle({"op": "eval.score"})),
        ({"op": "eval.status"}, {"ok": True, "result": {"status": "completed"}}),
    ]
    for request, answer in answers:
        server._audit(request, answer)
    audit = [json.loads(line) for line in (tmp_path / "gate_audit.jsonl").read_text().splitlines()]
    assert [line["outcome"] for line in audit] == ["waiting", "none", "failed", "ok"]
    assert [row["outcome"] for row in journal.load()] == ["waiting", "none", "failed", "ok"]


def test_a_loop_operation_on_a_run_with_no_loop_is_not_configured_not_unknown():
    answer = agent_gate.AgentGateHandler(None).handle({"op": "loop.describe"})
    assert answer["ok"] is False and answer["error"]["code"] == "not_configured", answer
    assert "unknown op" not in answer["error"]["message"]
    assert agent_gate.AgentGateHandler(None).handle({"op": "loop.nonsense"})["error"]["message"].startswith(
        "unknown op")


# ------------------------------------------------------------ the views
def _gate_rows(tmp_path: Path, lines: list[dict]) -> list[dict]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    (run / "gate_audit.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return [row for row in read_run(run)["rows"] if row["kind"] == GATE]


ONE_OF_EACH = [
    {"ts": "2026-11-22T07:00:00Z", "op": "eval.status", "ok": True, "outcome": "ok"},
    {"ts": "2026-11-22T07:00:01Z", "op": "eval.wait", "ok": False, "outcome": "failed", "error": "boom"},
    {"ts": "2026-11-22T07:00:02Z", "op": "eval.last_result", "ok": False, "outcome": "none",
     "error": "no eval result in this session"},
    {"ts": "2026-11-22T07:00:03Z", "op": "eval.wait", "ok": True, "outcome": "waiting"},
    {"ts": "2026-11-22T07:00:04Z", "op": "eval.score", "ok": False, "outcome": "failed",
     "error": "agent gate refuses sealed eval op 'eval.score'; Host-only (multivac_rsi.heval)"},
]

WORD_PROBE = r"""
const UI = globalThis.MultivacRsiUI, stream = new El("div"), rows = JSON.parse(process.argv[2]);
new UI.Conversation(stream).apply({ gen: 1, full: true, removed: [], inferred: {},
  rows_upsert: rows.map((row, i) => ({ id: "r" + i, row })) });
console.log(JSON.stringify(rows.map((_, i) => stream.children.find(e => e.dataset.id === "r" + i)
  .all().map(e => e.textContent).join(" "))));
"""


def _web(tmp_path: Path, rows: list[dict]) -> list[str]:
    from multivac_rsi.runs_web import RING_COMPONENTS
    from tests.test_runs_web_ring import DOM_SHIM
    script = tmp_path / "probe.js"
    script.write_text(DOM_SHIM + RING_COMPONENTS + WORD_PROBE, encoding="utf-8")
    done = subprocess.run(["node", str(script), json.dumps(rows)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")
def test_web_and_terminal_show_the_same_word_for_each_outcome(tmp_path):
    rows = _gate_rows(tmp_path, ONE_OF_EACH)
    words = [row["outcome_word"] for row in rows]
    assert words == ["done", "failed", "not yet", "waiting", "refused"]
    web, terminal = _web(tmp_path, rows), [said(row) or "" for row in rows]
    for word, shown, line in zip(words, web, terminal):
        if word == "done":
            assert "failed" not in shown and "failed" not in line
            continue
        assert word in shown and word in line, (word, shown, line)
    assert "Host-only" in web[4]


@pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")
def test_an_old_run_s_records_fall_back_to_ok_and_none_of_them_reads_as_failed(tmp_path):
    """0610's gate audit as it was written: no ``outcome`` on any line."""
    lines = [json.loads(line) for line in (FIXTURES / "gate_audit_iea37_0610.jsonl").read_text().splitlines()]
    assert not any("outcome" in line for line in lines)
    rows = _gate_rows(tmp_path, lines)
    failed_before = [row for row in rows if row["status"] == "failed"]
    assert len(failed_before) == 4
    web, terminal = _web(tmp_path, rows), [said(row) or "" for row in rows]
    for row, shown, line in zip(rows, web, terminal):
        assert row["outcome"] is None
        assert "failed" not in shown and "failed" not in line, (shown, line)
        if row["status"] == "failed":
            assert "unclassified (old record)" in shown and "unclassified (old record)" in line
            assert row["error"].split(": ", 1)[-1][:20] in shown
        else:
            assert row["outcome_word"] == "done"
