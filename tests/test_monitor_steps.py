"""The Monitor's step chart: best score so far against stack tokens, labelled from the run's own records."""
import json
import threading
from urllib.request import urlopen

import pytest

from multivac_rsi.monitoring.curves import headline, step_chart
from multivac_rsi.monitoring.server import create_server
from multivac_rsi.monitoring.store import RunStore


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def iso(seconds):
    return f"1970-01-01T00:{seconds // 60:02d}:{seconds % 60:02d}Z"


@pytest.fixture
def stack(tmp_path):
    """A two-layer stack over a base run whose metric is minimized."""
    top = tmp_path / "stack"
    middle = top / "children/l001-a/run"
    base = middle / "children/l001-b/run"
    for run in (top, middle, base):
        put(run / "task_spec.json", {"task_id": "lut"})
    write_jsonl(top / "ledger.jsonl", [{"ts": 100.0, "charged": True, "tokens": 5}])
    write_jsonl(middle / "ledger.jsonl", [{"ts": 255.0, "charged": True, "tokens": 50}])
    write_jsonl(base / "ledger.jsonl", [{"ts": 110.0, "charged": True, "tokens": 100},
                                        {"ts": 290.0, "charged": True, "tokens": 300},
                                        {"ts": 410.0, "charged": True, "tokens": 1000}])
    put(base / "task_spec.json", {"task_id": "lut", "extra": {"run_intent": {"evaluation": {
        "baseline": {"metric": "mean_lut_ratio"},
        "metrics": [{"id": "mean_lut_ratio", "direction": "minimize"}, {"id": "feasible_rate", "direction": "maximize"}]}}}})
    write_jsonl(base / "gate_audit.jsonl", [
        {"ts": iso(200), "op": "eval.submit", "ok": True, "attempt_id": "a1"},
        {"ts": iso(300), "op": "eval.submit", "ok": True, "attempt_id": "a2"},
        {"ts": iso(400), "op": "eval.submit_attempt", "ok": True, "attempt_id": "a3"},  # solver tasks
        {"ts": iso(420), "op": "eval.submit", "ok": True, "attempt_id": "a4"},
        {"ts": iso(430), "op": "eval.submit", "ok": False, "attempt_id": "rejected"},
        {"ts": iso(440), "op": "eval.submit", "ok": True, "attempt_id": "a5"}])
    write_jsonl(base / "monitor_trajectory.jsonl", [
        {"ts": 130.0, "event": "reference_completed", "ok": True, "attempt_id": "ref",
         "metrics": {"mean_lut_ratio": 1.5, "feasible_rate": 1.0}},
        {"ts": 250.0, "event": "submit", "ok": True, "attempt_id": "a1", "aggregate": 1.2},
        {"ts": 350.0, "event": "submit", "ok": True, "attempt_id": "a2", "aggregate": 1.3},
        {"ts": 450.0, "event": "submit", "ok": True, "attempt_id": "a3", "aggregate": 1.1}])
    put(base / "heval/broker_state.json", {"selected_attempt_id": "a3", "history": [
        {"attempt_id": "a1", "rationale": "Anytime loop over ABC flows; keep the smallest verified BLIF. Dev 1.34",
         "changed_surface": "solver"},
        {"attempt_id": "a2", "rationale": "v5: deeper LUT opt", "changed_surface": "solver"},
        {"attempt_id": "a3", "rationale": "v6 = v4 + dchopt flow. Dev reruns agree", "changed_surface": "solver"},
        {"attempt_id": "a4", "rationale": "Retry of v6 with a larger pool", "changed_surface": "solver"}]})
    put(base / "heval/evaluation_runs/a4/backend_state.json", {"state": "failed"})
    write_jsonl(middle / "control/layer/activations.jsonl", [
        {"id": "a001", "round": 1, "decision": {"kind": "pass", "note": "Round 1 improved; no change."}, "closed_at": 260.0},
        {"id": "a002", "round": 2, "decision": {"kind": "commit", "version": "v001", "note": "v001: measure noise first."},
         "closed_at": 420.0},
        {"id": "a003", "round": 3, "state": "open"}])
    write_jsonl(top / "control/layer/activations.jsonl", [
        {"id": "a001", "round": 2, "decision": {"kind": "pass", "note": "", "auto": True}, "closed_at": 380.0}])
    return top, base


def test_steps_follow_the_declared_direction_and_carry_the_agents_own_words(stack):
    top, _ = stack
    chart = step_chart(top)
    assert (chart["status"], chart["base"], chart["metric"], chart["direction"]) == (
        "ok", "children/l001-a/run/children/l001-b/run", "mean_lut_ratio", "minimize")
    assert [(p["attempt_id"], p["score"], p["best"], p["improved"]) for p in chart["points"]] == [
        ("ref", 1.5, 1.5, None), ("a1", 1.2, 1.2, True), ("a2", 1.3, 1.2, False), ("a3", 1.1, 1.1, True)]
    assert [p["label"] for p in chart["points"]] == [
        None, "Anytime loop over ABC flows", "v5: deeper LUT opt", "v6 = v4 + dchopt flow"]
    assert chart["points"][1]["rationale"].endswith("Dev 1.34") and chart["points"][1]["changed_surface"] == "solver"
    assert [p["stack_tokens"] for p in chart["points"]] == [5, 105, 455, 455]
    assert chart["points"][-1]["selected"] and chart["selected_attempt"] == "a3"
    # Submitted but unscored: a failed evaluation and one still running; a refused submission is not one.
    assert [(p["attempt_id"], p["state"], p["label"]) for p in chart["pending"]] == [
        ("a4", "failed", "Retry of v6 with a larger pool"), ("a5", None, None)]
    assert [(a["layer"], a["round"], a["decision"], a["version"], a["auto"], a["stack_tokens"]) for a in chart["layers"]] == [
        (1, 1, "pass", None, False, 155), (2, 2, "pass", None, True, 455), (1, 2, "commit", "v001", False, 1455)]
    assert chart["layers"][-1]["note"] == "v001: measure noise first."
    assert chart["total_tokens"] == 1455


def test_configured_direction_overrides_the_task_spec_and_unknown_direction_draws_no_steps(stack):
    top, base = stack
    flipped = step_chart(top, metrics={"mean_lut_ratio": {"direction": "maximize"}})
    assert [p["improved"] for p in flipped["points"]] == [None, False, False, False]
    put(base / "task_spec.json", {"task_id": "lut"})
    unknown = step_chart(top)
    assert unknown["direction"] is None and unknown["metric"] is None  # no primary metric declared anywhere
    put(base / "heval/broker_state.json", {"last_result": {"primary_metric": "mean_lut_ratio"}})
    unranked = step_chart(top)
    assert unranked["direction"] is None
    assert all(p["improved"] is None and p["best"] is None for p in unranked["points"])


def test_headline_is_the_first_sentence_within_a_limit():
    assert headline("Add resub pass; fix PI/PO names. Dev 1.3") == "Add resub pass"
    assert headline("改用 dchopt 流程。开发集复测一致") == "改用 dchopt 流程"
    assert headline("  ") is None and headline(None) is None
    assert headline("x" * 300, limit=10) == "x" * 9 + "…"


def test_no_scores_and_independent_runs_are_reported_not_drawn(tmp_path):
    lone = tmp_path / "lone"
    write_jsonl(lone / "ledger.jsonl", [{"ts": 1.0, "charged": True, "tokens": 3}])
    assert step_chart(lone) == {"status": "no_scores", "base_runs": 0}
    for name in ("x", "y"):
        write_jsonl(lone / f"children/{name}/run/ledger.jsonl", [])
        write_jsonl(lone / f"children/{name}/run/monitor_trajectory.jsonl", [
            {"ts": 2.0, "event": "reference_completed", "ok": True, "attempt_id": "r", "metrics": {"m": 1}}])
    assert step_chart(lone)["status"] == "ambiguous"


def test_monitor_serves_the_stack_chart_from_any_layer(stack, tmp_path):
    top, base = stack
    store = RunStore([tmp_path], metrics={"mean_lut_ratio": {"unit": "score", "range": [0, 3]}})
    keys = {store.name(path): key for key, path in store.runs().items()}
    chart = store.steps(keys["stack/children/l001-a/run/children/l001-b/run"])
    assert (chart["root"], chart["unit"], chart["range"], chart["direction"]) == ("stack", "score", [0, 3], "minimize")
    assert store.steps(keys["stack"]) is chart  # one stack, one cached projection
    server = create_server(store, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/runs/{keys['stack/children/l001-a/run']}/steps") as response:
            served = json.load(response)
        assert served["status"] == "ok" and served["root"] == "stack" and len(served["points"]) == 4
    finally:
        server.shutdown()
        server.server_close()
        thread.join()



def test_a_control_reference_never_becomes_where_the_curve_starts(stack):
    """A run may measure a second reference -- a no-harness control arm -- beside the compared one.

    Both are ``reference_completed`` rows; only the evaluation's ``baseline.reference_id`` is
    where the best-so-far line starts, whichever finished first and whichever scored better.
    """
    top, base = stack
    spec = json.loads((base / "task_spec.json").read_text())
    spec["extra"]["run_intent"]["evaluation"]["baseline"]["reference_id"] = "gen0"
    put(base / "task_spec.json", spec)
    rows = [json.loads(line) for line in (base / "monitor_trajectory.jsonl").read_text().splitlines()]
    rows[0]["reference_id"] = "gen0"
    control = {"ts": 120.0, "event": "reference_completed", "ok": True, "attempt_id": "ref-control",
               "reference_id": "no_harness", "metrics": {"mean_lut_ratio": 1.0, "feasible_rate": 1.0}}
    write_jsonl(base / "monitor_trajectory.jsonl", [control] + rows)
    chart = step_chart(top)
    assert [(p["attempt_id"], p["kind"], p["best"], p["improved"]) for p in chart["points"]] == [
        ("ref", "reference", 1.5, None), ("a1", "candidate", 1.2, True),
        ("a2", "candidate", 1.2, False), ("a3", "candidate", 1.1, True)]
