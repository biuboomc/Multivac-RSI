"""Attempt and token curves come from a run's own records, a layer stack's tokens included."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def curves_module():
    spec = importlib.util.spec_from_file_location("attempt_curves", ROOT / "scripts/attempt_curves.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_curves_join_scores_with_the_tokens_spent_before_each_submission(tmp_path):
    top = tmp_path / "stack"
    base = top / "children/l001-a/run/children/l001-b/run"
    write_jsonl(top / "ledger.jsonl", [{"ts": 100.0, "kind": "llm", "charged": True, "tokens": 5, "gpu_s": 0}])
    write_jsonl(top / "children/l001-a/run/ledger.jsonl", [
        {"ts": 150.0, "kind": "llm", "charged": True, "tokens": 40, "gpu_s": 0},
        {"ts": 400.0, "kind": "llm", "charged": True, "tokens": 1000, "gpu_s": 0}])
    write_jsonl(base / "ledger.jsonl", [
        {"ts": 110.0, "kind": "llm", "charged": True, "tokens": 100, "gpu_s": 0},
        {"ts": 120.0, "kind": "llm_request", "charged": False, "tokens": 0, "gpu_s": 0},
        {"ts": 190.0, "kind": "lease", "charged": True, "tokens": 0, "gpu_s": 30.0},
        {"ts": 290.0, "kind": "llm", "charged": True, "tokens": 300, "gpu_s": 0}])
    write_jsonl(base / "gate_audit.jsonl", [
        {"ts": "1970-01-01T00:03:20Z", "op": "train.evaluate", "ok": True, "attempt_id": "eval-r1"},
        {"ts": "1970-01-01T00:05:00Z", "op": "train.evaluate", "ok": True, "attempt_id": "eval-r2"}])
    write_jsonl(base / "monitor_trajectory.jsonl", [
        {"ts": 130.0, "event": "reference_completed", "ok": True, "attempt_id": "ref-1",
         "metrics": {"accuracy": 0.3, "errored_trial_rate": 0.0}},
        {"ts": 250.0, "event": "submit", "ok": True, "attempt_id": "eval-r1", "aggregate": 0.2},
        {"ts": 450.0, "event": "submit", "ok": True, "attempt_id": "eval-r2", "aggregate": 0.5}])
    (base / "heval").mkdir()
    (base / "heval/broker_state.json").write_text(json.dumps(
        {"last_result": {"primary_metric": "accuracy"}, "selected_attempt_id": "eval-r2"}))
    (base / "workspace/children/l001-x").mkdir(parents=True)  # not a run of the stack
    write_jsonl(base / "workspace/children/l001-x/ledger.jsonl", [{"ts": 1.0, "charged": True, "tokens": 9}])
    rows = curves_module().curves(top)
    assert [(r["kind"], r["index"], r["score"], r["base_tokens"], r["stack_tokens"], r["stack_gpu_s"], r["selected"])
            for r in rows] == [("reference", 0, 0.3, 0, 5, 0.0, False),
                               ("candidate", 1, 0.2, 100, 145, 30.0, False),
                               ("candidate", 2, 0.5, 400, 445, 30.0, True)]
    assert rows[1]["submitted_at"] == "1970-01-01T00:03:20Z" and rows[2]["hours"] == round(200 / 3600, 3)
