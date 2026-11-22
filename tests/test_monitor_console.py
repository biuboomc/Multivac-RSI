"""Monitor is an observer: append-only inputs, real HTTP, honest missing data."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tarfile
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from multivac_rsi.monitoring.runtime import RuntimeObserver
from multivac_rsi.monitoring.server import create_server
from multivac_rsi.monitoring.store import RunStore
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, TraceSource, export_native_trace, validate_native_trace


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def observed(tmp_path):
    run = tmp_path / "custom-research"
    put(run / "task_spec.json", {"task_id": "user-task", "extra": {"parent_run_id": "parent"}})
    journal = run / "monitor_trajectory.jsonl"
    journal.write_text(json.dumps({"event": "agent_session_end", "ok": True, "ts": "2026-10-16T01:00:00Z"}) + "\n", encoding="utf-8")
    put(run / "heval/broker_state.json", {"history": [{"attempt_id": "a1"}, {"attempt_id": "a2"}, {"attempt_id": "a3"}],
        "references": {"initial": {"attempt_id": "ref"}}, "selected_attempt_id": "a3"})
    def receipt(aid, metrics, split="dev", fingerprint="fixed-protocol"):
        put(run / f"heval/evaluation_runs/{aid}/receipt.json", {"adapter": "custom",
            "evaluator_fingerprint": fingerprint, "model_fingerprint": "model-" + aid,
            "metrics": metrics, "metadata": {"split": split, "samples": 20}})
    receipt("ref", {"accuracy": .5, "error_rate": .5})
    receipt("a1", {"accuracy": 0, "error_rate": 1})
    receipt("a3", {"accuracy": .7, "error_rate": .3})
    receipt("other", {"accuracy": .9}, split="test")
    receipt("changed", {"accuracy": .8}, fingerprint="other-protocol")
    store = RunStore([tmp_path], metrics={"accuracy": {"direction": "maximize", "unit": "percent"}})
    return store, run, next(iter(store.runs()))


def test_missing_heartbeat_is_not_a_running_or_successful_run(observed):
    store, run, key = observed
    summary = store.summary(key)
    assert summary["status"] == "unknown"  # Agent ending is not final protocol completion.
    assert summary["parent_run_id"] == "parent"
    assert summary["completed_attempts"] == 3
    assert summary["selected_attempt"] == "a3"
    put(run / "control/monitor_runtime.json", {"phase": "finalizing", "pid": 123,
        "observed_at": datetime.now(timezone.utc).isoformat(), "resources": []})
    assert store.summary(key)["status"] == "running"
    put(run / "control/monitor_runtime.json", {"phase": "running", "observed_at": "2000-01-01T00:00:00Z"})
    assert store.summary(key)["status"] == "unknown"
    put(run / "control/monitor_result.json", {"ok": False})
    assert store.summary(key)["status"] == "failed"


def test_recent_action_does_not_claim_process_heartbeat(observed):
    store, run, key = observed
    (run / 'monitor_trajectory.jsonl').write_text(json.dumps({'event': 'eval.wait',
        'ts': datetime.now(timezone.utc).isoformat()}) + '\n')
    summary = store.summary(key)
    assert summary['status'] == 'active'
    assert summary['heartbeat_age_s'] is None
    assert summary['activity_age_s'] < 5


def test_scores_keep_zero_gaps_baseline_and_protocol_separation(observed):
    store, run, key = observed
    sets = store.summary(key)["score_series"]
    research = next(s for s in sets if s["metric"] == "accuracy" and s["split"] == "dev" and s["evaluator"] == "fixed-protocol")
    assert [p["round"] for p in research["points"]] == [0, 1, 3]
    assert [p["value"] for p in research["points"]] == [.5, 0, .7]
    assert research["points"][-1]["selected"]
    assert len([s for s in sets if s["metric"] == "accuracy"]) == 3
    assert research["direction"] == "maximize"
    assert all(p["samples"] == 20 and p["source"] and len(p["receipt_sha256"]) == 64 for p in research["points"])


def test_configured_scalar_summary_uses_matching_candidate_receipt(observed):
    store, run, key = observed
    put(run/'heval/broker_state.json', {'history':[{'attempt_id':'a1','payload_sha256':'frozen-source'}],
        'selected_attempt_id':'a1'})
    put(run/'custom_final/selected/receipt.json', {'adapter':'custom', 'evaluator_fingerprint':'formal-protocol',
        'model_fingerprint':'frozen-source', 'metrics':{'reward':.6}, 'metadata':{'phase':'formal'}})
    put(run/'custom_final/summary.json', {'ok':True, 'attempt_id':'a1', 'candidate_sha256':'frozen-source',
        'baseline_score':.5, 'score':.6, 'samples':40})
    configured = RunStore([run.parent], layout={'receipts':['custom_final/selected/receipt.json']},
        metrics={'reward':{'split':'final40'}}, score_views=[{'pattern':'custom_final/summary.json',
        'metric':'reward','evaluator_source':'custom_final/selected/receipt.json','phase':'formal'}])
    series = configured.summary(key)['score_series']
    assert len(series) == 1
    assert [p['value'] for p in series[0]['points']] == [.5,.6]
    assert series[0]['points'][-1]['attempt_id'] == 'a1'
    put(run/'custom_final/summary.json', {'ok':True, 'attempt_id':'a1','candidate_sha256':'other',
        'baseline_score':.5, 'score':.6})
    assert len(configured.summary(key)['score_series'][0]['points']) == 1


def test_live_cursor_waits_for_whole_record_and_does_not_split_unicode(observed):
    store, run, key = observed
    path = run / "gate_audit.jsonl"
    first = json.dumps({"message": "before\u2028after"}, ensure_ascii=False).encode() + b"\n"
    path.write_bytes(first + b'{"event":')
    page = store.lines(run, path)
    assert page["rows"][0]["record"]["message"] == "before\u2028after"
    assert page["next"] == len(first)
    with path.open("ab") as stream:
        stream.write(b'"done"}\n')
    assert store.lines(run, path, after=page["next"])["rows"][0]["record"] == {"event": "done"}
    with pytest.raises(ValueError):
        store.lines(run, path, after=2)


def test_tail_returns_latest_events_not_first_page(observed):
    store, run, _ = observed
    path = run / "gate_audit.jsonl"
    path.write_bytes(b"".join(json.dumps({"sequence": i}).encode() + b"\n" for i in range(1000)))
    assert store.recent(run, path, limit=2)[-1]["record"]["sequence"] == 999


def test_http_is_read_only_and_no_arbitrary_path_or_config_access(observed):
    store, run, key = observed
    put(run / "control/run_config.json", {"secret_marker": "not-a-public-source"})
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in run.rglob("*") if p.is_file()}
    server = create_server(store, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/runs") as response:
            data = json.load(response)
        assert data["runs"][0]["name"] == run.name
        for path in ("/control/run_config.json", "/api/runs/../../etc", f"/api/runs/{key}/sources/arbitrary"):
            with pytest.raises(HTTPError):
                urlopen(base + path)
        with pytest.raises(HTTPError) as cross:
            urlopen(Request(base + "/api/runs", headers={"Sec-Fetch-Site": "cross-site"}))
        assert cross.value.code == 403
        with pytest.raises(HTTPError):
            urlopen(Request(base + "/api/runs", method="POST"))
        assert all(p.stat().st_mtime_ns == stamp and p.read_bytes() == blob for p,(stamp,blob) in before.items())
    finally:
        server.shutdown(); server.server_close(); thread.join()


def test_observer_reports_final_protocol_not_only_agent_completion(tmp_path):
    host = SimpleNamespace(run_dir=tmp_path, monitor_resources=lambda: [{"state": "queued", "gpu_utilization": None}])
    observer = RuntimeObserver(host, interval_s=.02).start()
    assert json.loads(observer.path.read_text())["resources"][0]["gpu_utilization"] is None
    observer.close(report={"ok": True, "stop": "attempts", "task_finalization": {"ok": True}})
    assert json.loads(observer.path.read_text())["phase"] == "finished"
    assert json.loads((tmp_path / "control/monitor_result.json").read_text())["ok"] is True
    assert not observer._thread.is_alive()


def test_original_trace_preserves_record_bytes_and_ui_labels_sanitized_history(tmp_path):
    root = tmp_path / "run"; root.mkdir()
    put(root / "task_spec.json", {"task_id": "custom"})
    original = b'  {"type":"tool/result", "message":"full result", "value": [1, 2]}\n'
    source = root / "original.jsonl"; source.write_bytes(original)
    harness = SimpleNamespace(capabilities=lambda: SimpleNamespace(name="custom", native_trace_export=True),
        trace_sources=lambda session: [TraceSource(root, "original.jsonl", "native/session.jsonl")])
    archive = root / "agent_process/native_trace/session_evidence.tar.gz"
    spec = AgentEvidenceSpec(native_trace="required")
    export_native_trace(harness, session_id="one", destination=archive, spec=spec)
    verified = validate_native_trace(archive, engine="custom", session_id="one", max_bytes=spec.max_bytes)
    assert verified["ok"]
    with tarfile.open(archive) as tar:
        assert tar.extractfile("native/session.jsonl").read() == original
    store = RunStore([tmp_path]); key = next(iter(store.runs()))
    native = next(s for s in store.sources(key) if s["kind"] == "archives")
    assert store.archive(key, native["id"])["content"] == "original"
    assert store.archive(key, native["id"], member="native/session.jsonl")["rows"][0]["record"]["message"] == "full result"


def test_original_capture_redacts_known_credential_and_records_it(tmp_path):
    (tmp_path / "source.jsonl").write_text('{"type":"tool/result","text":"known-test-credential"}\n')
    harness = SimpleNamespace(capabilities=lambda: SimpleNamespace(name="custom", native_trace_export=True),
        trace_sources=lambda session: [TraceSource(tmp_path, "source.jsonl", "native.jsonl")])
    target = tmp_path / "evidence.tar.gz"
    receipt = export_native_trace(harness, session_id="s", destination=target, spec=AgentEvidenceSpec(), secrets=("known-test-credential",))
    assert receipt["redacted_credentials"] == 1
    with tarfile.open(target) as tar:
        members = {member.name: tar.extractfile(member).read() for member in tar.getmembers()}
    assert not any(b"known-test-credential" in data for data in members.values())
    assert [item["redacted_credentials"] for item in json.loads(members["manifest.json"])["files"]] == [1]


def test_links_cannot_escape_monitor_sources(observed, tmp_path):
    store, run, key = observed
    outside = tmp_path / "outside.jsonl"; outside.write_text('{"hidden":true}\n')
    target = run / "gate_audit.jsonl"
    try:
        target.symlink_to(outside)
    except OSError:
        pytest.skip("symlink privilege unavailable")
    assert not any(s["path"] == "gate_audit.jsonl" for s in store.sources(key))
    with pytest.raises(ValueError):
        store.lines(run, target)


def test_equal_size_rewrite_within_timestamp_granularity_is_not_stale(tmp_path):
    import os
    run = tmp_path / 'run'; run.mkdir()
    (run / 'task_spec.json').write_text('{}')
    path = run / 'control' / 'monitor_result.json'; path.parent.mkdir()
    store = RunStore([tmp_path])
    path.write_text(json.dumps({'stop': 'attempts'}))
    stamp = path.stat().st_mtime_ns
    assert store.read_json(run, path) == ({'stop': 'attempts'}, None)
    # Coarse filesystem clock: the rewrite keeps mtime, size and inode.
    with path.open('r+') as stream:
        stream.write(json.dumps({'stop': 'wall_sec'}))
    os.utime(path, ns=(stamp, stamp))
    assert store.read_json(run, path) == ({'stop': 'wall_sec'}, None)


def test_child_runs_of_a_multilayer_run_are_listed_under_their_parent(tmp_path):
    top = tmp_path / "multilayer-l2"
    child = top / "children/s001-abcdef/run"
    grandchild = child / "children/s001-123456/run"
    for run, task in ((top, "rsi-child-harness"), (child, "rsi-child-harness"), (grandchild, "rsibench-gpqa-diamond")):
        put(run / "task_spec.json", {"task_id": task})
        (run / "monitor_trajectory.jsonl").write_text("", encoding="utf-8")
    put(top / "children/e002-zzzzzz/child.json", {"state": "starting"})  # not a run yet
    linked = top / "children/s003-linked"
    linked.mkdir()
    (linked / "run").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    store = RunStore([tmp_path])
    names = {store.name(path): key for key, path in store.runs().items()}
    assert set(names) == {"multilayer-l2", "multilayer-l2/children/s001-abcdef/run",
                          "multilayer-l2/children/s001-abcdef/run/children/s001-123456/run"}
    rows = {name: store.summary(key) for name, key in names.items()}
    assert rows["multilayer-l2"]["parent_run_id"] is None
    assert (rows["multilayer-l2/children/s001-abcdef/run"]["parent_run_id"],
            rows["multilayer-l2/children/s001-abcdef/run"]["layer"]) == ("multilayer-l2", 1)
    deepest = rows["multilayer-l2/children/s001-abcdef/run/children/s001-123456/run"]
    assert deepest["parent_run_id"] == "multilayer-l2/children/s001-abcdef/run" and deepest["layer"] == 2
    assert deepest["task"] == "rsibench-gpqa-diamond"


def test_a_blank_split_is_not_one_the_series_can_be_compared_on(observed):
    """An evaluation that declares no split must not read as comparable.

    eval_config emits an empty split for a target that declares none and for
    every multi-target group, which has no single split to name. The store
    decides comparability from the split and already has a value for "I do not
    know"; it just did not recognise the empty string as that one.
    """
    store, run, key = observed
    put(run / "heval/evaluation_runs/blank/receipt.json", {"adapter": "custom",
        "evaluator_fingerprint": "fixed-protocol", "model_fingerprint": "model-blank",
        "metrics": {"error_rate": .4}, "metadata": {"split": "", "samples": 20}})
    sets = store.summary(key)["score_series"]
    assert not [s for s in sets if s["split"] == ""]
    blank = [s for s in sets if s["metric"] == "error_rate" and s["split"] == "unspecified"]
    assert len(blank) == 1
    assert blank[0]["comparable"] is False
    named = [s for s in sets if s["metric"] == "error_rate" and s["split"] == "dev"]
    assert named and named[0]["comparable"] is True


def test_every_split_the_example_monitor_config_names_is_one_a_target_declares():
    """A split is a named subset of a suite, not an evaluation profile's id.

    The config had `formal413` -- the ai4ai formal target's **id** -- where its
    split `hidden413` belongs, while the row above it used the sibling target's
    split correctly. Since the store falls back to this table when a receipt
    carries no split, the two paths labelled one measurement two ways.
    """
    examples = Path(__file__).parents[1] / "examples"
    declared = {target["split"]
                for path in sorted((examples / "task_packages").glob("*/evaluation.json"))
                for target in json.loads(path.read_text(encoding="utf-8")).get("targets", [])
                if target.get("split")}
    config = json.loads((examples / "monitor_config.json").read_text(encoding="utf-8"))
    named = {view["split"] for view in config.get("score_views", []) if view.get("split")}
    named |= {metric["split"] for metric in (config.get("metrics") or {}).values()
              if isinstance(metric, dict) and metric.get("split")}
    assert named, "the example config names no split, so this guards nothing"
    assert named <= declared, sorted(named - declared)



def test_the_console_compares_with_the_configured_baseline_not_a_control_arm(observed):
    """A second bound reference (a no-harness control arm) is a measured baseline, never the compared one."""
    store, run, key = observed
    put(run / "task_spec.json", {"task_id": "user-task", "extra": {"parent_run_id": "parent",
        "run_intent": {"evaluation": {"baseline": {"reference_id": "initial"}}}}})
    put(run / "heval/broker_state.json", {"history": [{"attempt_id": "a1"}, {"attempt_id": "a2"}, {"attempt_id": "a3"}],
        "references": {"initial": {"attempt_id": "ref"}, "no_harness": {"attempt_id": "ref-control"}},
        "selected_attempt_id": "a3"})
    put(run / "heval/evaluation_runs/ref-control/receipt.json", {"adapter": "custom",
        "evaluator_fingerprint": "fixed-protocol", "model_fingerprint": "model-ref-control",
        "metrics": {"accuracy": .9}, "metadata": {"split": "dev", "samples": 20, "purpose": "reference",
                                                   "reference_id": "no_harness"}})
    research = next(s for s in store.summary(key)["score_series"]
                    if s["metric"] == "accuracy" and s["split"] == "dev" and s["evaluator"] == "fixed-protocol")
    marks = {p["attempt_id"]: (p["baseline"], p["reference_id"], p["comparison"]) for p in research["points"]}
    assert marks == {"ref": (True, "initial", True), "ref-control": (True, "no_harness", False),
                     "a1": (False, None, False), "a3": (False, None, False)}
