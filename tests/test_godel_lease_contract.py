"""Exercise the real solver actor and private RPC separation on POSIX."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from multivac_rsi.tool_rpc import FileToolRpcHost
from multivac_rsi_evals_solvers.godel_lease import provider_model_call
from multivac_rsi.evaluation_backend import EvaluationExecutionError


def test_solver_actor_receives_prompts_only_and_uses_rpc(tmp_path):
    if os.name != "posix":
        pytest.skip("file model RPC requires POSIX descriptors")
    solver = tmp_path / "solver.py"
    solver.write_text("def solve(task, model_call): return model_call(task)\n")
    inputs = tmp_path / "prompts.json"
    inputs.write_text(json.dumps([{"index": 0, "prompt": "public synthetic prompt"}]))
    calls = []
    def complete(params):
        calls.append(params)
        assert set(params) == {"index", "prompt"}
        assert "gold" not in params
        return "A"
    rpc = FileToolRpcHost(tmp_path / "queue", tmp_path / "private", {"model.complete": complete}, max_calls=1)
    stop = threading.Event()
    thread = threading.Thread(target=rpc.serve, args=(stop,), daemon=True)
    thread.start()
    try:
        program = Path(__file__).parents[1] / "plugins/multivac-rsi-evals-solvers/src/multivac_rsi_evals_solvers/godel_solver_worker.py"
        output = tmp_path / "predictions.jsonl"
        run = subprocess.run([sys.executable, "-I", str(program), "--solver", str(solver),
            "--inputs", str(inputs), "--queue", str(tmp_path / "queue"), "--output", str(output),
            "--runtime-src", str(Path(__file__).parents[1] / "src")],
            capture_output=True, text=True, timeout=15)
        assert run.returncode == 0, run.stderr
        row = json.loads(output.read_text())
        assert row == {"index": 0, "answer": "A", "solver_sha256": hashlib.sha256(solver.read_bytes()).hexdigest()}
        assert calls == [{"index": 0, "prompt": "public synthetic prompt"}]
    finally:
        stop.set()
        thread.join()
        rpc.close()


def test_provider_refusal_causes_one_request_without_retry_or_model_switch(monkeypatch):
    import urllib.request
    calls = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps({"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}).encode()
    def urlopen(request, *, timeout):
        calls.append(json.loads(request.data))
        assert timeout == 7200
        return Response()
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(EvaluationExecutionError, match="refused"):
        provider_model_call({"model": "gemini-3.8-flash", "base_url": "http://localhost/v1",
            "temperature": 0.0, "max_tokens": 512, "timeout_s": 7200}, "test-secret", "prompt")
    assert len(calls) == 1 and calls[0]["model"] == "gemini-3.8-flash"


def test_remote_disconnect_is_transport_failure_without_repeating_uncertain_call(monkeypatch):
    import http.client
    import urllib.request
    calls=[]
    def disconnected(*args,**kwargs):
        calls.append(True)
        raise http.client.RemoteDisconnected('private provider diagnostic')
    monkeypatch.setattr(urllib.request,'urlopen',disconnected)
    with pytest.raises(EvaluationExecutionError,match='transport failure') as caught:
        provider_model_call({'model':'configured-model','base_url':'http://localhost/v1',
            'temperature':1,'max_tokens':65536,'timeout_s':7200},'test-key','synthetic prompt')
    assert len(calls)==1 and caught.value.failure.kind=='provider'
    assert caught.value.failure.retryable is False
    assert 'private provider diagnostic' not in str(caught.value)


def test_concurrent_solver_rows_overlap_and_keep_prediction_order(tmp_path):
    if os.name != "posix":
        pytest.skip("file model RPC requires POSIX descriptors")
    import time
    solver = tmp_path / "solver.py"
    solver.write_text("def solve(task, model_call): return model_call(task)\n")
    inputs = tmp_path / "prompts.json"
    inputs.write_text(json.dumps([{"index": i, "prompt": f"prompt-{i}"} for i in range(5)]))
    overlap = threading.Barrier(3, timeout=10)
    lock, calls = threading.Lock(), []
    def complete(params):
        with lock:
            calls.append(params["index"])
            first = len(calls) <= 3
        if first:
            overlap.wait()  # Three rows must be in flight together.
        if params["index"] == 0:
            time.sleep(0.5)  # Row 0 finishes last; output must still start with it.
        return "answer-" + str(params["index"])
    rpc = FileToolRpcHost(tmp_path / "queue", tmp_path / "private", {"model.complete": complete},
                          max_calls=5, max_concurrent=3)
    stop = threading.Event()
    thread = threading.Thread(target=rpc.serve, args=(stop,), daemon=True)
    thread.start()
    try:
        program = Path(__file__).parents[1] / "plugins/multivac-rsi-evals-solvers/src/multivac_rsi_evals_solvers/godel_solver_worker.py"
        output = tmp_path / "predictions.jsonl"
        run = subprocess.run([sys.executable, "-I", str(program), "--solver", str(solver), "--inputs", str(inputs),
            "--queue", str(tmp_path / "queue"), "--output", str(output), "--concurrency", "3",
            "--runtime-src", str(Path(__file__).parents[1] / "src")],
            capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stderr
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        assert [row["index"] for row in rows] == list(range(5))
        assert [row["answer"] for row in rows] == [f"answer-{i}" for i in range(5)]
        assert sorted(calls) == list(range(5))
    finally:
        stop.set()
        thread.join()
        rpc.close()


def test_a_failed_concurrent_row_fails_the_worker(tmp_path):
    if os.name != "posix":
        pytest.skip("file model RPC requires POSIX descriptors")
    solver = tmp_path / "solver.py"
    solver.write_text("def solve(task, model_call): return model_call(task)\n")
    inputs = tmp_path / "prompts.json"
    inputs.write_text(json.dumps([{"index": i, "prompt": f"prompt-{i}"} for i in range(4)]))
    def complete(params):
        if params["index"] == 2:
            raise RuntimeError("provider failure")
        return "A"
    rpc = FileToolRpcHost(tmp_path / "queue", tmp_path / "private", {"model.complete": complete},
                          max_calls=4, max_concurrent=2)
    stop = threading.Event()
    thread = threading.Thread(target=rpc.serve, args=(stop,), daemon=True)
    thread.start()
    try:
        program = Path(__file__).parents[1] / "plugins/multivac-rsi-evals-solvers/src/multivac_rsi_evals_solvers/godel_solver_worker.py"
        output = tmp_path / "predictions.jsonl"
        run = subprocess.run([sys.executable, "-I", str(program), "--solver", str(solver), "--inputs", str(inputs),
            "--queue", str(tmp_path / "queue"), "--output", str(output), "--concurrency", "2",
            "--runtime-src", str(Path(__file__).parents[1] / "src")],
            capture_output=True, text=True, timeout=60)
        assert run.returncode != 0
        assert [json.loads(line)["index"] for line in output.read_text().splitlines()] == [0, 1][:len(output.read_text().splitlines())]
    finally:
        stop.set()
        thread.join()
        rpc.close()
