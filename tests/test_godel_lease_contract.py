"""Exercise the real solver actor and private RPC separation on POSIX."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from rsiplat.tool_rpc import FileToolRpcHost
from rsiplat.score_backends.godel_lease import provider_model_call
from rsiplat.evaluation_backend import EvaluationExecutionError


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
        program = Path(__file__).parents[1] / "src/rsiplat/score_backends/godel_solver_worker.py"
        output = tmp_path / "predictions.jsonl"
        run = subprocess.run([sys.executable, "-I", str(program), "--solver", str(solver),
            "--inputs", str(inputs), "--queue", str(tmp_path / "queue"), "--output", str(output)],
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
