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


def test_godel_solver_worker_contains_no_brainpp_references():
    worker = Path(__file__).parents[1] / "plugins/multivac-rsi-evals-solvers/src/multivac_rsi_evals_solvers/godel_solver_worker.py"
    assert "BRAINPP_" not in worker.read_text(encoding="utf-8")


def _install_fake_proc_boundary(monkeypatch, tmp_path):
    import multivac_rsi_evals_solvers.godel_solver_worker as worker

    status_file = tmp_path / "status"
    status_file.write_text("CapEff:	0000000000000000\nCapPrm:	0000000000000000\n"
                           "CapInh:	0000000000000000\nCapAmb:	0000000000000000\n"
                           "NoNewPrivs:	1\n", encoding="utf-8")
    net_dev = tmp_path / "net_dev"
    net_dev.write_text("Inter-|   Receive\n face |bytes\n    lo: 0\n", encoding="utf-8")
    route = tmp_path / "route"
    route.write_text("Iface\tDestination\n", encoding="utf-8")

    orig_path = worker.Path
    class FakePath(type(Path())):
        def __new__(cls, *args, **kwargs):
            target = str(args[0]) if args else ""
            if target == "/proc/self/status":
                return orig_path(status_file)
            if target == "/proc/self/net/dev":
                return orig_path(net_dev)
            if target == "/proc/self/net/route":
                return orig_path(route)
            return super().__new__(cls, *args, **kwargs)

        def open(self, mode="r", *args, **kwargs):
            if str(self) == worker.__file__ and "a" in mode:
                raise PermissionError("read-only protected worker")
            return super().open(mode, *args, **kwargs)

    monkeypatch.setattr(worker, "Path", FakePath)
    monkeypatch.setattr(worker.os, "readlink", lambda p: "net:[4026531992]")
    return worker


@pytest.mark.parametrize("secret_name", ["RSI_LLM_API_KEY", "OPENAI_API_KEY", "RSI_SOLVER_KEY", "RSI_DRIVER_KEY", "SSH_AUTH_SOCK"])
def test_require_offline_boundary_blocks_generic_secrets(monkeypatch, tmp_path, secret_name):
    worker = _install_fake_proc_boundary(monkeypatch, tmp_path)
    for name in ("RSI_SOLVER_KEY", "RSI_DRIVER_KEY", "RSI_LLM_API_KEY", "OPENAI_API_KEY", "SSH_AUTH_SOCK"):
        monkeypatch.delenv(name, raising=False)
    snap = worker.require_offline_boundary()
    assert snap["credentials_absent"] is True

    monkeypatch.setenv(secret_name, "test-secret-value")
    with pytest.raises(RuntimeError, match="boundary is incomplete"):
        worker.require_offline_boundary()


def test_require_offline_boundary_blocks_cli_forbidden_env_and_rejects_invalid(monkeypatch, tmp_path):
    worker = _install_fake_proc_boundary(monkeypatch, tmp_path)
    for name in ("RSI_SOLVER_KEY", "RSI_DRIVER_KEY", "RSI_LLM_API_KEY", "OPENAI_API_KEY", "SSH_AUTH_SOCK", "CUSTOM_DEPLOY_SECRET"):
        monkeypatch.delenv(name, raising=False)

    # Absent -> passes
    assert worker.require_offline_boundary(extra_forbidden_envs=("CUSTOM_DEPLOY_SECRET",))["credentials_absent"] is True

    # Set -> blocked via extra_forbidden_envs
    monkeypatch.setenv("CUSTOM_DEPLOY_SECRET", "deploy-token")
    with pytest.raises(RuntimeError, match="boundary is incomplete"):
        worker.require_offline_boundary(extra_forbidden_envs=("CUSTOM_DEPLOY_SECRET",))

    # CLI --require-boundary --forbidden-env CUSTOM_DEPLOY_SECRET also blocks
    solver = tmp_path / "solver.py"
    solver.write_text("def solve(task, model_call): return \"ok\"\n", encoding="utf-8")
    inputs = tmp_path / "prompts.json"
    inputs.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        worker.__file__,
        "--solver", str(solver),
        "--inputs", str(inputs),
        "--queue", str(tmp_path / "queue"),
        "--output", str(tmp_path / "out.jsonl"),
        "--require-boundary",
        "--forbidden-env", "CUSTOM_DEPLOY_SECRET",
    ])
    with pytest.raises(RuntimeError, match="boundary is incomplete"):
        worker.main()

    # Invalid env names fail closed both in Python API and in CLI subprocess
    for bad in ("", "1BAD", "FOO=BAR", "FOO-BAR", "FOO BAR"):
        with pytest.raises(ValueError):
            worker.require_offline_boundary(extra_forbidden_envs=(bad,))
        proc = subprocess.run(
            [sys.executable, "-I", worker.__file__,
             "--solver", str(solver), "--inputs", str(inputs),
             "--queue", str(tmp_path / "queue"), "--output", str(tmp_path / "out.jsonl"),
             "--require-boundary", "--forbidden-env", bad],
            capture_output=True, text=True, timeout=15,
        )
        assert proc.returncode != 0


def test_credential_env_names_propagates_rjob_to_gateway_client_and_godel_lease(tmp_path):
    from multivac_rsi.artifacts import ArtifactStore
    from multivac_rsi.budget import Budget, Ledger
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    from multivac_rsi.compute.client import ComputeClient
    from multivac_rsi.compute.gateway import PolicyGateway
    from multivac_rsi.compute.lease import Requester
    from conftest import make_task
    from multivac_rsi_evals_solvers.godel_lease import _forbidden_env_args
    from rjob_site import rjob_site
    from test_rjob_rlaunch import FakeTransport

    backend = RjobRlaunchBackend(**rjob_site(transport=FakeTransport()))
    names = backend.credential_env_names()
    assert "BRAINPP_ACCESS_KEY_ID" in names
    assert "BRAINPP_SECRET_ACCESS_KEY" in names

    task = make_task(strict=False, train_gpu=0)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    gw = PolicyGateway(task, backend, Budget(task.budget, ledger), ArtifactStore(tmp_path / "art"),
                       scratch_dir=tmp_path / "scratch")
    assert gw.credential_env_names() == names

    client = ComputeClient(gw, Requester.HOST)
    assert client.credential_env_names() == names

    args = _forbidden_env_args(client)
    assert args == [item for name in names for item in ("--forbidden-env", name)]

    # Backend without credential_env_names -> ()
    class BareBackend:
        def capabilities(self): return backend.capabilities()
    gw_bare = PolicyGateway(task, BareBackend(), Budget(task.budget, ledger), ArtifactStore(tmp_path / "art2"),
                            scratch_dir=tmp_path / "scratch2")
    assert gw_bare.credential_env_names() == ()
    assert ComputeClient(gw_bare, Requester.HOST).credential_env_names() == ()

    # Backend returning malformed env name -> fail closed
    class BadBackend:
        def capabilities(self): return backend.capabilities()
        def credential_env_names(self): return ("GOOD_NAME", "BAD=NAME")
    gw_bad = PolicyGateway(task, BadBackend(), Budget(task.budget, ledger), ArtifactStore(tmp_path / "art3"),
                           scratch_dir=tmp_path / "scratch3")
    with pytest.raises(ValueError):
        gw_bad.credential_env_names()
