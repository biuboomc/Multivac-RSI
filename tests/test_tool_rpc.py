"""Worker-visible files cannot redirect reads into Host-private files."""
import json
import os
from pathlib import Path
import threading

import pytest

from multivac_rsi.tool_rpc import FileToolRpcClient, FileToolRpcHost, ToolRpcError, ToolRpcObservationTimeout


pytestmark = pytest.mark.skipif(os.name != "posix", reason="directory-descriptor transport is POSIX only")


def test_client_host_roundtrip(tmp_path):
    queue, audit = tmp_path / "queue", tmp_path / "private"
    host = FileToolRpcHost(queue, audit, {"infer": lambda p: {"answer": p["prompt"]}}, max_calls=2)
    client = FileToolRpcClient(queue, poll_s=.001)
    stop = threading.Event()
    thread = threading.Thread(target=host.serve, args=(stop,), kwargs={"poll_s": .001})
    thread.start()
    try:
        assert client.call("infer", {"prompt": "hello"}, timeout_s=3) == {"answer": "hello"}
        with pytest.raises(ToolRpcError, match="rejected"):
            client.call("arbitrary-host-command", {}, timeout_s=3)
    finally:
        stop.set(); thread.join(); client.close(); host.close()
    assert len(list((audit / "requests").glob("*.json"))) == 2
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in (audit / "requests").glob("*.json"))


@pytest.mark.parametrize("attack", ["symlink", "hardlink", "fifo", "identity"])
def test_bad_request_cannot_read_host_private_content(tmp_path, attack):
    queue, audit = tmp_path / "queue", tmp_path / "private"
    calls = []
    host = FileToolRpcHost(queue, audit, {"infer": lambda p: calls.append(p)}, max_calls=2)
    name = "a" * 32 + ".json"
    secret = tmp_path / "host-secret.json"
    payload = {"version": 1, "id": name[:-5], "method": "infer", "params": {"secret": "HOST_PRIVATE"}}
    secret.write_text(json.dumps(payload))
    request = queue / "requests" / name
    if attack == "symlink": request.symlink_to(secret)
    elif attack == "hardlink": os.link(secret, request)
    elif attack == "fifo": os.mkfifo(request)
    else:
        payload["id"] = "b" * 32
        request.write_text(json.dumps(payload))
    host.poll(); host.close()
    assert calls == []
    assert "HOST_PRIVATE" not in (audit / "requests" / name).read_text()
    assert json.loads((queue / "responses" / name).read_text())["ok"] is False


def test_directory_replacement_does_not_redirect_host(tmp_path):
    queue, audit = tmp_path / "queue", tmp_path / "private"
    host = FileToolRpcHost(queue, audit, {"infer": lambda p: p}, max_calls=2)
    (queue / "requests").rename(queue / "original")
    (queue / "requests").symlink_to(tmp_path)
    (tmp_path / ("a" * 32 + ".json")).write_text("HOST_PRIVATE")
    host.poll(); host.close()
    assert not list((audit / "requests").glob("*.json"))


def test_restart_does_not_repeat_finished_or_interrupted_calls(tmp_path):
    queue, audit = tmp_path / "queue", tmp_path / "private"
    host = FileToolRpcHost(queue, audit, {}, max_calls=2)
    host.close()
    name = "a" * 32 + ".json"
    request = {"version": 1, "id": name[:-5], "method": "infer", "params": {}}
    (audit / "requests" / name).write_text(json.dumps(request))
    (queue / "requests" / name).write_text(json.dumps(request))
    calls = []
    host = FileToolRpcHost(queue, audit, {"infer": lambda p: calls.append(p)}, max_calls=2)
    host.poll(); host.close()
    assert calls == []
    assert "interrupted" in json.loads((queue / "responses" / name).read_text())["error"]


def test_audit_inside_shared_queue_rejected(tmp_path):
    with pytest.raises(ValueError, match="Host-private"):
        FileToolRpcHost(tmp_path, tmp_path / "audit", {}, max_calls=1)


def test_call_budget_and_finished_recovery(tmp_path):
    queue, audit = tmp_path / "queue", tmp_path / "private"
    calls = []
    name = "a" * 32 + ".json"
    host = FileToolRpcHost(queue, audit, {"infer": lambda p: calls.append(p) or "ok"}, max_calls=1)
    (queue / "requests" / name).write_text(json.dumps({
        "version": 1, "id": name[:-5], "method": "infer", "params": {}}))
    host.poll(); host.close()
    assert len(calls) == 1
    (queue / "responses" / name).unlink()
    host = FileToolRpcHost(queue, audit, {"infer": lambda p: calls.append(p)}, max_calls=1)
    assert json.loads((queue / "responses" / name).read_text())["result"] == "ok"
    other = "b" * 32 + ".json"
    (queue / "requests" / other).write_text(json.dumps({
        "version": 1, "id": other[:-5], "method": "infer", "params": {}}))
    host.poll(); host.close()
    assert len(calls) == 1
    assert "budget exhausted" in json.loads((queue / "responses" / other).read_text())["error"]


def test_provider_exception_details_stay_private(tmp_path):
    def fail(_params):
        raise RuntimeError("credential-looking-provider-exception")
    queue, audit = tmp_path / "queue", tmp_path / "private"
    host = FileToolRpcHost(queue, audit, {"infer": fail}, max_calls=1)
    name = "a" * 32 + ".json"
    (queue / "requests" / name).write_text(json.dumps({
        "version": 1, "id": name[:-5], "method": "infer", "params": {}}))
    host.poll(); host.close()
    text = (queue / "responses" / name).read_text()
    assert "Host tool failed" in text
    assert "credential-looking" not in text


def test_preexisting_directory_symlink_is_rejected_without_chmod(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    protected = tmp_path / "protected"
    protected.mkdir(mode=0o700)
    (queue / "requests").symlink_to(protected)
    with pytest.raises(OSError):
        FileToolRpcHost(queue, tmp_path / "private", {}, max_calls=1)
    assert protected.stat().st_mode & 0o777 == 0o700


def test_observation_timeout_keeps_the_same_call_handle(tmp_path):
    queue, audit = tmp_path / "queue", tmp_path / "private"
    ready, calls = threading.Event(), []
    def infer(params):
        calls.append(params)
        assert ready.wait(3)
        return "done"
    host = FileToolRpcHost(queue, audit, {"infer": infer}, max_calls=1)
    client = FileToolRpcClient(queue, poll_s=.001)
    stop = threading.Event()
    thread = threading.Thread(target=host.serve, args=(stop,), kwargs={"poll_s": .001})
    thread.start()
    try:
        with pytest.raises(ToolRpcObservationTimeout) as observed:
            client.call("infer", {}, timeout_s=.01)
        ready.set()
        assert client.observe(observed.value.request_id, timeout_s=3) == "done"
        assert len(calls) == 1
        assert len(list((queue / "requests").glob("*.json"))) == 1
    finally:
        ready.set(); stop.set(); thread.join(); client.close(); host.close()
