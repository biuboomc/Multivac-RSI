"""The consumer relay and the Host bridge, end to end, and the request file's owner.

A relay that runs as root inside a container (OSWorld's loop container,
WildClawBench's task container) wrote its request files root-owned 0600 on the
shared mount, and the Host bridge -- running as the user that created the
bridge directory -- failed every request with PermissionError. That was first
seen in the 11-14 OSWorld smoke run with a real model.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from rsiplat import driver_file_bridge as bridge_module


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Driver:
    spec = SimpleNamespace(operation="/chat/completions")

    def __init__(self):
        self.received = []

    def forward_request(self, payload):
        self.received.append(payload)
        return {"id": "reply", "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    def stream_request(self, payload, **kwargs):
        raise AssertionError("non-streaming test")


def test_the_relay_round_trips_a_request_through_the_host_bridge(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir()
    driver = _Driver()
    failures = []
    bridge = bridge_module.SharedFileDriverBridge(driver, api_key="scoped", scope_id="scope-1", root_parent=parent,
                                                   poll_s=0.005, on_failure=lambda **f: failures.append(f)).start()
    config = tmp_path / "relay.json"
    config.write_text(json.dumps(bridge_module.relay_config(root=str(bridge.root), api_key="scoped",
                                                            operation="/chat/completions", scope_id="scope-1",
                                                            timeout_s=10)), encoding="utf-8")
    port = _free_port()
    relay = subprocess.Popen([sys.executable, "-c", bridge_module.TARGET_RELAY_SOURCE, str(config), str(port)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 10
        while True:
            try:
                if opener.open(f"http://127.0.0.1:{port}/health", timeout=1).status == 200:
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                         headers={"Authorization": "Bearer scoped",
                                                  "Content-Type": "application/json"})
        reply = json.load(opener.open(request, timeout=10))
    finally:
        relay.terminate()
        relay.wait(timeout=5)
        bridge.close()
    assert reply["usage"]["total_tokens"] == 2
    assert driver.received == [body] and failures == []


def _hand_to_host(requests: Path, fake_os):
    source = bridge_module.TARGET_RELAY_SOURCE
    start, end = source.index("def hand_to_host"), source.index("def write_request")
    namespace = {"os": fake_os, "requests": requests}
    exec(source[start:end], namespace)
    return namespace["hand_to_host"]


class _FakeOs:
    def __init__(self, file_uid, *, chown_ok):
        self.file_uid, self.chown_ok, self.calls = file_uid, chown_ok, []

    def fstat(self, descriptor):
        return SimpleNamespace(st_uid=self.file_uid)

    def fchown(self, descriptor, uid, gid):
        self.calls.append(("fchown", uid, gid))
        if not self.chown_ok:
            raise PermissionError("squashed")

    def fchmod(self, descriptor, mode):
        self.calls.append(("fchmod", mode))


def test_a_root_relay_gives_its_request_file_to_the_bridge_owner(tmp_path):
    owner = tmp_path.stat()
    fake = _FakeOs(file_uid=owner.st_uid + 1, chown_ok=True)
    _hand_to_host(tmp_path, fake)(3)
    assert fake.calls == [("fchown", owner.st_uid, owner.st_gid)]


def test_a_refused_chown_falls_back_to_a_readable_file(tmp_path):
    fake = _FakeOs(file_uid=tmp_path.stat().st_uid + 1, chown_ok=False)
    _hand_to_host(tmp_path, fake)(3)
    assert fake.calls[-1] == ("fchmod", 0o644)


def test_a_relay_running_as_the_bridge_owner_changes_nothing(tmp_path):
    fake = _FakeOs(file_uid=tmp_path.stat().st_uid, chown_ok=True)
    _hand_to_host(tmp_path, fake)(3)
    assert fake.calls == []


# ------------------------------------------------------------------ what the journal learns about a failure
class _RefusingDriver(_Driver):
    """First request: the bound refuses it. Second: the provider answers 403 with a JSON body."""

    def forward_request(self, payload):
        import io
        from urllib.error import HTTPError

        self.received.append(payload)
        if len(self.received) == 1:
            raise ValueError("an explicit unique output allowance is required")
        body = json.dumps({"error": {"code": "insufficient_quota", "type": "new_api_error",
                                     "message": "key sk-should-never-be-journaled has no quota"}}).encode()
        raise HTTPError("http://provider/v1/chat/completions", 403, "Forbidden", {}, io.BytesIO(body))


def test_the_bridge_journals_the_bound_reason_and_the_providers_code_never_its_message(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir()
    failures, rejections = [], []
    bridge = bridge_module.SharedFileDriverBridge(_RefusingDriver(), api_key="scoped", scope_id="scope-1",
                                                   root_parent=parent, poll_s=0.005,
                                                   on_failure=lambda **f: failures.append(f),
                                                   on_rejection=lambda **f: rejections.append(f)).start()
    config = tmp_path / "relay.json"
    config.write_text(json.dumps(bridge_module.relay_config(root=str(bridge.root), api_key="scoped",
                                                            operation="/chat/completions", scope_id="scope-1",
                                                            timeout_s=10)), encoding="utf-8")
    port = _free_port()
    relay = subprocess.Popen([sys.executable, "-c", bridge_module.TARGET_RELAY_SOURCE, str(config), str(port)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    statuses = []
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 10
        while True:
            try:
                if opener.open(f"http://127.0.0.1:{port}/health", timeout=1).status == 200:
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        for _ in range(2):
            request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                             headers={"Authorization": "Bearer scoped",
                                                      "Content-Type": "application/json"})
            try:
                opener.open(request, timeout=10)
            except urllib.error.HTTPError as answered:
                statuses.append(answered.code)
    finally:
        relay.terminate()
        relay.wait(timeout=5)
        bridge.close()
    assert statuses == [400, 502]
    assert rejections == [{"error_type": "ValueError", "request_shape": rejections[0]["request_shape"],
                           "reason": "an explicit unique output allowance is required"}]
    assert failures == [{"error_type": "HTTPError", "http_status": 403, "response_started": False,
                         "provider_error_code": "insufficient_quota", "provider_error_type": "new_api_error"}]
    assert "sk-should-never" not in json.dumps(failures)


def test_provider_error_facts_keep_only_short_plain_identifiers():
    import io
    from urllib.error import HTTPError

    from rsiplat.agent_driver import upstream_error_facts

    def refusal(body: bytes):
        return HTTPError("http://provider/v1", 403, "Forbidden", {}, io.BytesIO(body))

    assert upstream_error_facts(refusal(b'{"code": "rate_limited", "message": "slow down"}')) == {
        "provider_error_code": "rate_limited"}
    assert upstream_error_facts(refusal(b'{"error": {"code": "has spaces and a key sk-1", "type": "x" }}')) == {
        "provider_error_type": "x"}
    assert upstream_error_facts(refusal(b"<html>Forbidden</html>")) == {}
    assert upstream_error_facts(refusal(b"")) == {}
    assert upstream_error_facts(ValueError("not an HTTP refusal")) == {}
