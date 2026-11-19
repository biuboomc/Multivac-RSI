"""The Host bridge counts its shared directory every poll and stops at the first breach.

The bridge directory sits on shared storage with no quota of its own; a consumer
that can write it could fill the shared volume or start a Host thread per file.
"""
from __future__ import annotations

import json
import stat
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from rsiplat import driver_file_bridge as bridge_module


class _Driver:
    spec = SimpleNamespace(operation="/chat/completions")

    def __init__(self, delay_s=0.0):
        self.received, self.delay_s = [], delay_s

    def forward_request(self, payload):
        self.received.append(payload)
        time.sleep(self.delay_s)
        return {"id": "reply", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    def stream_request(self, payload, **kwargs):
        raise AssertionError("non-streaming test")


def _bridge(tmp_path, driver=None, **options):
    parent = tmp_path / "shared"
    parent.mkdir(exist_ok=True)
    breaches = []
    bridge = bridge_module.SharedFileDriverBridge(driver or _Driver(), api_key="scoped", scope_id="scope-1",
                                                   root_parent=parent, poll_s=0.005,
                                                   on_limit=lambda **f: breaches.append(f), **options)
    return bridge, breaches


def _request(bridge, request_id=None):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()
    import base64
    envelope = {"authorization": "Bearer scoped", "path": "/v1/chat/completions",
                "body_b64": base64.b64encode(body).decode()}
    request_id = request_id or uuid4().hex
    (bridge.requests / (request_id + ".json")).write_text(json.dumps(envelope), encoding="utf-8")
    return request_id


def _place(path, data):
    """Write elsewhere, then rename in: a reader never sees half of it (as the relay writes)."""
    temporary = path.parent.parent / ("." + path.name)
    temporary.write_bytes(data)
    temporary.replace(path)


def _wait(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def test_a_well_formed_request_is_still_served(tmp_path):
    bridge, breaches = _bridge(tmp_path)
    with bridge:
        request_id = _request(bridge)
        assert _wait(lambda: (bridge.responses / (request_id + ".json")).exists())
    assert breaches == [] and bridge.limit_breach is None


@pytest.mark.parametrize("fill, reason", [
    (lambda b: [(b.root / ("junk%d" % i)).write_bytes(b"x") for i in range(5)], "file_count_limit"),
    (lambda b: (b.responses / "big.bin").write_bytes(b"x" * (40 << 20)), "byte_limit"),
    (lambda b: (b.requests / "x").mkdir(), "unexpected_directory"),
    (lambda b: (b.root / "nested").mkdir(), "unexpected_directory"),
    (lambda b: _place(b.requests / (uuid4().hex + ".json"), b"{" + b" " * (33 << 20) + b"}"), "request_file_limit"),
])
def test_a_breach_stops_the_bridge_once_and_says_why(tmp_path, fill, reason):
    driver = _Driver()
    bridge, breaches = _bridge(tmp_path, driver, max_files=4, max_bytes=33 << 20)
    with bridge:
        fill(bridge)
        assert _wait(lambda: bridge.limit_breach is not None)
        _request(bridge)
        time.sleep(0.1)
    assert bridge.limit_breach["reason"] == reason and breaches == [bridge.limit_breach]
    assert driver.received == []  # nothing is forwarded once the directory is over its limits


def test_at_most_max_in_flight_requests_are_served_at_once(tmp_path):
    driver = _Driver(delay_s=0.5)
    bridge, breaches = _bridge(tmp_path, driver, max_in_flight=2)
    with bridge:
        ids = [_request(bridge) for _ in range(5)]
        time.sleep(0.25)
        assert len(driver.received) == 2
        assert len(list(bridge.requests.iterdir())) == 3  # the rest wait, unclaimed
        assert _wait(lambda: all((bridge.responses / (i + ".json")).exists() for i in ids), 10)
    assert breaches == []


def test_a_private_bridge_is_entered_only_by_its_owner(tmp_path):
    bridge, _ = _bridge(tmp_path, private=True)
    try:
        for directory in (bridge.root, bridge.requests, bridge.claims, bridge.responses):
            assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    finally:
        bridge.close()
    shared, _ = _bridge(tmp_path)
    try:
        assert stat.S_IMODE(shared.root.stat().st_mode) == 0o777
    finally:
        shared.close()


@pytest.mark.parametrize("options", [{"max_files": 0}, {"max_bytes": 1 << 20}, {"max_in_flight": 0},
                                     {"private": "yes"}, {"max_files": True}])
def test_limits_are_checked_when_the_bridge_is_made(tmp_path, options):
    with pytest.raises(ValueError):
        _bridge(tmp_path, **options)


def test_the_endpoint_journals_a_breach(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from rsiplat import driver_transport

    events, heard = [], []

    class _Journal:
        def append(self, event, **fields):
            events.append((event, fields))

    class _Host:
        def trajectory_journal(self):
            return _Journal()

    @contextmanager
    def _client(host, spec, config, purpose):
        yield _Driver()

    class _Proxy:
        api_key, scope_id = "scoped", "scope-1"
        server = SimpleNamespace(server_port=1)

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            return self

        def close(self):
            pass

    monkeypatch.setattr(driver_transport, "configured_model_client", _client)
    monkeypatch.setattr(driver_transport, "validate_transport", lambda transport: {"delivery": "shared_file"})
    monkeypatch.setattr(driver_transport, "DriverStreamProxy", _Proxy)
    shared = tmp_path / "shared"
    shared.mkdir()
    spec = SimpleNamespace(model="m", operation="/chat/completions")
    with driver_transport.budgeted_endpoint(_Host(), spec, {}, shared_root=shared, private_bridge=True,
                                            on_limit=lambda **f: heard.append(f)) as endpoint:
        root = shared / endpoint.bridge_root.rsplit("/", 1)[-1]
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
        (root / "requests" / "x").mkdir()
        assert _wait(lambda: heard)
    assert heard == [{"reason": "unexpected_directory", "where": "requests"}]
    assert ("driver_bridge_limit", {"purpose": "evaluator", "reason": "unexpected_directory", "where": "requests"}) in events
