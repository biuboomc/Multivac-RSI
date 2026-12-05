"""A bridge that was given limits counts its directory, and stops saying why.

The bridge directory sits on shared storage with no quota of its own, so a
consumer that can write it could fill the shared volume or start a Host thread
per file. A task that needs that bounded asks for limits; the consumers that
never had any -- OSWorld's loop container, WildClawBench's task container --
keep serving exactly as they did, which the last tests here pin.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from multivac_rsi import driver_file_bridge as bridge_module
from multivac_rsi.driver_service import DriverServiceBusy

#: Every limit on, as a task that wants them gets them.
ALL = dict(bridge_module.BRIDGE_LIMIT_DEFAULTS)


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
    # Placed, not written in place. `write_text` creates the file and then
    # writes it, so it is visible at zero bytes in between, and `_safe_file`
    # rejects an empty file (src/multivac_rsi/driver_file_bridge.py:538) -- a
    # serve loop that polled in that window answered 400 and the request never
    # reached the driver. The relay stages and renames for the same reason
    # (:227-242); so, now, does every request this file hands the bridge.
    _place(bridge.requests / (request_id + ".json"), json.dumps(envelope).encode("utf-8"))
    return request_id


def _place(path, data):
    """Write elsewhere, then rename in: a reader never sees half of it (as the relay writes).

    Beside the target, the way the relay stages its own request file
    (src/multivac_rsi/driver_file_bridge.py:227), and with that name's shape, so
    the claim loop skips it on its suffix. Until 2026-11-25 this staged one
    directory up, which for a request means the bridge root: bytes the census
    counts against ``max_bytes`` with no per-request envelope check to reach
    first, so the oversized-request case below was answered ``byte_limit``
    instead of ``request_file_limit`` whenever the census landed in that window.
    """
    temporary = path.parent / ("." + path.stem + "." + uuid4().hex + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _wait(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _reply(bridge, request_id):
    return json.loads((bridge.responses / (request_id + ".json")).read_text(encoding="utf-8"))


# -- a bridge that was given limits -------------------------------------------


def test_a_well_formed_request_is_still_served(tmp_path):
    bridge, breaches = _bridge(tmp_path, **ALL)
    with bridge:
        request_id = _request(bridge)
        assert _wait(lambda: (bridge.responses / (request_id + ".json")).exists())
    assert breaches == [] and bridge.limit_breach is None and bridge.stopped is None


@pytest.mark.parametrize("fill, reason", [
    (lambda b: [(b.root / ("junk%d" % i)).write_bytes(b"x") for i in range(5)], "file_count_limit"),
    (lambda b: (b.claims / "big.bin").write_bytes(b"x" * (40 << 20)), "byte_limit"),
    (lambda b: (b.requests / "x").mkdir(), "unexpected_directory"),
    (lambda b: (b.claims / "x").mkdir(), "unexpected_directory"),
    (lambda b: (b.responses / "x").mkdir(), "unexpected_directory"),
    (lambda b: (b.root / "nested").mkdir(), "unexpected_directory"),
    (lambda b: _place(b.requests / (uuid4().hex + ".json"), b"{" + b" " * (33 << 20) + b"}"), "request_file_limit"),
])
def test_a_breach_stops_the_bridge_once_and_says_why(tmp_path, fill, reason):
    driver = _Driver()
    bridge, breaches = _bridge(tmp_path, driver, **{**ALL, "max_files": 4, "max_bytes": 33 << 20})
    with bridge:
        fill(bridge)
        assert _wait(lambda: bridge.limit_breach is not None)
        _request(bridge)
        time.sleep(0.1)
        marker = json.loads((bridge.root / bridge_module.STOP_MARKER).read_text(encoding="utf-8"))
    assert bridge.limit_breach["reason"] == reason and breaches == [bridge.limit_breach]
    assert bridge.limit_breach["fault"] == "consumer" and bridge.stopped is bridge.limit_breach
    # The consumer's relay reads this instead of waiting out its deadline.
    assert marker == {"reason": reason, "fault": "consumer"}
    assert driver.received == []  # nothing is forwarded once the directory is over its limits


def test_the_hosts_own_responses_are_not_the_consumers_breach(tmp_path):
    """Counting them would charge the consumer for the Host's writes; they are swept instead."""
    bridge, breaches = _bridge(tmp_path, **{**ALL, "max_files": 4, "max_bytes": 33 << 20})
    with bridge:
        for index in range(8):
            (bridge.responses / ("%032x.json" % index)).write_bytes(b"x" * (8 << 20))
        request_id = _request(bridge)
        assert _wait(lambda: (bridge.responses / (request_id + ".json")).exists()), bridge.stopped
    assert breaches == [] and bridge.stopped is None


def test_a_response_nobody_read_does_not_stay(tmp_path):
    """A relay that timed out or was killed never comes back for it."""
    bridge, breaches = _bridge(tmp_path, **{**ALL, "response_ttl_s": 60})
    stale, fresh = bridge.responses / ("%032x.json" % 1), bridge.responses / ("%032x.json" % 2)
    stale.write_bytes(b"{}")
    fresh.write_bytes(b"{}")
    os.utime(stale, (time.time() - 3600, time.time() - 3600))
    with bridge:
        assert _wait(lambda: not stale.exists())
        assert fresh.exists()
    assert breaches == []


def test_a_file_that_vanishes_during_the_census_is_no_breach(tmp_path, monkeypatch):
    """The regression: its ENOENT reached the serve loop, which stopped with no record."""
    class _Vanished:
        name = uuid4().hex + ".json"

        def is_dir(self, follow_symlinks=True):
            return False

        def is_file(self, follow_symlinks=True):
            return True

        def stat(self, follow_symlinks=True):
            raise FileNotFoundError(2, "the relay unlinked it between scandir and stat")

    class _Entries(list):
        """os.scandir's own result is a context manager, and rmtree uses it as one."""

        def __enter__(self):
            return iter(self)

        def __exit__(self, *args):
            return False

    bridge, breaches = _bridge(tmp_path, **{**ALL, "max_files": 4})
    real = os.scandir

    def scandir(path):
        # Not every caller passes a path: shutil.rmtree walks by descriptor.
        here = isinstance(path, (str, os.PathLike)) and Path(path) == bridge.requests
        with real(path) as entries:
            found = list(entries)
        return _Entries([_Vanished()] + found if here else found)

    monkeypatch.setattr(bridge_module.os, "scandir", scandir)
    assert bridge._census() is None
    bridge.close()
    assert breaches == []


def test_the_bridge_keeps_serving_while_the_directory_churns(tmp_path):
    """Requests arrive, claims move, responses are read and unlinked -- all mid-census."""
    bridge, breaches = _bridge(tmp_path, **ALL)
    stop = threading.Event()

    def churn():
        while not stop.is_set():
            for where in (bridge.responses, bridge.claims):
                path = where / (uuid4().hex + ".json")
                try:
                    path.write_bytes(b"{}")
                    path.unlink()
                except OSError:
                    pass

    churners = [threading.Thread(target=churn, daemon=True) for _ in range(4)]
    try:
        with bridge:
            for worker in churners:
                worker.start()
            for _ in range(5):
                request_id = _request(bridge)
                assert _wait(lambda: (bridge.responses / (request_id + ".json")).exists()), bridge.stopped
    finally:
        stop.set()
        for worker in churners:
            worker.join(timeout=5)
    assert bridge.stopped is None and breaches == []


def test_a_directory_the_host_cannot_read_is_recorded_as_the_bridges_own_stop(tmp_path, monkeypatch):
    bridge, breaches = _bridge(tmp_path, **ALL)
    monkeypatch.setattr(bridge_module.os, "scandir",
                        lambda path: (_ for _ in ()).throw(PermissionError(13, "no entry")))
    with bridge:
        assert _wait(lambda: bridge.stopped is not None)
    assert bridge.stopped == {"reason": "bridge_unreadable", "fault": "bridge", "error": "PermissionError"}
    assert bridge.limit_breach is None, "not the consumer's doing, so not the consumer's breach"
    assert breaches == [bridge.stopped]


def test_nothing_claimed_goes_upstream_after_a_stop(tmp_path):
    """A request claimed just before the stop must not be billed to the run."""
    driver = _Driver()
    bridge, _ = _bridge(tmp_path, driver, **ALL)
    request_id = _request(bridge)
    claimed = bridge.claims / (request_id + ".json")
    os.replace(bridge.requests / (request_id + ".json"), claimed)
    bridge._breach({"reason": "file_count_limit", "fault": "consumer", "files": 99, "limit": 64})
    bridge._handle(request_id, claimed)
    try:
        assert driver.received == []
        assert _reply(bridge, request_id) == {"status": 409, "code": "bridge_stopped", "body_b64": ""}
    finally:
        bridge.close()


def test_a_breach_is_recorded_even_when_the_caller_raises(tmp_path):
    """Recorded, and shown to the relay, before the caller is ever called.

    The order is observed where it happens: the caller's own callback looks for
    the marker at the moment it is called, on the serving thread, and then
    raises. This test used to wait for ``limit_breach`` and then assert the
    marker from the test thread -- but ``_breach`` sets ``limit_breach`` two
    statements before it writes the marker, so the test thread could look in
    between. It failed 1 run in about 12 on an idle host and took a full suite
    red on 2026-11-20 with no change to the bridge; the product's order was
    right all along (the marker is written before ``on_limit`` is called).
    """
    parent = tmp_path / "shared"
    parent.mkdir()
    marker_seen_by_caller = []

    def caller(**_breach):
        marker_seen_by_caller.append((bridge.root / bridge_module.STOP_MARKER).exists())
        raise ZeroDivisionError("the caller's own failure")

    bridge = bridge_module.SharedFileDriverBridge(_Driver(), api_key="scoped", scope_id="scope-1",
                                                   root_parent=parent, poll_s=0.005,
                                                   on_limit=caller, **ALL)
    with bridge:
        (bridge.requests / "x").mkdir()
        assert _wait(lambda: marker_seen_by_caller)
        assert marker_seen_by_caller == [True]
    assert bridge.limit_breach["reason"] == "unexpected_directory"


def test_a_breach_is_recorded_with_nobody_listening(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir()
    bridge = bridge_module.SharedFileDriverBridge(_Driver(), api_key="scoped", scope_id="scope-1",
                                                   root_parent=parent, poll_s=0.005, **ALL)
    with bridge:
        (bridge.root / "nested").mkdir()
        # Wait for the last of the three things this test claims, not the first.
        # _breach() sets `stopped`, then `limit_breach`, then writes the marker
        # (src/multivac_rsi/driver_file_bridge.py:745-749), so waiting on
        # `stopped` and then asserting the marker races the two statements in
        # between -- the same window a4104faf closed in
        # test_a_breach_is_recorded_even_when_the_caller_raises and left open
        # here. Waiting on the marker loses nothing: all three are still
        # asserted, and `stopped is not None` keeps the last line from being
        # vacuously true.
        assert _wait(lambda: (bridge.root / bridge_module.STOP_MARKER).exists())
        assert bridge.stopped is not None
    assert bridge.limit_breach == bridge.stopped


def test_at_most_max_in_flight_requests_are_served_at_once(tmp_path):
    driver = _Driver(delay_s=0.5)
    bridge, breaches = _bridge(tmp_path, driver, **{**ALL, "max_in_flight": 2})
    with bridge:
        ids = [_request(bridge) for _ in range(5)]
        time.sleep(0.25)
        assert len(driver.received) == 2
        assert len(list(bridge.requests.iterdir())) == 3  # the rest wait, unclaimed
        assert _wait(lambda: all((bridge.responses / (i + ".json")).exists() for i in ids), 10)
    assert breaches == []


def test_a_named_pipe_never_holds_an_in_flight_slot(tmp_path):
    """Opening one blocks until a writer appears; eight would hold every slot for the session."""
    driver = _Driver()
    bridge, _ = _bridge(tmp_path, driver, **{**ALL, "max_in_flight": 2})
    pipes = ["%032x" % index for index in range(4)]
    for name in pipes:
        os.mkfifo(bridge.requests / (name + ".json"))
    with bridge:
        request_id = _request(bridge)
        assert _wait(lambda: (bridge.responses / (request_id + ".json")).exists(), 10), bridge.stopped
        assert _wait(lambda: all((bridge.responses / (name + ".json")).exists() for name in pipes), 10)
        rejected = [_reply(bridge, name)["status"] for name in pipes]
    assert rejected == [400] * 4 and len(driver.received) == 1


def test_a_symlink_where_a_request_belongs_is_a_rejection_not_an_upstream_failure(tmp_path):
    """Otherwise whoever can write the directory can forge upstream-failure records."""
    parent = tmp_path / "shared"
    parent.mkdir(exist_ok=True)
    failures, rejections = [], []
    bridge = bridge_module.SharedFileDriverBridge(_Driver(), api_key="scoped", scope_id="scope-1",
                                                   root_parent=parent, poll_s=0.005,
                                                   on_failure=lambda **f: failures.append(f),
                                                   on_rejection=lambda **f: rejections.append(f), **ALL)
    name = "%032x" % 7
    (bridge.requests / (name + ".json")).symlink_to("/etc/passwd")
    with bridge:
        assert _wait(lambda: (bridge.responses / (name + ".json")).exists(), 10), bridge.stopped
        reply = _reply(bridge, name)
    assert reply["status"] == 400 and reply["code"] == "driver_request_or_usage_invalid"
    assert failures == [], "a request file the Host cannot open is not an upstream failure"
    assert [entry["error_type"] for entry in rejections] == ["ValueError"]


def test_nothing_claimed_in_the_round_of_a_breach_goes_upstream(tmp_path, monkeypatch):
    """The breach is recorded before this round's workers start, so none of them forwards.

    An oversized request file is the one breach the claim loop itself finds --
    it can arrive after the count -- so the census is stubbed out to say the
    directory was in order when the round began.
    """
    driver = _Driver(delay_s=0.05)
    bridge, breaches = _bridge(tmp_path, driver, **ALL)
    monkeypatch.setattr(bridge, "_census", lambda: None)
    for _ in range(3):
        _request(bridge)
    _place(bridge.requests / (uuid4().hex + ".json"), b"{" + b" " * (33 << 20) + b"}")
    with bridge:
        assert _wait(lambda: bridge.limit_breach is not None, 10)
        time.sleep(0.3)
        assert _wait(lambda: not any(bridge.claims.iterdir()), 10), "a claimed request is still being handled"
    assert driver.received == [], "a request claimed in the round of a breach reached upstream"
    assert bridge.limit_breach["reason"] == "request_file_limit" and breaches == [bridge.limit_breach]


def test_after_a_stop_the_directory_stops_growing(tmp_path):
    """Nobody will read those responses: the relay answers 503 from the marker."""
    bridge, _ = _bridge(tmp_path, **ALL)
    with bridge:
        (bridge.root / "nested").mkdir()
        assert _wait(lambda: bridge.stopped is not None)
        late = bridge.responses / ("%032x.json" % 3)
        late.write_bytes(b"{}")
        assert _wait(lambda: not late.exists()), "a response written after the stop was left there"


def test_closing_a_bridge_is_not_a_stop(tmp_path):
    """close() removes the directory under the serve loop; that is not worth a record."""
    bridge, breaches = _bridge(tmp_path, **{**ALL, "max_in_flight": 1})
    bridge.start()
    time.sleep(0.05)
    bridge.close()
    time.sleep(0.2)
    assert breaches == [] and bridge.stopped is None and bridge.limit_breach is None


def test_a_private_bridge_is_entered_only_by_its_owner(tmp_path):
    bridge, _ = _bridge(tmp_path, private=True, **ALL)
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
                                     {"private": "yes"}, {"max_files": True}, {"response_ttl_s": 0},
                                     {"response_ttl_s": True}])
def test_limits_are_checked_when_the_bridge_is_made(tmp_path, options):
    with pytest.raises(ValueError):
        _bridge(tmp_path, **options)


# -- the consumers that were given no limits ----------------------------------


def test_a_bridge_with_no_limits_counts_nothing(tmp_path):
    """OSWorld and WildClawBench ask for none, and keep the behaviour they had."""
    driver = _Driver(delay_s=0.5)
    bridge, breaches = _bridge(tmp_path, driver)
    assert (bridge.max_files, bridge.max_bytes, bridge.max_in_flight, bridge.response_ttl_s) == (None,) * 4
    with bridge:
        (bridge.root / "nested").mkdir()
        for index in range(12):
            _request(bridge)
        assert _wait(lambda: len(driver.received) == 12, 10)  # more at once than the default eight
        stale = bridge.responses / ("%032x.json" % 1)
        stale.write_bytes(b"{}")
        os.utime(stale, (time.time() - 36000, time.time() - 36000))
        time.sleep(0.1)
        assert stale.exists(), "nothing is swept where no lifetime was asked for"
    assert breaches == [] and bridge.stopped is None and bridge.limit_breach is None


@pytest.mark.parametrize("asked, expected", [
    (None, {}), (False, {}), (True, ALL), ({"max_files": 8}, {**ALL, "max_files": 8}),
])
def test_a_run_asks_for_the_limits_it_wants(asked, expected):
    from multivac_rsi.driver_transport import bridge_limits_kwargs

    assert bridge_limits_kwargs(asked) == expected


@pytest.mark.parametrize("asked", [{"max_file": 8}, {"files": 8}, 7])
def test_an_unknown_bridge_limit_is_refused(asked):
    from multivac_rsi.driver_transport import bridge_limits_kwargs

    with pytest.raises(ValueError):
        bridge_limits_kwargs(asked)


# -- what the endpoint journals -----------------------------------------------


def _endpoint_harness(monkeypatch, tmp_path):
    from contextlib import contextmanager

    from multivac_rsi import driver_transport

    events, made = [], []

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

    class _Recording(bridge_module.SharedFileDriverBridge):
        def __init__(self, *args, **kwargs):
            made.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(driver_transport, "configured_model_client", _client)
    monkeypatch.setattr(driver_transport, "validate_transport", lambda transport: {"delivery": "shared_file"})
    monkeypatch.setattr(driver_transport, "DriverStreamProxy", _Proxy)
    monkeypatch.setattr(bridge_module, "SharedFileDriverBridge", _Recording)
    shared = tmp_path / "shared"
    shared.mkdir()
    return driver_transport, SimpleNamespace(model="m", operation="/chat/completions"), _Host(), shared, events, made


def test_the_endpoint_journals_a_breach(tmp_path, monkeypatch):
    driver_transport, spec, host, shared, events, made = _endpoint_harness(monkeypatch, tmp_path)
    heard = []
    with driver_transport.budgeted_endpoint(host, spec, {}, shared_root=shared, private_bridge=True,
                                            bridge_limits=True, on_limit=lambda **f: heard.append(f)) as endpoint:
        root = shared / endpoint.bridge_root.rsplit("/", 1)[-1]
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
        (root / "requests" / "x").mkdir()
        assert _wait(lambda: heard)
    assert made[0]["max_files"] == bridge_module.BRIDGE_LIMIT_DEFAULTS["max_files"]
    assert heard == [{"reason": "unexpected_directory", "fault": "consumer", "where": "requests"}]
    assert ("driver_bridge_limit", {"purpose": "evaluator", "reason": "unexpected_directory", "fault": "consumer",
                                    "where": "requests"}) in events


def test_the_endpoint_journals_a_stop_that_is_not_the_consumers(tmp_path, monkeypatch):
    driver_transport, spec, host, shared, events, made = _endpoint_harness(monkeypatch, tmp_path)
    with driver_transport.budgeted_endpoint(host, spec, {}, shared_root=shared, bridge_limits=True) as endpoint:
        assert endpoint.bridge_root
        monkeypatch.setattr(bridge_module.os, "scandir",
                            lambda path: (_ for _ in ()).throw(PermissionError(13, "no entry")))
        assert _wait(lambda: any(event == "driver_bridge_stopped" for event, _ in events))
    reason = [fields for event, fields in events if event == "driver_bridge_stopped"]
    assert reason == [{"purpose": "evaluator", "reason": "bridge_unreadable", "fault": "bridge",
                       "error": "PermissionError"}]


def test_the_caller_hears_even_when_the_journal_raises(tmp_path, monkeypatch):
    """Neither record may swallow the other: the journal is first, the caller is in a finally."""
    driver_transport, spec, host, shared, events, made = _endpoint_harness(monkeypatch, tmp_path)
    heard = []

    class _Angry:
        def append(self, event, **fields):
            events.append((event, fields))
            raise RuntimeError("the journal is full")

    monkeypatch.setattr(host, "trajectory_journal", lambda: _Angry(), raising=False)
    with driver_transport.budgeted_endpoint(host, spec, {}, shared_root=shared, bridge_limits=True,
                                            on_limit=lambda **f: heard.append(f)) as endpoint:
        root = shared / endpoint.bridge_root.rsplit("/", 1)[-1]
        (root / "nested").mkdir()
        assert _wait(lambda: heard)
    assert [event for event, _ in events] == ["driver_bridge_limit"]
    assert heard[0]["reason"] == "unexpected_directory"


def test_the_endpoint_tells_its_caller_why_the_bridge_stopped(tmp_path, monkeypatch):
    """A caller that scores the consumer reads this at the end, however it heard about it."""
    driver_transport, spec, host, shared, events, made = _endpoint_harness(monkeypatch, tmp_path)
    with driver_transport.budgeted_endpoint(host, spec, {}, shared_root=shared, bridge_limits=True) as endpoint:
        assert endpoint.bridge_stopped() is None
        root = shared / endpoint.bridge_root.rsplit("/", 1)[-1]
        (root / "nested").mkdir()
        assert _wait(lambda: endpoint.bridge_stopped() is not None)
        assert endpoint.bridge_stopped()["fault"] == "consumer"


def test_a_tcp_endpoint_has_no_bridge_to_ask_about(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from multivac_rsi import driver_transport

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
    monkeypatch.setattr(driver_transport, "validate_transport", lambda transport: {"delivery": "tcp"})
    monkeypatch.setattr(driver_transport, "DriverStreamProxy", _Proxy)
    spec = SimpleNamespace(model="m", operation="/chat/completions")
    with driver_transport.budgeted_endpoint(SimpleNamespace(), spec, {}) as endpoint:
        assert endpoint.bridge_root is None and endpoint.bridge_stopped is None


def test_the_other_consumers_of_the_bridge_ask_for_nothing(tmp_path):
    """OSWorld and WildClawBench keep the bridge and the relay they had.

    Read from the source rather than run: both adapters drive a whole lease and
    a container runtime, and what matters here is only that neither asks for a
    limit. The behaviour those defaults mean is pinned by
    ``test_a_bridge_with_no_limits_counts_nothing`` and by the relay tests.
    """
    root = Path(__file__).resolve().parents[1]
    for plugin_dir in (
        root / "plugins/multivac-rsi-evals-osworld/src/multivac_rsi_evals_osworld",
        root / "plugins/multivac-rsi-evals-wildclaw/src/multivac_rsi_evals_wildclaw",
    ):
        for module in sorted(plugin_dir.glob("*.py")):
            text = module.read_text(encoding="utf-8")
            assert "bridge_limits" not in text, "%s asks for bridge limits" % module.name
            assert "limits=" not in text, "%s asks for relay limits" % module.name


@pytest.mark.skipif(os.geteuid() != 0, reason="a second uid needs root; P0d and P0e measure this on a 0-card unit "
                                              "with the relay's uid and the session's uid really apart")
def test_a_private_bridge_keeps_a_second_uid_out(tmp_path):
    bridge, _ = _bridge(tmp_path, private=True, **ALL)
    try:
        child = os.fork()
        if child == 0:
            code = 0
            try:
                os.setgid(65534)
                os.setuid(65534)
                list(bridge.requests.iterdir())
            except PermissionError:
                code = 7
            except Exception:
                code = 1
            os._exit(code)
        assert os.waitpid(child, 0)[1] >> 8 == 7
    finally:
        bridge.close()


def test_an_endpoint_asks_for_no_limits_by_default(tmp_path, monkeypatch):
    """Every consumer the bridge had before the limits existed goes on unlimited."""
    driver_transport, spec, host, shared, events, made = _endpoint_harness(monkeypatch, tmp_path)
    with driver_transport.budgeted_endpoint(host, spec, {}, shared_root=shared) as endpoint:
        root = shared / endpoint.bridge_root.rsplit("/", 1)[-1]
        assert stat.S_IMODE(root.stat().st_mode) == 0o777
    assert [key for key in made[0] if key.startswith("max_") or key == "response_ttl_s"] == []
    assert events == []
def test_a_full_service_is_a_refusal_with_its_own_name_not_an_upstream_failure(tmp_path):
    """A capacity refusal reaches this path too, and used to leave as 502.

    ``DriverServiceBusy`` is raised by the same guard as
    ``DriverServiceUnavailable``, which this bridge has always answered 409 --
    so the guard is in play on the shared-file path, and with no branch of its
    own the Host's own "every slot is taken" was reported as 502
    ``driver_upstream_failed``. That reads as the provider failing, and it
    hides the one condition that says to raise ``max_concurrent_requests``.

    No ``Retry-After`` travels here: the envelope is a status and a code with
    no headers, so when to come back is the consumer's own policy.
    """
    class _Busy(_Driver):
        def forward_request(self, payload):
            self.received.append(payload)
            raise DriverServiceBusy('driver service is at its request limit', retry_after_s=30.0)

    driver = _Busy()
    bridge, breaches = _bridge(tmp_path, driver=driver, **ALL)
    with bridge:
        request_id = _request(bridge)
        assert _wait(lambda: (bridge.responses / (request_id + ".json")).exists())
        # Read it here: closing the bridge removes the directory it lives in.
        assert _reply(bridge, request_id) == {"status": 429, "code": "driver_service_busy",
                                              "body_b64": ""}
    # The refusal is the Host's own, not a breach of the consumer's limits.
    assert breaches == [] and bridge.limit_breach is None and len(driver.received) == 1


def test_the_bridge_envelope_carries_no_request_identity(tmp_path):
    """The merge-time guard for a refusal this path deliberately does not have.

    ``BudgetedDriverRequests.execute`` mints a fresh identity whenever the
    caller passes none, and this bridge passes none, so
    ``DriverRequestAlreadySent`` cannot arise here however the consumer
    behaves: its branch was unreachable and is gone. The proxy keeps its own,
    where a configured header does give a resend a cause
    (``tests/test_driver_logical_identity.py``).

    If an identity ever does travel in this envelope, the refusal becomes
    reachable and the branch has to come back -- so this clause fails then and
    says so, rather than leaving a duplicate dispatch to be answered 502.
    """
    source = Path(bridge_module.__file__).read_text(encoding="utf-8")
    # The handler, not the word: the comment above the envelope check names this
    # refusal deliberately, to say why there is no branch for it, and a search
    # for the bare name found that explanation and called it the branch.
    assert "except DriverRequestAlreadySent" not in source, (
        "the bridge handles the duplicate-dispatch refusal again: if this envelope now "
        "carries a request identity, that branch is right and this clause should pin "
        "the new key set instead")
    import base64
    bridge, _ = _bridge(tmp_path, **ALL)
    with bridge:
        name = uuid4().hex
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        _place(bridge.requests / (name + ".json"), json.dumps(
            {"authorization": "Bearer scoped", "path": "/v1/chat/completions",
             "body_b64": base64.b64encode(body).decode(), "request_id": name}).encode("utf-8"))
        assert _wait(lambda: (bridge.responses / (name + ".json")).exists())
        assert _reply(bridge, name)["status"] == 400, "a fourth envelope key was accepted"
