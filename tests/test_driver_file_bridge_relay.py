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
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from loopback_ports import spawn_listening_on_a_port_it_owns
from multivac_rsi import driver_file_bridge as bridge_module


def _start_relay(config, *, python_flags=()):
    """The relay, on a port it actually holds.

    Naming a free port and binding it are two steps, and between them the port
    belongs to nobody: see loopback_ports. A relay from another suite took it
    once, and this file's connection-limit test then held two connections
    against a stranger's limit for thirty seconds while its own relay lay dead
    of EADDRINUSE.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def start(port):
        return subprocess.Popen(
            [sys.executable, *python_flags, "-c", bridge_module.TARGET_RELAY_SOURCE,
             str(config), str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def answers(port):
        try:
            # Read the body too: an answer left half-read is a body the relay is
            # still writing when we close, and it pays for that -- see
            # ``_ask_health``.
            with opener.open("http://127.0.0.1:%d/health" % port, timeout=1) as answer:
                answer.read()
                return answer.status == 200
        except OSError:
            return False

    return spawn_listening_on_a_port_it_owns(start, answers, what="relay")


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
    relay, port = _start_relay(config)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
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
    relay, port = _start_relay(config)
    statuses = []
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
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


# -- the relay's own limits, which a consumer asks for ------------------------


def test_the_default_relay_configuration_has_no_limits_in_it():
    """What OSWorld and WildClawBench write: the relay they had before the limits existed."""
    plain = bridge_module.relay_config(root="/bridge", api_key="scoped", operation="/chat/completions",
                                       scope_id="scope-1", timeout_s=10)
    assert set(plain) == {"root", "api_key", "operation", "scope_id", "timeout_s", "max_body_bytes"}
    asked = bridge_module.relay_config(root="/bridge", api_key="scoped", operation="/chat/completions",
                                       scope_id="scope-1", timeout_s=10, limits=True)
    assert {key: asked[key] for key in bridge_module.RELAY_LIMIT_DEFAULTS} == bridge_module.RELAY_LIMIT_DEFAULTS
    narrowed = bridge_module.relay_config(root="/bridge", api_key="scoped", operation="/chat/completions",
                                          scope_id="scope-1", timeout_s=10, limits={"max_connections": 2})
    assert narrowed["max_connections"] == 2 and narrowed["watch_stop"] is True
    for wrong in ({"max_connection": 2}, 7):
        try:
            bridge_module.relay_config(root="/bridge", api_key="scoped", operation="/chat/completions",
                                       scope_id="scope-1", timeout_s=10, limits=wrong)
        except ValueError:
            continue
        raise AssertionError("an unknown relay limit must be refused: %r" % (wrong,))


def _relay(tmp_path, **limits):
    """A relay with no Host bridge behind it; these tests are about the relay itself."""
    root = tmp_path / "bridge"
    for name in ("requests", "claims", "responses"):
        (root / name).mkdir(parents=True)
    config = tmp_path / "relay.json"
    config.write_text(json.dumps(bridge_module.relay_config(
        root=str(root), api_key="scoped", operation="/chat/completions", scope_id="scope-1", timeout_s=2,
        limits=limits or None)), encoding="utf-8")
    relay, port = _start_relay(config, python_flags=("-I",))
    return relay, port, root


def _drip(port, seconds, every_s=0.2):
    """A connection that sends one byte at a time: every byte resets a socket timeout."""
    connection = socket.create_connection(("127.0.0.1", port), timeout=5)
    connection.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n")
    end = time.monotonic() + seconds
    sent = 0
    while time.monotonic() < end:
        try:
            connection.sendall(b"X")
            sent += 1
        except OSError:
            return connection, sent, True
        time.sleep(every_s)
    return connection, sent, False


def test_a_drip_feeding_client_does_not_hold_a_thread_past_the_deadline(tmp_path):
    """A socket timeout is not a deadline: one byte resets it. The relay has a clock."""
    relay, port, _ = _relay(tmp_path, max_connections=4, read_deadline_s=1.0)
    try:
        started = time.monotonic()
        connection, _, closed_on_us = _drip(port, 8.0)
        held = time.monotonic() - started
        if not closed_on_us:  # the peer stopped reading; the next send then fails
            connection.settimeout(3)
            try:
                connection.sendall(b"X" * 4096)
                closed_on_us = connection.recv(1) == b""
            except OSError:
                closed_on_us = True
        connection.close()
    finally:
        relay.terminate()
        relay.wait(timeout=5)
    assert closed_on_us, "the relay kept reading a drip for 8 s against a 1 s deadline"
    assert held < 8.0


#: How long the relay is given to refuse one more connection once we hold what
#: we believe is its limit. This is not a settle window: the refusal is the
#: evidence, and this only bounds how long we wait for it before concluding that
#: we do not hold what we think we do.
_AT_THE_LIMIT_S = 2.0

#: How many times the connections are re-established before giving up. The
#: window is one handler thread ending, so the attempts are independent: this is
#: a bound on bad luck, not a retry loop around a relay that refuses everything.
_HOLD_ATTEMPTS = 5


def _anything_said(connection) -> bytes:
    """Whatever the relay has already sent on this connection, without waiting."""
    connection.setblocking(False)
    try:
        return connection.recv(64)
    except OSError:  # nothing to read
        return b""
    finally:
        connection.setblocking(True)


def _held_against_the_limit(port, how_many):
    """``how_many`` connections, with the relay's own refusal as proof they are held.

    Opening a connection proves nothing about the relay's count. It refuses at
    accept when it has no slot -- 503 and a close that nothing here used to look
    at -- and a ``/health`` request is a connection under the same limit, whose
    handler gives the slot back only once the thread has ended. Measured on
    2026-11-30, the relay's own ledger shows the probe this test makes two lines
    earlier still holding a slot when our second connection arrives --

        SLOT ACQ 40722 free=1     <- the test asks /health
        SLOT ACQ 40724 free=0     <- the first connection we mean to hold
        SLOT REF 40726 free=0     <- the second one, refused
        SLOT REL 40722 free=1     <- the probe lets go, too late

    -- and the relay then sits one *under* its limit, so every later health probe
    is answered 200 for as long as the test cares to wait: 7 to 10 runs in 200
    died that way, and the same window is the likeliest cause of the 11-20 full
    suite failure this file's helpers were written for.

    Nor is a connection that has said nothing a connection the relay has taken:
    the kernel completes the handshake and leaves it in the accept queue, where
    it waits for the relay's loop to come round, and under load that wait can
    outlast any window worth sleeping for. So what is waited for is the thing the
    caller actually needs -- the relay refusing one more -- and a connection of
    ours that turns out to have been refused is dropped and asked again. The
    accepted ones are kept: closing them to start over returns their slots too
    slowly to win the next attempt (measured: five consecutive attempts refused
    that way).
    """
    held: list = []
    turned_away: list = []
    for _ in range(_HOLD_ATTEMPTS):
        while len(held) < how_many:
            connection = socket.create_connection(("127.0.0.1", port), timeout=5)
            connection.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            held.append(connection)
        deadline = time.monotonic() + _AT_THE_LIMIT_S
        refused = False
        while time.monotonic() < deadline:
            if _ask_health(port).startswith(b"HTTP/1.1 503"):
                refused = True
                break
            time.sleep(0.05)
        kept, turned_away = [], []
        for connection in held:
            said = _anything_said(connection)
            if said:
                turned_away.append(said)
                connection.close()  # it never had a slot; there is nothing to give back
            else:
                kept.append(connection)
        held = kept
        if refused and not turned_away:
            return held  # it is over its limit, and these, all still unanswered, are what fill it
        # A 503 with one of ours turned away is not ours filling it: an earlier probe's
        # handler thread can still hold its slot (see above), refuse ours at accept and
        # then refuse the next probe too. The refusal of ours was written before that
        # 503 by the same accept loop, and loopback delivers it at once, so this scan
        # sees it. Replace it and ask again.
    for connection in held:
        connection.close()
    raise AssertionError(
        "the relay did not refuse a connection over its limit while %d were held, in %d "
        "attempts of %.0fs. It turned ours away %r: %s"
        % (how_many, _HOLD_ATTEMPTS, _AT_THE_LIMIT_S, [said[:24] for said in turned_away],
           "something else is holding its slots" if turned_away else
           "so either its limit is not %d, or a connection of ours is still queued" % how_many))


def _ask_health(port) -> bytes:
    """One ``/health`` request on a connection of its own, and the whole answer.

    Read to the end, not to the end of the headers. The relay replies
    ``Connection: close``, so reading to EOF is reading the whole answer and
    waiting for the relay to let go of the connection. Stopping at the blank
    line and closing leaves the relay writing a body into a socket we have
    closed: it dies of ``BrokenPipeError`` in ``reply`` and ``socketserver``
    reports that on a standard error nobody here drains -- observed while
    measuring this file on 2026-11-30. A client that wedges the server it is
    measuring is not measuring it.
    """
    asking = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        asking.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        asking.settimeout(5)
        answer = b""
        while True:
            chunk = asking.recv(4096)
            if not chunk:
                break
            answer += chunk
        return answer
    finally:
        asking.close()


def _stderr_until(relay, needle: str, *, deadline_s: float = 30.0) -> str:
    """What the relay has said so far, once it has said ``needle``.

    The relay answers a refusal before it logs it (``refuse()`` sends the 503,
    then counts and prints), so when the answer arrives the log line is not out
    yet. Terminating into that gap drops it, which is a race in the test and not
    in the relay -- answering first is the right order. Reading with a deadline
    is the same discipline as waiting for the 503 itself: it fails at the
    deadline rather than hanging, and it never asserts on a line that was simply
    still in flight.
    """
    stream = relay.stderr
    os.set_blocking(stream.fileno(), False)
    said, end = b"", time.monotonic() + deadline_s
    try:
        while needle.encode() not in said and time.monotonic() < end:
            try:
                chunk = stream.read()
            except BlockingIOError:
                chunk = None
            if chunk:
                said += chunk
            else:
                time.sleep(0.01)
    finally:
        os.set_blocking(stream.fileno(), True)
    return said.decode(errors="replace")


def test_over_the_connection_limit_the_relay_says_so(tmp_path):
    """A connection dropped in silence cannot be told from a crashed relay."""
    relay, port, _ = _relay(tmp_path, max_connections=2, read_deadline_s=30.0)
    stalled, logged = [], ""
    try:
        # Held, and known to be held: a connection the relay refused at accept
        # looks exactly like one it is holding until someone reads it, and then
        # the relay is one under its limit and never refuses anything. See
        # ``_held_against_the_limit``.
        stalled = _held_against_the_limit(port, 2)
        # Waited for, not slept through. The relay is over its limit once it has
        # accepted both stalled connections, and a 0.5 s sleep stood in for
        # that: under a full suite's load the third connection arrived before
        # the relay had accepted the second one and was answered 200 OK, which
        # failed this test for a reason that had nothing to do with limits.
        # Every answer before the refusal has to be a healthy one, so an
        # over-eager refusal is still caught, and if the refusal never comes
        # this fails at the deadline rather than hanging.
        answer, deadline = b"", time.monotonic() + 30
        while time.monotonic() < deadline:
            answer = _ask_health(port)
            if answer.startswith(b"HTTP/1.1 503"):
                break
            assert answer.startswith(b"HTTP/1.1 200"), answer[:80]
            time.sleep(0.05)
        logged = _stderr_until(relay, "limit of 2")
    finally:
        for held in stalled:
            held.close()
        relay.terminate()
        relay.wait(timeout=5)
        logged += relay.stderr.read().decode(errors="replace")
    assert answer.startswith(b"HTTP/1.1 503"), answer[:80]
    assert b"Retry-After: 1" in answer and b"relay_busy" in answer
    assert "refused" in logged and "limit of 2" in logged


def test_without_limits_the_relay_holds_whatever_arrives(tmp_path):
    """The behaviour every consumer had: no cap, no deadline, no stop marker."""
    relay, port, root = _relay(tmp_path)
    stalled = []
    try:
        for _ in range(12):  # more than the opt-in cap would allow
            held = socket.create_connection(("127.0.0.1", port), timeout=5)
            held.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            stalled.append(held)
        time.sleep(1.5)  # longer than the opt-in deadline's shortest setting
        for held in stalled:
            held.settimeout(0.3)
            try:
                assert held.recv(1) != b"", "a stalled connection was dropped where no deadline was asked for"
            except TimeoutError:
                pass
        # And a stop marker is not read at all, so a request still goes to the directory.
        (root / bridge_module.STOP_MARKER).write_text('{"reason": "x", "fault": "consumer"}', encoding="utf-8")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                         headers={"Authorization": "Bearer scoped",
                                                  "Content-Type": "application/json"})
        try:
            opener.open(request, timeout=10)
            raise AssertionError("no Host bridge is serving, so this cannot succeed")
        except urllib.error.HTTPError as answered:
            assert answered.code == 504, "with no limits the relay waits for its answer, as it always did"
        assert len(list((root / "requests").iterdir())) == 1
    finally:
        for held in stalled:
            held.close()
        relay.terminate()
        relay.wait(timeout=5)


def test_with_the_marker_watched_a_stopped_bridge_answers_at_once(tmp_path):
    relay, port, root = _relay(tmp_path, max_connections=4, read_deadline_s=5.0, watch_stop=True)
    try:
        (root / bridge_module.STOP_MARKER).write_text('{"reason": "byte_limit", "fault": "consumer"}',
                                                      encoding="utf-8")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                         headers={"Authorization": "Bearer scoped",
                                                  "Content-Type": "application/json"})
        started = time.monotonic()
        try:
            opener.open(request, timeout=10)
            raise AssertionError("a stopped bridge serves nothing")
        except urllib.error.HTTPError as answered:
            assert answered.code == 503 and time.monotonic() - started < 2
        assert list((root / "requests").iterdir()) == []
    finally:
        relay.terminate()
        relay.wait(timeout=5)


def test_provider_error_facts_keep_only_short_plain_identifiers():
    import io
    from urllib.error import HTTPError

    from multivac_rsi.agent_driver import upstream_error_facts

    def refusal(body: bytes):
        return HTTPError("http://provider/v1", 403, "Forbidden", {}, io.BytesIO(body))

    assert upstream_error_facts(refusal(b'{"code": "rate_limited", "message": "slow down"}')) == {
        "provider_error_code": "rate_limited"}
    assert upstream_error_facts(refusal(b'{"error": {"code": "has spaces and a key sk-1", "type": "x" }}')) == {
        "provider_error_type": "x"}
    assert upstream_error_facts(refusal(b"<html>Forbidden</html>")) == {}
    assert upstream_error_facts(refusal(b"")) == {}
    assert upstream_error_facts(ValueError("not an HTTP refusal")) == {}


def test_a_port_taken_before_the_relay_binds_it_does_not_become_a_stranger(tmp_path, monkeypatch):
    """The window that let this file talk to another suite's relay for 30 seconds.

    A free port can only be reported, never held: the probe socket is closed
    before the relay binds. Here something takes the port in between *and*
    answers ``/health`` with 200, so a readiness probe is satisfied -- which is
    precisely what another suite's relay did on 2026-11-20, after which
    ``test_over_the_connection_limit_the_relay_says_so`` held two connections
    against a stranger's limit of 32 for thirty seconds while its own relay lay
    dead of EADDRINUSE.

    Without the retry this fails on the first assertion, naming the port, which
    is the whole point: nothing used to assert that the relay we talk to is the
    relay we started.
    """
    import http.server
    import threading

    import loopback_ports

    class Stranger(http.server.BaseHTTPRequestHandler):
        """Another suite's relay, as far as a readiness probe can tell."""

        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "2")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    stranger, stolen = loopback_ports.serve_on_a_port_of_its_own(Stranger)
    threading.Thread(target=stranger.serve_forever, daemon=True).start()
    try:
        honestly_free = loopback_ports.a_free_port
        handed = [stolen]
        monkeypatch.setattr(loopback_ports, "a_free_port",
                            lambda: handed.pop(0) if handed else honestly_free())
        relay, port, _ = _relay(tmp_path, max_connections=2, read_deadline_s=30.0)
        try:
            assert port != stolen, "the relay was handed a port another process answers on"
            assert relay.poll() is None, "our relay is dead, so something else is answering"
            assert _ask_health(port).startswith(b"HTTP/1.1 200")
            # And the limit it enforces is its own, which is what the test above
            # means to measure: two held connections, then a refusal.
            held = _held_against_the_limit(port, 2)
            try:
                deadline = time.monotonic() + 30
                answer = b""
                while time.monotonic() < deadline:
                    answer = _ask_health(port)
                    if answer.startswith(b"HTTP/1.1 503"):
                        break
                    time.sleep(0.05)
                assert answer.startswith(b"HTTP/1.1 503"), answer[:80]
            finally:
                for connection in held:
                    connection.close()
        finally:
            relay.terminate()
            relay.wait(timeout=5)
    finally:
        stranger.shutdown()
