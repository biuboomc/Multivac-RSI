"""The helpers in ``loopback_ports``, and the window they exist to close.

Every test here was written against a measured failure: on 2026-11-20 a full
suite's ``test_over_the_connection_limit_the_relay_says_so`` spent thirty
seconds talking to another suite's relay, because a port was chosen, released,
taken by someone else, and then bound by nobody we started. Nothing in the tree
asserted anything about that window, which is why it survived as "flaky".
"""
from __future__ import annotations

import errno
import http.server
import os
import socket
import subprocess
import sys
import threading

import pytest

from loopback_ports import (A_STRANGER, ATTEMPTS, NOBODY, OURS, a_free_port,
                            a_port_nothing_listens_on, serve_on_a_port_of_its_own,
                            spawn_listening_on_a_port_it_owns, who_listens_on)


class _Stranger(http.server.BaseHTTPRequestHandler):
    """Someone else's server: it answers, so a readiness probe is satisfied."""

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


def _answers(port) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1) as asking:
            asking.sendall(b"GET /health HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n")
            return asking.recv(32).startswith(b"HTTP/1.1 200")
    except OSError:
        return False


def _a_stranger_on_a_port():
    server, port = serve_on_a_port_of_its_own(_Stranger)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, port


def _serves(port):
    """A child that binds the port it is given and answers /health."""
    source = (
        "import http.server,sys\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    protocol_version='HTTP/1.1'\n"
        "    def do_GET(s):\n"
        "        s.send_response(200);s.send_header('Content-Length','2')\n"
        "        s.send_header('Connection','close');s.end_headers();s.wfile.write(b'ok')\n"
        "    def log_message(s,*a):pass\n"
        "http.server.HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()\n")
    return subprocess.Popen([sys.executable, "-c", source, str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def test_a_port_taken_between_naming_it_and_binding_it_is_retried(monkeypatch):
    """The fix: lose the port, try another, rather than talk to whoever has it."""
    stranger, stolen = _a_stranger_on_a_port()
    try:
        import loopback_ports

        honestly_free = loopback_ports.a_free_port
        handed = [stolen]
        monkeypatch.setattr(loopback_ports, "a_free_port",
                            lambda: handed.pop(0) if handed else honestly_free())
        child, port = spawn_listening_on_a_port_it_owns(_serves, _answers, what="stub server")
        try:
            assert port != stolen, "we were handed the port someone else holds"
            assert child.poll() is None, "our child is dead, so the answer came from elsewhere"
            assert _answers(port)
        finally:
            child.terminate()
            child.wait(timeout=5)
    finally:
        stranger.shutdown()


def test_a_port_someone_else_answers_on_is_never_ours_however_long_our_child_lives(monkeypatch):
    """The same loss as above with the timing taken out of it.

    The test above depends on our child dying of EADDRINUSE promptly enough to
    be noticed, and when it did not -- twice in a full suite, 1 run in 6 alone
    on 2026-11-29 -- the stranger's port came back as ours. Here the child never
    binds anything and never dies, so no amount of watching can tell the two
    apart: only asking who holds the port can. Nothing may come back with the
    stolen port on it, and nothing may blame our child for the stranger's.
    """
    def never_binds(port):
        return subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    stranger, stolen = _a_stranger_on_a_port()
    try:
        import loopback_ports

        honestly_free = loopback_ports.a_free_port
        handed = [stolen]
        monkeypatch.setattr(loopback_ports, "a_free_port",
                            lambda: handed.pop(0) if handed else honestly_free())
        with pytest.raises(AssertionError) as refused:
            spawn_listening_on_a_port_it_owns(never_binds, _answers, attempts=2,
                                              ready_timeout_s=1, what="stub server")
        said = str(refused.value)
        assert "never answered" in said, said
        assert str(stolen) not in said, "the stranger's port was taken for our child's: " + said
    finally:
        stranger.shutdown()


@pytest.mark.skipif(not os.path.exists("/proc/net/tcp"),
                    reason="this host does not publish which process holds a listening socket")
def test_the_port_is_attributed_to_the_process_that_actually_holds_it():
    """Both directions of the proof, so a misread /proc table cannot pass quietly.

    Without this, ``who_listens_on`` could stop recognising our own child -- a
    column that moved, a table that is no longer there -- and every caller would
    fall back to the settle window with nothing saying so.
    """
    idle = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"])
    stranger, held_here = _a_stranger_on_a_port()
    try:
        assert who_listens_on(held_here, idle) == A_STRANGER
        with a_port_nothing_listens_on() as quiet:
            assert who_listens_on(quiet, idle) == NOBODY
        child, mine = spawn_listening_on_a_port_it_owns(_serves, _answers, what="stub server")
        try:
            assert who_listens_on(mine, child) == OURS
        finally:
            child.terminate()
            child.wait(timeout=5)
    finally:
        stranger.shutdown()
        idle.terminate()
        idle.wait(timeout=5)


@pytest.mark.skipif(not os.path.exists("/proc/net/tcp"),
                    reason="this host does not publish which process holds a listening socket")
def test_a_listener_that_appears_after_the_table_was_read_is_still_a_stranger(monkeypatch):
    """The narrow form of the same race, which a settle window would still lose.

    The table is read, *then* the stranger binds, *then* it answers: in between,
    ``/proc/net/tcp`` says nobody is listening. An answer there has to mean look
    again -- the next read settles it -- because falling back to the settle
    window would leave the original race alive with a shorter window and the
    same shape. The first read is stubbed empty to put the test on that side of
    it rather than hoping to land there.
    """
    def never_binds(port):
        return subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    stranger, stolen = _a_stranger_on_a_port()
    try:
        import loopback_ports

        honestly = loopback_ports._listening_inodes
        first = [set()]
        monkeypatch.setattr(loopback_ports, "_listening_inodes",
                            lambda port: first.pop(0) if first else honestly(port))
        honestly_free = loopback_ports.a_free_port
        handed = [stolen]
        monkeypatch.setattr(loopback_ports, "a_free_port",
                            lambda: handed.pop(0) if handed else honestly_free())
        with pytest.raises(AssertionError) as refused:
            spawn_listening_on_a_port_it_owns(never_binds, _answers, attempts=1,
                                              ready_timeout_s=2, what="stub server")
        said = str(refused.value)
        assert "could not keep a loopback port" in said, said
        assert str(stolen) in said, said
    finally:
        stranger.shutdown()


@pytest.mark.skipif(not os.path.exists("/proc/net/tcp"),
                    reason="this host does not publish which process holds a listening socket")
def test_a_port_two_processes_listen_on_is_not_ours_because_one_of_them_is(monkeypatch):
    """``SO_REUSEPORT``: our child and a stranger can hold one port at the same time.

    A socket of ours then says nothing about who answered, so one listener we
    cannot account for is enough to give the port up. The two inodes are put in
    front of ``who_listens_on`` directly, because asking the kernel for a shared
    port would be testing ``SO_REUSEPORT`` rather than this predicate.
    """
    stranger, elsewhere = _a_stranger_on_a_port()
    try:
        import loopback_ports

        child, mine = spawn_listening_on_a_port_it_owns(_serves, _answers, what="stub server")
        try:
            assert who_listens_on(mine, child) == OURS
            both = (loopback_ports._listening_inodes(mine)
                    | loopback_ports._listening_inodes(elsewhere))
            assert len(both) > 1, both
            monkeypatch.setattr(loopback_ports, "_listening_inodes", lambda port: both)
            assert who_listens_on(mine, child) == A_STRANGER
        finally:
            child.terminate()
            child.wait(timeout=5)
    finally:
        stranger.shutdown()


def test_when_the_port_is_taken_every_time_the_failure_says_how_often_it_tried(monkeypatch):
    """Giving up has to be legible, or 'flaky' is all anyone will ever see."""
    stranger, stolen = _a_stranger_on_a_port()
    try:
        import loopback_ports

        monkeypatch.setattr(loopback_ports, "a_free_port", lambda: stolen)
        with pytest.raises(AssertionError) as refused:
            spawn_listening_on_a_port_it_owns(_serves, _answers, attempts=3,
                                              what="stub server")
        said = str(refused.value)
        assert "3 attempt(s)" in said, said
        assert str(stolen) in said, said
        assert "Address already in use" in said, said
    finally:
        stranger.shutdown()


def test_a_child_that_lives_but_never_answers_is_not_called_a_port_race():
    """The other branch: a hung server is its own bug and should read as one."""
    def sleeps(port):
        return subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    with pytest.raises(AssertionError, match="never answered"):
        spawn_listening_on_a_port_it_owns(sleeps, _answers, ready_timeout_s=1,
                                          what="stub server")


def test_a_reserved_port_refuses_connections_and_nobody_can_take_it():
    """What a test needs when it wants an endpoint that is genuinely not there.

    Choosing a port and closing the socket does not give that: another suite
    binds it and the endpoint becomes reachable, so the test either fails or --
    worse -- passes while measuring nothing. A bound socket that never listens
    refuses connections exactly as a closed port does.
    """
    with a_port_nothing_listens_on() as port:
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=2)
        with socket.socket() as rival:
            with pytest.raises(OSError) as collision:
                rival.bind(("127.0.0.1", port))
            assert collision.value.errno == errno.EADDRINUSE


def test_an_in_process_server_binds_its_own_port_with_no_window_at_all():
    server, port = serve_on_a_port_of_its_own(_Stranger)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert port == server.server_port
        assert _answers(port)
    finally:
        server.shutdown()


def test_the_retry_budget_is_small_enough_to_notice_and_big_enough_to_help():
    """A bound, not a loop: five lost ports in a row is news, not weather."""
    assert 2 <= ATTEMPTS <= 10


def test_a_free_port_still_exists_for_the_cases_that_never_bind():
    """It is honest about what it is -- a number, not a reservation."""
    port = a_free_port()
    assert 1024 < port < 65536
    assert "already history" in a_free_port.__doc__
