"""Loopback ports for tests, without the window between naming one and binding it.

Measured on 2026-11-20. ``test_over_the_connection_limit_the_relay_says_so``
failed in a full suite while five suites ran on the same host. Its helper did
this:

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]      # and the socket is closed here

so the port was ownerless between the kernel naming it and the relay binding it.
Another suite's relay took it in that window. The readiness probe was answered
by *that* relay, the two connections the test meant to hold were held against
its limit of 32 rather than 2, and every health probe was correctly answered
200 until the test gave up thirty seconds later. The relay under test was dead
the whole time with ``OSError: [Errno 98] Address already in use``, and nothing
looked.

The window cannot be closed by holding the socket, because the child has to
bind the same port; and handing the child a bound socket would mean changing
what the relay accepts, which is shipped to consumers. So the loss is detected
and retried instead, a bounded number of times, and the failure says how many.
Tests that want a port nobody answers on, and in-process servers that can bind
port 0 themselves, have no window at all -- see the other two helpers.
"""
from __future__ import annotations

import contextlib
import http.server
import socket
import time

#: How many lost ports a spawn helper puts up with before it gives up. Losing
#: one is contention; losing five in a row is something else, and the caller
#: should hear about it rather than retry forever.
ATTEMPTS = 5

#: How long a child is watched after it first answers, to catch the case where
#: the answer came from the process that stole the port and ours is about to
#: die of EADDRINUSE. This is a settle check, not a proof of ownership: the only
#: proof would be the child reporting the port it bound.
SETTLE_S = 0.25


def a_free_port() -> int:
    """A port the kernel has just said was free -- and nothing more than that.

    The socket is closed before this returns, so the answer is already history:
    it says nothing about who holds the port by the time the caller binds it.
    Use this only where losing the race is harmless. Anything that goes on to
    bind the port should use ``spawn_listening_on_a_port_it_owns``, and anything
    that wants a port to stay quiet should use ``a_port_nothing_listens_on``.
    """
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def a_port_nothing_listens_on():
    """A port that refuses every connection for as long as the block runs.

    A test that wants an unreachable endpoint cannot get one by taking a free
    port and closing the socket: on a busy host another process binds it and the
    endpoint becomes reachable. That is the same window with the opposite
    symptom, and the test then fails -- or, worse, passes for the wrong reason.

    A socket that is bound and never listens refuses connections exactly as a
    closed port does, and while it is held nobody else can take it.
    """
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        yield int(reserved.getsockname()[1])


def serve_on_a_port_of_its_own(handler, server_class=http.server.HTTPServer):
    """An in-process server with no window at all: it binds port 0 itself.

    Returns ``(server, port)``. Prefer this to choosing a port and handing it to
    the constructor, which reintroduces the window for no reason.
    """
    server = server_class(("127.0.0.1", 0), handler)
    return server, int(server.server_port)


def _its_last_words(process) -> str:
    """Whatever the child said before it died, for the failure message."""
    if process.stderr is None:
        return ""
    try:
        said = process.stderr.read().decode(errors="replace").strip().splitlines()
    except (OSError, ValueError):
        return ""
    return said[-1] if said else ""


def _stop(process) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except Exception:  # noqa: BLE001 -- a child that will not go is not this helper's problem
        process.kill()


def spawn_listening_on_a_port_it_owns(start, answers, *, attempts=ATTEMPTS,
                                      ready_timeout_s=10.0, what="server"):
    """Start a child that binds a loopback port, on a port it really has.

    ``start(port)`` starts the child and returns the ``Popen``; ``answers(port)``
    says whether the thing on that port is serving yet. Returns
    ``(process, port)``.

    A child that dies before it answers is assumed to have lost the port -- that
    is what losing it looks like -- so another port is tried. A child that stays
    alive and never answers is a different bug and is reported as itself.
    """
    lost = []
    for _ in range(attempts):
        port = a_free_port()
        process = start(port)
        deadline = time.monotonic() + ready_timeout_s
        serving = False
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            if answers(port):
                # It answered -- but if the answer came from whoever took the
                # port, ours is about to die. Watch it for a moment.
                settle = time.monotonic() + SETTLE_S
                while time.monotonic() < settle and process.poll() is None:
                    time.sleep(0.02)
                serving = process.poll() is None
                break
            time.sleep(0.05)
        if serving:
            return process, port
        if process.poll() is None:
            _stop(process)
            raise AssertionError(
                "the %s on port %d stayed alive but never answered within %.0fs, so "
                "this is not a port someone took from us" % (what, port, ready_timeout_s))
        lost.append((port, _its_last_words(process)))
    raise AssertionError(
        "the %s could not keep a loopback port: %d attempt(s), ports %s, each taken "
        "between the kernel naming it free and the %s binding it. The last one said: "
        "%s. On a host running several suites at once this is contention; it is also "
        "exactly how a test ends up talking to someone else's server."
        % (what, attempts, [port for port, _ in lost], what,
           lost[-1][1] if lost else "nothing"))
