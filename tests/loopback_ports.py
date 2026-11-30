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

Detecting it by watching the child for a moment is not enough, and cost five
candidate suites by 2026-11-29: a child slower to die of ``EADDRINUSE`` than the
settle window reads as serving, so the stranger's port is handed back as ours
and the first assertion of the test that asked for it fails. Linux says who
holds a listening socket -- ``/proc/net/tcp`` gives the inode, ``/proc/<pid>/fd``
says whose it is -- so ownership is proved instead of estimated. See
``who_listens_on``; the settle window remains only for a host that publishes no
such answer.
Tests that want a port nobody answers on, and in-process servers that can bind
port 0 themselves, have no window at all -- see the other two helpers.
"""
from __future__ import annotations

import contextlib
import http.server
import os
import socket
import time

#: How many lost ports a spawn helper puts up with before it gives up. Losing
#: one is contention; losing five in a row is something else, and the caller
#: should hear about it rather than retry forever.
ATTEMPTS = 5

#: How long a child is watched after it first answers, on a host where ownership
#: cannot be established at all. A settle check is not a proof: a child slower to
#: die of EADDRINUSE than this window reads as serving, which is how this file's
#: own test failed twice in a full suite and 1 run in 6 alone (measured
#: 2026-11-29, candidate c2d8f4c7). Where ``/proc`` answers, ``who_listens_on``
#: proves ownership instead and this window is never used.
SETTLE_S = 0.25

#: Linux publishes every listening socket in ``/proc/net/tcp`` and every open file
#: in ``/proc/<pid>/fd``; together they say *which process* holds a port. That is
#: the proof the settle check cannot give, and it needs no permission beyond our
#: own descendants: a listening socket none of our pids holds belongs to someone
#: else, whoever that is and whether or not we may look at them.
_PROC = "/proc"

#: ``0A`` in the ``st`` column of ``/proc/net/tcp`` is TCP_LISTEN.
_LISTEN = "0A"

#: What :func:`who_listens_on` can say about a port.
OURS, A_STRANGER, NOBODY, CANNOT_TELL = "ours", "a stranger", "nobody", "cannot tell"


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


def _listening_inodes(port: int) -> set[int]:
    """The socket inodes of every socket listening on ``port``, from ``/proc/net``.

    Any local address counts. A listener on ``0.0.0.0:port`` holds the port
    against our child's ``127.0.0.1:port`` just as surely as one bound to
    loopback does, so for this question it is the same stranger.
    """
    inodes: set[int] = set()
    for table in ("tcp", "tcp6"):
        try:
            with open("%s/net/%s" % (_PROC, table), "rb") as published:
                rows = published.read().decode("ascii", "replace").splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            column = row.split()
            if len(column) < 10 or column[3] != _LISTEN:
                continue
            local = column[1].rsplit(":", 1)
            try:
                if len(local) == 2 and int(local[1], 16) == port:
                    inodes.add(int(column[9]))
            except ValueError:
                continue
    return inodes


def _the_family_of(pid: int) -> set[int]:
    """``pid`` and every process below it, as ``/proc`` sees the tree now.

    A child that forks -- sshd, a shell wrapper -- holds the port in a
    descendant, and the port is still ours.
    """
    below: dict[int, set[int]] = {}
    try:
        entries = os.listdir(_PROC)
    except OSError:
        return {pid}
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open("%s/%s/stat" % (_PROC, entry), "rb") as stat:
                # The command name is parenthesised and may contain spaces.
                column = stat.read().decode("ascii", "replace").rsplit(")", 1)[-1].split()
            below.setdefault(int(column[1]), set()).add(int(entry))
        except (OSError, ValueError, IndexError):
            continue
    family, frontier = {pid}, [pid]
    while frontier:
        for child in below.get(frontier.pop(), ()):
            if child not in family:
                family.add(child)
                frontier.append(child)
    return family


def _the_sockets_of(pids) -> set[str]:
    """The socket links ``pids`` have open, as ``/proc`` names them."""
    open_now: set[str] = set()
    for pid in pids:
        try:
            descriptors = os.listdir("%s/%d/fd" % (_PROC, pid))
        except OSError:
            continue  # it exited, or it is not ours to read -- either way not an answer
        for descriptor in descriptors:
            try:
                link = os.readlink("%s/%d/fd/%s" % (_PROC, pid, descriptor))
            except OSError:
                continue
            if link.startswith("socket:["):
                open_now.add(link)
    return open_now


def who_listens_on(port: int, process) -> str:
    """Whether the thing listening on ``port`` is ``process`` or a stranger.

    ``OURS`` and ``A_STRANGER`` are both proofs: the listening sockets on that
    port either are all open in our child's family or are not. ``NOBODY`` means
    nothing is listening yet, and ``CANNOT_TELL`` that this host does not publish
    the answer. Being wrong the safe way costs an attempt; being wrong the other
    way is a test talking to someone else's server, which is what this module
    exists to prevent.

    *All* of them, not one of them: with ``SO_REUSEPORT`` our child and a
    stranger can listen on the same port at the same time, and then a socket of
    ours proves nothing about who answered. One listener we cannot account for
    makes the port no use to us, whoever else is on it.
    """
    inodes = _listening_inodes(port)
    if not inodes:
        try:
            os.stat("%s/net/tcp" % _PROC)
        except OSError:
            return CANNOT_TELL
        return NOBODY
    listening = {"socket:[%d]" % inode for inode in inodes}
    return OURS if listening <= _the_sockets_of(_the_family_of(process.pid)) else A_STRANGER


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


#: What one attempt came to.
_SERVING, _LOST, _NEVER_ANSWERED = "serving", "lost", "never answered"

#: Said of an attempt that ran out of time while something was answering on a
#: port ``/proc/net/tcp`` attributed to nobody. On Linux that is this module's
#: own reading of the table failing, not a port race, and it must not read as a
#: hung child.
_UNATTRIBUTED = "unattributed"


def _last_words_once_it_lets_go(process, deadline) -> str:
    """Wait for a child that has lost the port to die of it, so we can quote it.

    It cannot have the port, so it is already on its way out with ``Address
    already in use``; the failure message is worth the wait. One that will not
    go is stopped, and says whatever it has said by then.
    """
    while time.monotonic() < deadline and process.poll() is None:
        time.sleep(0.02)
    if process.poll() is None:
        _stop(process)
    return _its_last_words(process)


def _one_attempt(process, answers, port, ready_timeout_s):
    """Watch one child until it owns the port, loses it, or runs out of time.

    A port nothing is listening on yet is a reason to look again, never a reason
    to accept an answer: a stranger that binds after the table was read and
    answers before the next read is the very race this module is about, and
    falling back to the settle window there would keep it alive on the host where
    the proof is available. Only a host that publishes no answer at all gets the
    old weaker test.
    """
    deadline = time.monotonic() + ready_timeout_s
    answered_by_nobody = False
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return _LOST, _its_last_words(process)  # dying is what losing the port looks like
        holder = who_listens_on(port, process)
        if holder == A_STRANGER:
            return _LOST, _last_words_once_it_lets_go(process, deadline)
        if holder == OURS and answers(port):
            return _SERVING, ""
        if holder == CANNOT_TELL and answers(port):
            # Nothing here can say who holds the port. Fall back to the settle
            # check, this helper's old and weaker test, and only here.
            settle = time.monotonic() + SETTLE_S
            while time.monotonic() < settle and process.poll() is None:
                time.sleep(0.02)
            if process.poll() is None:
                return _SERVING, ""
            return _LOST, _its_last_words(process)
        if holder == NOBODY and answers(port):
            # Something answered on a port the table attributes to no one: a
            # listener that arrived since the last read, or a table we are
            # misreading. Look again -- and remember, so that running out of
            # time says which of the two it was.
            answered_by_nobody = True
        time.sleep(0.05)
    if process.poll() is None:
        return _NEVER_ANSWERED, _UNATTRIBUTED if answered_by_nobody else ""
    return _LOST, _its_last_words(process)


def spawn_listening_on_a_port_it_owns(start, answers, *, attempts=ATTEMPTS,
                                      ready_timeout_s=10.0, what="server"):
    """Start a child that binds a loopback port, on a port it really has.

    ``start(port)`` starts the child and returns the ``Popen``; ``answers(port)``
    says whether the thing on that port is serving yet. Returns
    ``(process, port)``.

    An answer is not accepted until the listening socket on that port is proved
    to belong to the child's own family (see :func:`who_listens_on`); a port a
    stranger holds is given up at once, whether or not our child has yet noticed
    and died. A child that dies before it answers is assumed to have lost the
    port -- that is what losing it looks like -- so another port is tried. A
    child that stays alive and never answers is a different bug and is reported
    as itself.
    """
    lost = []
    for _ in range(attempts):
        port = a_free_port()
        process = start(port)
        outcome, said = _one_attempt(process, answers, port, ready_timeout_s)
        if outcome == _SERVING:
            return process, port
        if outcome == _NEVER_ANSWERED:
            _stop(process)
            if said == _UNATTRIBUTED:
                raise AssertionError(
                    "something answered on port %d for %.0fs while /proc/net/tcp attributed "
                    "the port to nobody, so this helper could not tell whether the %s had it. "
                    "That is a listening socket this module cannot read, not a port race: fix "
                    "_listening_inodes rather than this test" % (port, ready_timeout_s, what))
            raise AssertionError(
                "the %s on port %d stayed alive but never answered within %.0fs, so "
                "this is not a port someone took from us" % (what, port, ready_timeout_s))
        lost.append((port, said))
    raise AssertionError(
        "the %s could not keep a loopback port: %d attempt(s), ports %s, each taken "
        "between the kernel naming it free and the %s binding it. The last one said: "
        "%s. On a host running several suites at once this is contention; it is also "
        "exactly how a test ends up talking to someone else's server."
        % (what, attempts, [port for port, _ in lost], what,
           lost[-1][1] if lost else "nothing"))
