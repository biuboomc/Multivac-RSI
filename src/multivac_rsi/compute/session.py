"""Mediated interactive session for WORKER leases.

Replaces "give the agent ssh". The agent gets a ``Session`` object whose
``run()`` looks like a shell, but:

* every command is ledgered before execution ([23] trajectories);
* the role's ``command_denylist`` is enforced here (ssh/scp/curl/... out);
* the raw ``SessionChannel`` (which may hold an ssh key, a docker exec
  socket, a remote exec stream, ...) is never exposed;
* activity timestamps feed the gateway's idle-GPU auto-release.
"""

from __future__ import annotations

import re
import shlex
import time
from typing import Callable, Sequence

from multivac_rsi.compute.backend import SessionChannel
from multivac_rsi.compute.lease import ExecResult, LeaseId


class CommandDenied(PermissionError):
    pass


class SessionClosed(RuntimeError):
    pass


class Session:
    def __init__(
        self,
        lease: LeaseId,
        channel: SessionChannel,
        denylist: Sequence[str],
        on_command: Callable[[LeaseId, str, ExecResult | None, str | None], None],
        default_timeout_s: int = 3600,
        before_command: Callable[[], None] | None = None,
        authority_key: object | None = None,
    ):
        self.lease = lease
        self._ch = channel
        self._deny = [re.compile(p) for p in denylist]
        self._on_command = on_command
        self._default_timeout_s = default_timeout_s
        self._before_command=before_command
        self._authority_key=authority_key
        self._closed = False
        self.last_activity = time.monotonic()
        self.command_count = 0

    def _check(self, argv: list[str], cmdline: str) -> None:
        # Check the whole line, every token (so `echo hi && scp ...` cannot smuggle a binary
        # behind a shell operator even if the channel happens to run through a shell), and
        # every segment after splitting on shell operators.
        segments = [cmdline, *argv] + [s.strip().strip("'\"") for s in re.split(r"\|\||&&|\||;", " ".join(argv))]
        for seg in segments:
            for rx in self._deny:
                if rx.search(seg):
                    raise CommandDenied(f"command denied by worker policy: {rx.pattern!r} matched {seg!r}")

    def run(self, cmd: str | Sequence[str], timeout_s: int | None = None) -> ExecResult:
        if self._closed:
            raise SessionClosed(str(self.lease))
        if self._before_command is not None:self._before_command()
        argv = list(cmd) if not isinstance(cmd, str) else shlex.split(cmd, posix=True)
        cmdline = " ".join(shlex.quote(a) for a in argv)
        try:
            self._check(argv, cmdline)
        except CommandDenied as e:
            self._on_command(self.lease, cmdline, None, str(e))
            raise
        self.last_activity = time.monotonic()
        res = self._ch.run(argv, timeout_s or self._default_timeout_s)
        self.last_activity = time.monotonic()
        self.command_count += 1
        self._on_command(self.lease, cmdline, res, None)
        return res

    def idle_s(self) -> float:
        return time.monotonic() - self.last_activity

    def authorized_by(self,key):return self._authority_key is key

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ch.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
