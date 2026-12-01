"""Adapter-held SSH SessionChannel (keys never enter the agent workspace).

Remote SSH-backed interactive workers attach like::

    multivac-rsi connect <lease_id>   # gate → Session → SshSessionChannel.run

The Host/adapter keeps the private key under a **host-only** directory (or in
memory). ``Session`` wraps this channel and enforces ``command_denylist``.

This box may not resolve ``cluster.example``; smoke the real SSH path from the
control-host control plane / Mac. Mock interactive stays unit-confined via
``LocalProcessBackend.open_channel`` / ``MockRjobBackend.open_channel``.

Hold worker reference (DO NOT delete until PM/Dean say)::

    META=rsi-connect-hold-20260917-153609-70634649
    REPL=rsi-connect-hold-20260917-153609-70634649-vtjd7
    SSH=rsi-connect-hold-20260917-153609-70634649-vtjd7.account+root.ailab-project.pod@cluster.example
"""

from __future__ import annotations

import os
import json
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from multivac_rsi.compute.lease import ExecResult


def _transport_environment():
    """OpenSSH startup environment only; never inherit provider/scheduler keys."""
    names = ['PATH', 'HOME', 'USER', 'LANG', 'LC_ALL']
    if os.name == 'nt':
        names.extend(['SYSTEMROOT', 'WINDIR', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH',
            'APPDATA', 'LOCALAPPDATA', 'PROGRAMDATA', 'TEMP', 'TMP'])
    return {name: os.environ[name] for name in names if name in os.environ}


# ssh reports its own connection failures as 255 and reports them before the
# remote command can start, so repeating one of these cannot repeat a side
# effect. The failures that need a person -- a refused key, an unknown host
# key -- are left out on purpose: retrying those only wastes the wall.
_CONNECT_PHASE_FAILURES = (
    "ssh: connect to host",
    "connection refused",
    "connection timed out",
    "no route to host",
    "network is unreachable",
    "kex_exchange_identification",
    "banner exchange",
    "temporary failure in name resolution",
    "ssh: handshake failed",
)


def _never_reached_the_remote_command(result: ExecResult) -> bool:
    """True when ssh never established the session, so nothing ran remotely."""
    if result.exit_code != 255 or result.stdout:
        return False
    lowered = result.stderr.lower()
    if any(signature in lowered for signature in _CONNECT_PHASE_FAILURES):
        return True
    return "i/o timeout" in lowered and any(
        marker in lowered for marker in ("dial ", "connection failed", "handshake", "ssh:")
    )


@dataclass
class SshTarget:
    """Public addressing + Host-held auth material for one lease channel."""

    host: str
    user: str
    port: int = 22
    # Absolute path on the *Host* to a private key file. Never under agent workspace.
    identity_file: Path | None = None
    # Optional in-memory PEM; written to a Host-only temp file for OpenSSH, then wiped.
    identity_pem: str | None = None
    extra_ssh_args: tuple[str, ...] = ()
    strict_host_key_checking: bool = False
    # Seconds OpenSSH may spend establishing the session. The cluster's own
    # documented value; without it a connect that never completes spends the
    # caller's entire wall before anything reports a failure.
    connect_timeout_s: int = 45
    # Unanswered keepalives before OpenSSH declares the peer dead. This is the
    # only liveness signal a tunnel has, since it carries no command whose
    # deadline could expire.
    keepalive_interval_s: int = 30
    keepalive_max_misses: int = 6
    # Retries for failures that prove the remote command never started.
    connect_retries: int = 2
    # Seconds the remote command may produce nothing before the channel asks
    # whether it is still working. 0 keeps the historical behaviour: the wall is
    # the only deadline. Keepalives cannot stand in for this -- the pod whose
    # login shell wedged in run opus5-20261101c answered every keepalive for
    # 4h24m while its application made no progress and it held an H200 -- so
    # progress has to be observed above the transport, as bytes arriving from
    # the command itself.
    inactivity_timeout_s: int = 0
    # Consecutive inactivity windows a ``liveness`` probe may fail to answer
    # before the deadline is applied without it. A probe that cannot report
    # must not disable the deadline forever, and must not condemn a working
    # command on its first stumble either.
    inactivity_unknown_limit: int = 3


@dataclass
class SshSessionChannel:
    """SessionChannel that runs each command as ``ssh … -- argv`` with adapter key.

    Never returns key material. ``close()`` wipes any temp identity file created
    from ``identity_pem``.
    """

    target: SshTarget
    # Out-of-band observation of the lease behind this channel, consulted only
    # when the command has gone quiet for ``inactivity_timeout_s``. True: work
    # is in flight, so the quiet is legitimate and the clock restarts. False:
    # the device is idle, so the command is wedged and ssh is killed. None or a
    # raised exception: no observation, which is not a verdict.
    liveness: object | None = None
    _temp_identity: Path | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def _ensure_identity(self) -> Path | None:
        if self.target.identity_file is not None:
            p = Path(self.target.identity_file)
            if not p.is_file():
                raise FileNotFoundError(f"SSH identity not found on Host: {p}")
            return p
        if self.target.identity_pem:
            if self._temp_identity is None:
                fd, name = tempfile.mkstemp(prefix="multivac-rsi-ssh-id-", suffix=".pem")
                os.close(fd)
                path = Path(name)
                path.write_text(self.target.identity_pem, encoding="utf-8")
                os.chmod(path, 0o600)
                self._temp_identity = path
            return self._temp_identity
        return None

    def _ssh_base(self) -> list[str]:
        ssh = shutil.which("ssh")
        if not ssh:
            raise RuntimeError("ssh binary not found on Host PATH")
        argv = [
            ssh,
            "-p",
            str(self.target.port),
            "-o",
            "BatchMode=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            f"StrictHostKeyChecking={'yes' if self.target.strict_host_key_checking else 'no'}",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "-o",
            f"ConnectTimeout={max(1, int(self.target.connect_timeout_s))}",
            "-o",
            f"ServerAliveInterval={max(1, int(self.target.keepalive_interval_s))}",
            "-o",
            f"ServerAliveCountMax={max(1, int(self.target.keepalive_max_misses))}",
        ]
        ident = self._ensure_identity()
        if ident is not None:
            argv.extend(["-i", str(ident)])
        argv.extend(self.target.extra_ssh_args)
        argv.append(f"{self.target.user}@{self.target.host}")
        return argv

    def run(self, argv: list[str], timeout_s: int, *, stdin_text: str | None = None) -> ExecResult:
        """Run one command, retrying only failures that prove nothing ran remotely.

        The retries stay inside ``timeout_s``: a caller that asked for a wall of
        N seconds still gets an answer within N seconds, because a retry spends
        what the previous attempt left rather than starting a fresh budget.
        """
        if self._closed:
            raise RuntimeError("SshSessionChannel is closed")
        if not argv:
            raise ValueError("SshSessionChannel.run requires non-empty argv")
        wall = max(1, int(timeout_s))
        deadline = time.monotonic() + wall
        result = self._attempt(argv, wall, stdin_text)
        for attempt in range(1, max(0, int(self.target.connect_retries)) + 1):
            if not _never_reached_the_remote_command(result):
                return result
            pause = min(2.0 * attempt, max(0.0, deadline - time.monotonic()))
            if pause:
                time.sleep(pause)
            left = int(deadline - time.monotonic())
            if left < 1:
                return result  # the caller's wall is spent; report the last failure
            result = self._attempt(argv, left, stdin_text)
        return result

    def _attempt(self, argv: list[str], timeout_s: int, stdin_text: str | None) -> ExecResult:
        # OpenSSH runs the remote command via the login shell (``shell -c``).
        # Pass a *single* remotely-safe command string so nested quotes survive.
        remote = " ".join(shlex.quote(a) for a in argv)
        cmd = self._ssh_base() + [remote]
        if int(self.target.inactivity_timeout_s or 0) > 0:
            return self._attempt_watched(cmd, timeout_s, stdin_text)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                input=stdin_text,
                timeout=max(1, int(timeout_s)),
                env=_transport_environment(),
            )
            return ExecResult(
                exit_code=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                duration_s=time.monotonic() - t0,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as e:
            out = ""
            err = f"ssh timed out after {timeout_s}s"
            if isinstance(e.stdout, str):
                out = e.stdout
            elif e.stdout:
                out = e.stdout.decode("utf-8", "replace")
            if isinstance(e.stderr, str):
                err = e.stderr or err
            elif e.stderr:
                err = e.stderr.decode("utf-8", "replace") or err
            return ExecResult(
                exit_code=124,
                stdout=out,
                stderr=err,
                duration_s=time.monotonic() - t0,
                timed_out=True,
            )

    def _attempt_watched(self, cmd: list[str], timeout_s: int, stdin_text: str | None) -> ExecResult:
        """One command under an inactivity deadline as well as a wall.

        ``subprocess.run`` reports only that the whole wall expired, and with
        ``capture_output`` it reports nothing at all until the command ends, so a
        command that stopped making progress is indistinguishable from one that
        is merely slow. Reading the pipes as they fill makes the difference
        observable: the arrival time of the last byte is a progress clock, and
        ``liveness`` decides what a stopped clock means.
        """
        import signal
        import threading

        wall = max(1, int(timeout_s))
        quiet = max(1, int(self.target.inactivity_timeout_s))
        unknown_limit = max(1, int(self.target.inactivity_unknown_limit))
        started = time.monotonic()
        out = bytearray()
        err = bytearray()
        activity = [started]
        lock = threading.Lock()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_transport_environment(),
            start_new_session=True,
        )

        def drain(stream, sink: bytearray) -> None:
            try:
                while chunk := stream.read1(65536):
                    with lock:
                        sink.extend(chunk)
                        activity[0] = time.monotonic()
            except (OSError, ValueError):
                pass

        def feed() -> None:
            # A large script must not block the deadline: a remote command that
            # never reads its stdin would otherwise hold the caller here.
            try:
                proc.stdin.write(stdin_text.encode("utf-8"))
                proc.stdin.close()
            except (OSError, ValueError):
                pass

        threads = [threading.Thread(target=drain, args=(proc.stdout, out), daemon=True),
                   threading.Thread(target=drain, args=(proc.stderr, err), daemon=True)]
        if stdin_text is not None:
            threads.append(threading.Thread(target=feed, daemon=True))
        for thread in threads:
            thread.start()

        verdict = None
        unanswered = 0
        while True:
            try:
                proc.wait(timeout=min(5.0, float(quiet)))
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            if now - started >= wall:
                verdict = f"ssh timed out after {wall}s"
                break
            with lock:
                silent = now - activity[0]
            if silent < quiet:
                continue
            observed = None
            if self.liveness is not None:
                try:
                    observed = self.liveness()
                except Exception:
                    observed = None  # a probe that fails has not said anything
            if observed is None and self.liveness is not None:
                unanswered += 1
                if unanswered < unknown_limit:
                    with lock:  # no observation is not a verdict; wait again
                        activity[0] = time.monotonic()
                    continue
                verdict = (f"ssh made no progress for {int(silent)}s and the lease probe did not "
                           f"answer {unanswered} times; treated as wedged")
                break
            if observed:
                unanswered = 0
                with lock:  # work is in flight, so the quiet is legitimate
                    activity[0] = time.monotonic()
                continue
            verdict = f"ssh made no progress for {int(silent)}s"
            if self.liveness is not None:
                verdict += " and the lease probe reported an idle device"
            verdict += "; treated as wedged"
            break

        if verdict is not None:
            # start_new_session made ssh its own group leader, so this reaches
            # any helper it spawned rather than leaking one behind the kill.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                proc.kill()
            proc.wait()
        for thread in threads:
            thread.join(5)
        with lock:
            stdout = bytes(out).decode("utf-8", "replace")
            stderr = bytes(err).decode("utf-8", "replace")
        if verdict is None:
            return ExecResult(exit_code=proc.returncode, stdout=stdout, stderr=stderr,
                              duration_s=time.monotonic() - started, timed_out=False)
        return ExecResult(exit_code=124, stdout=stdout, stderr=stderr or verdict,
                          duration_s=time.monotonic() - started, timed_out=True)

    def close(self) -> None:
        self._closed = True
        if self._temp_identity is not None:
            try:
                self._temp_identity.unlink(missing_ok=True)
            except OSError:
                pass
            self._temp_identity = None

    def run_io(self, argv: list[str], timeout_s: int, *, input_path: Path | None = None,
               output_path: Path | None = None, control=None) -> ExecResult:
        """Stream binary artifacts without buffering model directories in RAM.

        With ``control`` (``TransferControl``) bytes are reported as they pass and a
        cancellation stops the stream; ``TransferCancelled`` is raised after ssh exits.
        Connect-phase failures before any output is written are retried within ``timeout_s``.
        """
        if self._closed or not argv:
            raise RuntimeError("SSH binary stream requires an open channel and command")
        command = " ".join(shlex.quote(arg) for arg in argv)
        wall = max(1, int(timeout_s))
        deadline = time.monotonic() + wall
        result = self._attempt_io(command, wall, input_path, output_path, control)
        for attempt in range(1, max(0, int(self.target.connect_retries)) + 1):
            output_written = output_path is not None and output_path.exists() and output_path.stat().st_size > 0
            if not _never_reached_the_remote_command(result) or result.timed_out or output_written:
                return result
            if control is not None:
                control.check()
            pause = min(2.0 * attempt, max(0.0, deadline - time.monotonic()))
            if pause:
                time.sleep(pause)
            left = int(deadline - time.monotonic())
            if left < 1:
                return result
            result = self._attempt_io(command, left, input_path, output_path, control)
        return result

    def _attempt_io(self, command: str, timeout_s: int, input_path: Path | None,
                    output_path: Path | None, control) -> ExecResult:
        """Run one binary stream attempt."""
        started = time.monotonic()
        if control is not None:
            return self._run_io_controlled(command, timeout_s, input_path, output_path, control, started)
        incoming = subprocess.DEVNULL
        outgoing = subprocess.DEVNULL
        try:
            if input_path is not None:
                incoming = input_path.open("rb")
            if output_path is not None:
                outgoing = output_path.open("wb")
            result = subprocess.run(self._ssh_base() + [command], stdin=incoming, stdout=outgoing,
                stderr=subprocess.PIPE, timeout=max(1, int(timeout_s)), env=_transport_environment())
            return ExecResult(result.returncode, "", (result.stderr or b"").decode("utf-8", "replace"),
                              time.monotonic() - started)
        except subprocess.TimeoutExpired:
            return ExecResult(124, "", "artifact stream observation timed out", time.monotonic() - started,
                              timed_out=True)
        finally:
            if input_path is not None and incoming is not subprocess.DEVNULL:
                incoming.close()
            if output_path is not None and outgoing is not subprocess.DEVNULL:
                outgoing.close()

    def _run_io_controlled(self, command, timeout_s, input_path, output_path, control, started) -> ExecResult:
        import threading

        from multivac_rsi.compute.backend import TransferCancelled

        chunk = 1 << 20
        proc = subprocess.Popen(self._ssh_base() + [command],
                                stdin=subprocess.PIPE if input_path is not None else subprocess.DEVNULL,
                                stdout=subprocess.PIPE if output_path is not None else subprocess.DEVNULL,
                                stderr=subprocess.PIPE, env=_transport_environment(), start_new_session=True)
        errors = bytearray()
        stopped = threading.Event()
        reason: list[str] = []

        def drain() -> None:
            for line in proc.stderr:
                if len(errors) < 65536:
                    errors.extend(line)

        def watchdog() -> None:  # a blocked read or write cannot poll, so stop ssh from outside
            while not stopped.wait(0.5):
                try:
                    control.check()
                except TransferCancelled:
                    reason.append("cancelled")
                if not reason and time.monotonic() - started > max(1, timeout_s):
                    reason.append("timeout")
                if reason:
                    proc.kill()
                    return

        threads = [threading.Thread(target=drain, daemon=True), threading.Thread(target=watchdog, daemon=True)]
        for thread in threads:
            thread.start()
        moved = 0
        try:
            if input_path is not None:
                total = input_path.stat().st_size
                control.progress(0, total)
                with input_path.open("rb") as source:
                    while data := source.read(chunk):
                        proc.stdin.write(data)
                        moved += len(data)
                        control.progress(moved, total)
                proc.stdin.close()
            if output_path is not None:
                control.progress(0, None)
                with output_path.open("wb") as target:
                    while data := proc.stdout.read1(chunk):
                        target.write(data)
                        moved += len(data)
                        control.progress(moved, None)
            proc.wait()
        except (BrokenPipeError, OSError, ValueError):
            proc.kill()
            proc.wait()
        finally:
            stopped.set()
            threads[0].join(5)
        if reason[:1] == ["cancelled"]:
            raise TransferCancelled("artifact stream cancelled")
        if reason[:1] == ["timeout"]:
            return ExecResult(124, "", "artifact stream observation timed out", time.monotonic() - started,
                              timed_out=True)
        return ExecResult(proc.returncode, "", errors.decode("utf-8", "replace"), time.monotonic() - started)


@dataclass
class ConfinedSshChannel:
    """Apply a Host-owned filesystem policy to every command and stream."""
    inner: SshSessionChannel
    python: str
    policy: Mapping[str, object]
    source: str

    def _argv(self, argv: list[str]) -> list[str]:
        # Isolated startup ignores user site hooks and Python environment flags.
        return [self.python,"-I","-S","-c",self.source,json.dumps(dict(self.policy)),*argv]

    def run(self, argv: list[str], timeout_s: int, *, stdin_text: str | None = None) -> ExecResult:
        return self.inner.run(self._argv(argv),timeout_s,stdin_text=stdin_text)

    def run_io(self, argv: list[str], timeout_s: int, *, input_path: Path | None = None,
               output_path: Path | None = None, control=None) -> ExecResult:
        return self.inner.run_io(self._argv(argv),timeout_s,input_path=input_path,output_path=output_path,
                                 control=control)

    def close(self) -> None:
        self.inner.close()


def ssh_channel_from_machine_entry(
    entry: Mapping[str, object],
    *,
    identity_file: str | Path | None = None,
    identity_pem: str | None = None,
    extra_ssh_args: Sequence[str] = (),
) -> SshSessionChannel:
    """Build a channel from public machine-entry fields + Host-held key.

    ``entry`` must not contain private keys; pass identity separately.
    """
    host = str(entry.get("host") or "")
    user = str(entry.get("user") or "root")
    port = int(entry.get("port") or 22)
    if not host:
        raise ValueError("machine entry missing host")
    return SshSessionChannel(
        SshTarget(
            host=host,
            user=user,
            port=port,
            identity_file=Path(identity_file) if identity_file else None,
            identity_pem=identity_pem,
            extra_ssh_args=tuple(extra_ssh_args),
        )
    )


__all__ = [
    "SshSessionChannel",
    "SshTarget",
    "ssh_channel_from_machine_entry",
]
