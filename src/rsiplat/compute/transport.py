"""Command transport for control-plane CLIs (rjob, etc.).

Adapters that shell out to cluster tools must not assume they run on the agent
box. Transport keeps that boundary explicit:

* ``LocalTransport`` — run argv on the current machine (control-host control plane).
* ``SshTransport`` — run argv on a remote control plane (e.g. Mac → control-host).

Secrets (SSH private keys, tokens) are never returned in ``CmdResult`` and must
not be written under agent workspaces / artifacts / git.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class CmdResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class CommandTransport(Protocol):
    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_s: float = 120.0,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> CmdResult: ...


def _merge_env(extra: Mapping[str, str] | None) -> dict[str, str]:
    out = dict(os.environ)
    if extra:
        out.update({str(k): str(v) for k, v in extra.items()})
    return out


@dataclass
class LocalTransport:
    """Run commands on this host (expected: PJLab control plane with rjob)."""

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_s: float = 120.0,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> CmdResult:
        if not argv:
            raise ValueError("LocalTransport.run requires non-empty argv")
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                list(argv),
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_s)),
                env=_merge_env(env),
                cwd=str(cwd) if cwd is not None else None,
            )
            return CmdResult(
                exit_code=int(proc.returncode),
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                duration_s=time.monotonic() - t0,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return CmdResult(
                exit_code=124,
                stdout=out or "",
                stderr=err or f"command timed out after {timeout_s}s",
                duration_s=time.monotonic() - t0,
                timed_out=True,
            )


@dataclass
class SshTransport:
    """Run a command on a remote control plane via SSH (BatchMode).

    The identity file stays on the *caller* host; it is never copied into an
    agent workspace. Prefer running the real rjob adapter *on* control-host with
    ``LocalTransport`` when possible so worker SSH also originates there.
    """

    host: str
    user: str | None = None
    port: int = 22
    identity_file: Path | None = None
    extra_ssh_args: tuple[str, ...] = ()
    #: Shell text run before the command on the remote host, e.g. sourcing a
    #: site's login profile so its scheduler CLI finds its environment. Empty by
    #: default: which profile (if any) a control host needs is a site fact, so
    #: the caller passes it (from its site profile) rather than this module
    #: naming a path.
    remote_prelude: str = ""

    def _ssh_base(self) -> list[str]:
        argv = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-p",
            str(self.port),
        ]
        if self.identity_file is not None:
            argv.extend(["-i", str(self.identity_file)])
        argv.extend(self.extra_ssh_args)
        target = f"{self.user}@{self.host}" if self.user else self.host
        argv.append(target)
        return argv

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_s: float = 120.0,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> CmdResult:
        if not argv:
            raise ValueError("SshTransport.run requires non-empty argv")
        # Env/cwd on remote: fold into a bash -lc script (no secrets logging).
        remote_bits: list[str] = [self.remote_prelude]
        if cwd is not None:
            remote_bits.append(f"cd {shlex.quote(str(cwd))} && ")
        if env:
            for k, v in env.items():
                # Skip obvious secret-looking keys from remote export via this path;
                # callers that need secrets should configure the remote host itself.
                ku = str(k).upper()
                if any(s in ku for s in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")):
                    continue
                remote_bits.append(f"export {shlex.quote(str(k))}={shlex.quote(str(v))}; ")
        remote_bits.append("exec " + " ".join(shlex.quote(a) for a in argv))
        remote = "".join(remote_bits)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                self._ssh_base() + [remote],
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_s)),
            )
            return CmdResult(
                exit_code=int(proc.returncode),
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                duration_s=time.monotonic() - t0,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return CmdResult(
                exit_code=124,
                stdout=out or "",
                stderr=err or f"ssh transport timed out after {timeout_s}s",
                duration_s=time.monotonic() - t0,
                timed_out=True,
            )


__all__ = [
    "CmdResult",
    "CommandTransport",
    "LocalTransport",
    "SshTransport",
]
