"""LocalProcessBackend: reference adapter. Runs each lease as a scratch
directory + subprocesses on the host. **No isolation whatsoever.**

Its ``Capabilities`` say so honestly (``network_modes={OPEN}``, no GPU, no
mounts), which means a strict Task Spec is *rejected* against it, and only a
``dev-open`` Task Spec runs. That is the intended behaviour: the platform
never silently degrades isolation.

Path mapping: a path inside the unit like ``/job/data.jsonl`` maps to
``<unit_dir>/job/data.jsonl``; relative paths are relative to ``<unit_dir>``.
Commands run with ``cwd=<unit_dir>`` and a clean environment (only ``PATH``,
OS essentials, and policy-injected variables). ``python`` is rewritten to the
interpreter running the host so tests are hermetic.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping

from multivac_rsi.compute.devices import detect_host_devices
from multivac_rsi.compute.backend import (
    BackendError,
    BackendState,
    Capabilities,
    DestroyReport,
    Handle,
    NetworkMode,
    ResolvedLease,
    SessionChannel,
    TransferCancelled,
    TransferControl,
)
from multivac_rsi.compute.lease import ExecResult, Usage


_OS_ENV_KEEP = ("PATH", "SYSTEMROOT", "SystemRoot", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
                "PATHEXT", "LANG", "LC_ALL", "PYTHONIOENCODING")


@dataclass
class _Unit:
    dir: Path
    created: float
    entry_port: int = 0
    state: BackendState = BackendState.RUNNING
    logs: list[tuple[float, str]] = field(default_factory=list)
    wall_busy_s: float = 0.0
    policy_env: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)



_CHUNK = 1 << 20


def _rmtree_readonly(root: Path) -> None:
    """Remove ``root`` even with read-only files or subdirs, without following symlinks."""
    if root.is_symlink():
        raise PermissionError(f"refusing to remove symlink {root}")
    if not root.exists():
        return
    if root.is_dir():
        os.chmod(root, stat.S_IMODE(root.lstat().st_mode) | 0o700)
        for dirpath, dirnames, _filenames in os.walk(root, topdown=True, followlinks=False):
            kept: list[str] = []
            for name in dirnames:
                sub = Path(dirpath) / name
                if sub.is_symlink():
                    continue
                os.chmod(sub, stat.S_IMODE(sub.lstat().st_mode) | 0o700)
                kept.append(name)
            dirnames[:] = kept
    shutil.rmtree(root)


def _copy_file_atomic(
    src: Path,
    target: Path,
    control: TransferControl | None = None,
    done: int = 0,
    total: int = 0,
) -> int:
    """Atomically copy ``src`` to ``target`` via a sibling temp file, preserving metadata."""
    if target.is_symlink():
        raise PermissionError(f"refusing to overwrite symlink {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".rsi-part-")
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        with src.open("rb") as reader, os.fdopen(fd, "wb") as writer:
            fd_owned = False
            if control is None:
                shutil.copyfileobj(reader, writer)
            else:
                while True:
                    control.check()
                    chunk = reader.read(_CHUNK)
                    if not chunk:
                        break
                    writer.write(chunk)
                    done += len(chunk)
                    control.progress(done, total)
        shutil.copystat(src, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return done


def _copy_tree(src: Path, dst: Path, control: TransferControl | None) -> None:
    """Copy a file or directory; with ``control``, report bytes and stop on cancellation."""
    if src.is_file():
        if dst.is_symlink():
            raise PermissionError(f"refusing to overwrite symlink {dst}")
        target = dst / src.name if dst.is_dir() else dst
        if control is None:
            _copy_file_atomic(src, target)
            return
        total = src.stat().st_size
        control.progress(0, total)
        _copy_file_atomic(src, target, control=control, done=0, total=total)
        return
    if dst.is_symlink():
        raise PermissionError(f"refusing to overwrite symlink {dst}")
    if control is None:
        shutil.copytree(src, dst)
        return
    files = sorted(p for p in src.rglob("*") if p.is_file())
    total, done = sum(p.stat().st_size for p in files), 0
    control.progress(0, total)
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for folder in sorted(p for p in src.rglob("*") if p.is_dir()):
            (dst / folder.relative_to(src)).mkdir(parents=True, exist_ok=True)
        for path in files:
            target = dst / path.relative_to(src)
            done = _copy_file_atomic(path, target, control=control, done=done, total=total)
    except TransferCancelled:
        try:
            _rmtree_readonly(dst)
        except OSError:
            pass
        raise


def _text(value) -> str:
    """Output a timed-out ``communicate`` kept, as text."""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalProcessBackend:
    def __init__(self, root: str | Path | None = None, python: str | None = None):
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="multivac-rsi-local-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self._python = python or sys.executable
        self._units: dict[Handle, _Unit] = {}

    def supports(self, feature: str) -> bool:
        """Honest probe: local process can provision/exec (no isolation)."""
        if feature in (
            "capabilities",
            "declare",
            "lifecycle",
            "provision",
            "exec",
            "copy",
            "destroy",
            "sessions",
            "transfer_control",
        ):
            return True
        return False

    # ---- Capabilities ----------------------------------------------------
    @classmethod
    def static_capabilities(cls) -> Capabilities:
        return Capabilities(
            name="local-process",
            env_out_of_band=True,
            max_gpu_per_lease=0,
            network_modes=frozenset({NetworkMode.OPEN}),
            read_only_mounts=False,
            read_write_mounts=False,
            env_injection=True,
            sessions=True,
            exclusive=True,
            measures_gpu_time=False,
            measures_gpu_idle=False,
            notes="dev only; no isolation; python rewritten to host interpreter",
            # A local process sees this machine's devices directly.
            devices=detect_host_devices(),
        )

    def capabilities(self) -> Capabilities:
        return self.static_capabilities()

    # ---- helpers -----------------------------------------------------------
    def _unit(self, h: Handle) -> _Unit:
        u = self._units.get(h)
        if u is None or u.state == BackendState.GONE:
            raise BackendError(f"unit {h} does not exist")
        return u

    def _map(self, u: _Unit, inner: str) -> Path:
        p = Path(inner)
        if p.is_absolute() or inner.startswith("/"):
            rel = Path(*[part for part in Path(inner.replace("\\", "/")).parts if part not in ("/", "\\", p.anchor)])
        else:
            rel = p
        out = (u.dir / rel).resolve()
        if u.dir.resolve() not in out.parents and out != u.dir.resolve():
            raise BackendError(f"path escapes unit dir: {inner}")
        return out

    def _env(self, policy_env: Mapping[str, str]) -> dict[str, str]:
        env = {k: os.environ[k] for k in _OS_ENV_KEEP if k in os.environ}
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.update(policy_env)
        return env

    _PATHLIKE = re.compile(r"^/[A-Za-z0-9_./\-]+$")

    def _rewrite_argv(self, u: _Unit, argv: list[str]) -> list[str]:
        """Translate in-unit absolute paths (``/job/...``) in argv to host paths, so the same
        argv a container backend would receive also works here. ``--flag=/job/x`` is handled."""
        out: list[str] = []
        for tok in argv:
            key, sep, val = tok.partition("=")
            target = val if (sep and self._PATHLIKE.match(val)) else (tok if self._PATHLIKE.match(tok) else None)
            if target is None:
                out.append(tok)
                continue
            try:
                mapped = self._map(u, target)
            except BackendError:
                out.append(tok)
                continue
            mapped.parent.mkdir(parents=True, exist_ok=True)
            out.append(f"{key}={mapped}" if sep and target == val else str(mapped))
        return out

    #: After a timeout kills the command's process group, how long its pipes are
    #: waited for. A process the kill cannot reach (uninterruptible sleep in
    #: the kernel) is then left behind and said, not waited for: before this,
    #: ``subprocess.run`` waited for it without a bound (a 60 s exec took 112 s).
    KILL_WAIT_S = 10.0

    def _run(self, u: _Unit, argv: list[str], env: Mapping[str, str], timeout_s: int) -> ExecResult:
        argv = list(argv)
        # The configured host interpreter is not an in-unit file. Other
        # absolute executable paths retain the ordinary unit translation.
        if argv and argv[0] in ("python", "python3", self._python):
            argv = [self._python, *self._rewrite_argv(u, argv[1:])]
        else:
            argv = self._rewrite_argv(u, argv)
        t0 = time.monotonic()
        timed_out = False
        try:
            # Its own session, so a timeout kills what the command started too
            # (a killed parent used to leave its children running); no stdin,
            # so a command that reads it cannot wait on the controller's.
            proc = subprocess.Popen(
                argv, cwd=str(u.dir), env=self._env(env), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", start_new_session=True,
            )
        except FileNotFoundError as e:
            proc, code, out, err = None, 127, "", f"{e}"
        except OSError as e:
            raise BackendError(f"exec failed: {e}") from e
        if proc is not None:
            try:
                out, err = proc.communicate(timeout=timeout_s)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out, code = True, -9
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    out, err = proc.communicate(timeout=self.KILL_WAIT_S)
                except subprocess.TimeoutExpired as late:
                    out, err = _text(late.stdout), _text(late.stderr)
                    err += ("\n[multivac-rsi] the command's processes did not exit within %.0f s of the "
                            "timeout's kill; returned without waiting for them\n" % self.KILL_WAIT_S)
        dt = time.monotonic() - t0
        with u.lock:
            u.wall_busy_s += dt
            ts = time.time()
            u.logs.append((ts, f"$ {' '.join(argv)}"))
            for line in (out or "").splitlines():
                u.logs.append((ts, line))
            for line in (err or "").splitlines():
                u.logs.append((ts, "[stderr] " + line))
        return ExecResult(exit_code=code, stdout=out or "", stderr=err or "", duration_s=dt, timed_out=timed_out)

    # ---- ComputeBackend ------------------------------------------------------
    def provision(self, req: ResolvedLease) -> Handle:
        h = Handle("local-" + uuid.uuid4().hex[:10])
        d = self.root / h
        try:
            d.mkdir(parents=True)
        except OSError as e:
            raise BackendError(str(e)) from e
        self._units[h] = _Unit(dir=d, created=time.monotonic(), entry_port=_free_loopback_port(), policy_env=dict(req.policy.env))
        return h

    def status(self, h: Handle) -> BackendState:
        u = self._units.get(h)
        return BackendState.GONE if u is None else u.state

    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
             *, inactivity_timeout_s: int = 0) -> ExecResult:
        if int(inactivity_timeout_s or 0):
            raise BackendError(
                "this backend does not observe command progress, so it cannot apply "
                "inactivity_timeout_s; it declares exec_inactivity_bound=False")
        return self._run(self._unit(h), argv, env, timeout_s)

    def copy_in(self, h: Handle, src: str, dst: str, control: TransferControl | None = None) -> None:
        u = self._unit(h)
        s, d = Path(src), self._map(u, dst)
        if not s.exists():
            raise BackendError(f"copy_in: {src} missing")
        p = Path(dst)
        rel_parts = (
            [part for part in Path(dst.replace("\\", "/")).parts if part not in ("/", "\\", p.anchor)]
            if (p.is_absolute() or dst.startswith("/"))
            else list(p.parts)
        )
        cur = u.dir
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                raise PermissionError(f"refusing to overwrite symlink {cur}")
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir() and (d.exists() or d.is_symlink()):
            _rmtree_readonly(d)
        _copy_tree(s, d, control)

    def copy_out(self, h: Handle, src: str, dst: str, control: TransferControl | None = None) -> None:
        u = self._unit(h)
        s = self._map(u, src)
        if not s.exists():
            raise FileNotFoundError(f"copy_out: {src} not found in unit")  # agent's fault, not infra
        d = Path(dst)
        d.mkdir(parents=True, exist_ok=True)
        _copy_tree(s, d / s.name, control)

    def logs(self, h: Handle, since: float | None = None) -> Iterator[str]:
        u = self._units.get(h)
        if u is None:
            return iter(())
        with u.lock:
            return iter([line for ts, line in u.logs if since is None or ts >= since])

    def usage(self, h: Handle) -> Usage:
        u = self._units.get(h)
        if u is None:
            return Usage()
        return Usage(wall_s=time.monotonic() - u.created, gpu_s=None, gpu_idle_s=None)

    def destroy(self, h: Handle) -> DestroyReport:
        u = self._units.get(h)
        if u is None:
            return DestroyReport(handle=h, usage=Usage(), final_state=BackendState.GONE)
        usage = self.usage(h)
        u.state = BackendState.GONE
        shutil.rmtree(u.dir, ignore_errors=True)
        return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)

    def open_channel(self, h: Handle) -> SessionChannel:
        u = self._unit(h)
        backend = self

        class _Chan:
            def run(self, argv: list[str], timeout_s: int) -> ExecResult:
                return backend._run(u, argv, u.policy_env, timeout_s)

            def close(self) -> None:
                pass

        return _Chan()

    def workdir(self, h: Handle) -> Path:
        return self._unit(h).dir

    def machine_entry(self, h: Handle, lease_id: str = "") -> dict[str, object]:
        """Gate-mediated local entry; no SSH keys."""
        u = self._unit(h)
        return {
            "host": "127.0.0.1",
            "port": int(u.entry_port),
            "user": "job",
            "protocol": "local",
            "lease_id": str(lease_id) if lease_id else "",
        }
