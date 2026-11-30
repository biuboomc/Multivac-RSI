"""Mock PJLab adapters: practice rjob + OpenSandbox usage/safety without real CLIs.

These backends implement the full ``ComputeBackend`` lifecycle locally under an
isolated staging root. They never invoke ``rjob`` or ``sandboxctl``. Real
The production rjob adapter is ``rjob_rlaunch``.

Safety rules (honest, no silent downgrade)
------------------------------------------
* Per-lease staging under ``root`` — never bind-mount a real agent workspace.
* Unit paths must stay under ``/job``; escapes raise ``BackendError``.
* Policy mounts whose host ``src`` falls outside the adapter staging root are refused.
* ``usage().gpu_s`` / ``gpu_idle_s`` are ``None`` unless this mock actually measures them.
* Session / provider credentials are never returned to the agent or written to logs.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping

from multivac_rsi.compute.backend import (
    BackendError,
    BackendState,
    Capabilities,
    DestroyReport,
    Handle,
    Mount,
    NetworkMode,
    ResolvedLease,
    SessionChannel,
)
from multivac_rsi.compute.lease import ExecResult, Usage


_OS_ENV_KEEP = (
    "PATH",
    "SYSTEMROOT",
    "SystemRoot",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "PATHEXT",
    "LANG",
    "LC_ALL",
    "PYTHONIOENCODING",
)

_UNIT_PREFIX = "/job"


def _env_base(policy_env: Mapping[str, str]) -> dict[str, str]:
    env = {k: os.environ[k] for k in _OS_ENV_KEEP if k in os.environ}
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(policy_env)
    return env


def _hash_env_config(image: str, cpu: float | None, mem_gb: float | None, gpu: int) -> str:
    raw = f"image={image}|cpu={cpu}|mem={mem_gb}|gpu={gpu}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# MockRjobBackend
# ---------------------------------------------------------------------------


@dataclass
class _RjobUnit:
    name: str
    staging: Path  # host-side isolated dir; maps to /job inside the unit
    created: float
    entry_port: int = 0  # loopback identity for MachineEntry; no listener/keys
    state: BackendState = BackendState.PENDING
    logs: list[tuple[float, str]] = field(default_factory=list)
    events: list[tuple[float, str]] = field(default_factory=list)
    wall_busy_s: float = 0.0
    policy_env: dict[str, str] = field(default_factory=dict)
    polls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    stopped: bool = False



def _free_loopback_port() -> int:
    """Allocate an ephemeral 127.0.0.1 port number for MachineEntry identity.

    The socket is closed immediately — connect is gate-mediated, not raw TCP.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class MockRjobBackend:
    """Local mock of PJLab rjob/rlaunch: full lifecycle, isolated staging only."""

    is_staging_mock = True

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        python: str | None = None,
        queue_polls: int = 0,
        max_gpu: int = 8,
        gpu_types: frozenset[str] | None = None,
    ):
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="multivac-rsi-mock-rjob-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self._python = python or sys.executable
        self.queue_polls = max(0, int(queue_polls))
        self._max_gpu = max_gpu
        self._gpu_types = gpu_types or frozenset({"A100-80G", "H800"})
        self._units: dict[Handle, _RjobUnit] = {}

    def supports(self, feature: str) -> bool:
        if feature in (
            "capabilities",
            "declare",
            "lifecycle",
            "provision",
            "exec",
            "copy",
            "destroy",
            "sessions",
        ):
            return True
        return False

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="mock-rjob",
            env_out_of_band=True,
            max_gpu_per_lease=self._max_gpu,
            gpu_types=self._gpu_types,
            # Match real rjob design: WHITELIST|OPEN, no true NONE at pod level.
            network_modes=frozenset({NetworkMode.WHITELIST, NetworkMode.OPEN}),
            read_only_mounts=True,
            read_write_mounts=True,
            env_injection=True,
            sessions=True,
            exclusive=True,
            # Honest: this mock does not sample GPU metrics.
            measures_gpu_time=False,
            measures_gpu_idle=False,
            may_queue=True,
            may_preempt=True,
            supports_pools=True,
            notes="mock PJLab rjob; isolated staging only; no real rjob CLI",
        )

    # ---- path / mount guards -----------------------------------------------

    def _unit(self, h: Handle) -> _RjobUnit:
        u = self._units.get(h)
        if u is None or u.state == BackendState.GONE:
            raise BackendError(f"unit {h} does not exist")
        return u

    def _require_running(self, u: _RjobUnit) -> None:
        if u.state == BackendState.PENDING:
            raise BackendError(f"job {u.name} still pending (queue)")
        if u.state != BackendState.RUNNING:
            raise BackendError(f"job {u.name} not running (state={u.state.value})")

    def _map(self, u: _RjobUnit, inner: str) -> Path:
        """Map an in-unit path to host staging. Only ``/job/...`` (or relative) allowed."""
        raw = inner.replace("\\", "/")
        if raw.startswith(_UNIT_PREFIX + "/") or raw == _UNIT_PREFIX:
            rel = raw[len(_UNIT_PREFIX) :].lstrip("/")
        elif raw.startswith("/"):
            raise BackendError(f"path escapes unit /job tree: {inner}")
        else:
            rel = raw
        # Reject empty escape / parent traversal after join.
        staging = u.staging.resolve()
        out = (staging / rel).resolve() if rel else staging
        if staging not in out.parents and out != staging:
            raise BackendError(f"path escapes unit /job tree: {inner}")
        return out

    def _reject_host_workspace_mounts(self, mounts: tuple[Mount, ...]) -> None:
        """Refuse policy mounts whose host src is outside this adapter's staging root."""
        root = self.root.resolve()
        for m in mounts:
            src = Path(m.src)
            try:
                resolved = src.resolve()
            except OSError as e:
                raise BackendError(f"policy mount src unreadable: {m.src}: {e}") from e
            # Allow only paths under adapter root (or non-existent under root for staging).
            if root not in resolved.parents and resolved != root:
                # Also allow if the path string is clearly under root but not yet created.
                try:
                    resolved.relative_to(root)
                except ValueError as e:
                    raise BackendError(
                        f"policy mount src outside adapter staging (isolation required): {m.src}"
                    ) from e
            # In-unit destination must stay under /job.
            self._check_inner_dst(m.dst)

    def _check_inner_dst(self, dst: str) -> None:
        raw = dst.replace("\\", "/")
        if not (raw == _UNIT_PREFIX or raw.startswith(_UNIT_PREFIX + "/")):
            if raw.startswith("/"):
                raise BackendError(f"mount dst must be under /job: {dst}")

    def _event(self, u: _RjobUnit, msg: str) -> None:
        ts = time.time()
        with u.lock:
            u.events.append((ts, msg))
            u.logs.append((ts, msg))

    _PATHLIKE = re.compile(r"^/[A-Za-z0-9_./\-]+$")

    def _rewrite_argv(self, u: _RjobUnit, argv: list[str]) -> list[str]:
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

    def _run(self, u: _RjobUnit, argv: list[str], env: Mapping[str, str], timeout_s: int) -> ExecResult:
        argv = self._rewrite_argv(u, list(argv))
        if argv and argv[0] in ("python", "python3"):
            argv[0] = self._python
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                argv,
                cwd=str(u.staging),
                env=_env_base(env),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            code, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            code = -9
            out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        except FileNotFoundError as e:
            code, out, err = 127, "", f"{e}"
        except OSError as e:
            raise BackendError(f"exec failed: {e}") from e
        dt = time.monotonic() - t0
        with u.lock:
            u.wall_busy_s += dt
            ts = time.time()
            # Resemble rjob logs: command + stdout/stderr lines.
            u.logs.append((ts, f"[rjob exec {u.name}] $ {' '.join(argv)}"))
            for line in (out or "").splitlines():
                u.logs.append((ts, line))
            for line in (err or "").splitlines():
                u.logs.append((ts, "[stderr] " + line))
        return ExecResult(
            exit_code=code, stdout=out or "", stderr=err or "", duration_s=dt, timed_out=timed_out
        )

    # ---- ComputeBackend ----------------------------------------------------

    def provision(self, req: ResolvedLease) -> Handle:
        self._reject_host_workspace_mounts(req.policy.mounts)
        name = f"mock-rjob-{uuid.uuid4().hex[:10]}"
        h = Handle(name)
        staging = self.root / name / "job"
        try:
            staging.mkdir(parents=True)
        except OSError as e:
            raise BackendError(str(e)) from e
        state = BackendState.PENDING if self.queue_polls > 0 else BackendState.RUNNING
        u = _RjobUnit(
            name=name,
            staging=staging,
            created=time.monotonic(),
            entry_port=_free_loopback_port(),
            state=state,
            policy_env=dict(req.policy.env),
        )
        self._units[h] = u
        self._event(u, f"[rjob submit] name={name} image={req.spec.image} gpu={req.spec.gpu}")
        if state == BackendState.RUNNING:
            self._event(u, f"[rjob get] {name} Running")
        else:
            self._event(u, f"[rjob get] {name} Pending")
        return h

    def status(self, h: Handle) -> BackendState:
        u = self._units.get(h)
        if u is None:
            return BackendState.GONE
        if u.state == BackendState.PENDING:
            u.polls += 1
            if u.polls >= self.queue_polls:
                u.state = BackendState.RUNNING
                self._event(u, f"[rjob get] {u.name} Running")
        return u.state

    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
             *, inactivity_timeout_s: int = 0) -> ExecResult:
        if int(inactivity_timeout_s or 0):
            raise BackendError(
                "this backend does not observe command progress, so it cannot apply "
                "inactivity_timeout_s; it declares exec_inactivity_bound=False")
        u = self._unit(h)
        self._require_running(u)
        merged = dict(u.policy_env)
        merged.update(env)
        return self._run(u, argv, merged, timeout_s)

    def copy_in(self, h: Handle, src: str, dst: str) -> None:
        u = self._unit(h)
        self._require_running(u)
        s, d = Path(src), self._map(u, dst)
        if not s.exists():
            raise BackendError(f"copy_in: {src} missing")
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
        self._event(u, f"[rjob copy_in] {src} -> {dst}")

    def copy_out(self, h: Handle, src: str, dst: str) -> None:
        u = self._unit(h)
        self._require_running(u)
        s = self._map(u, src)
        if not s.exists():
            raise FileNotFoundError(f"copy_out: {src} not found in unit")
        d = Path(dst)
        d.mkdir(parents=True, exist_ok=True)
        target = d / s.name
        if s.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(s, target)
        else:
            shutil.copy2(s, target)
        self._event(u, f"[rjob copy_out] {src} -> {dst}")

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
        # Real wall; GPU fields None — never fake 0.
        return Usage(wall_s=time.monotonic() - u.created, gpu_s=None, gpu_idle_s=None)

    def destroy(self, h: Handle) -> DestroyReport:
        u = self._units.get(h)
        if u is None:
            return DestroyReport(handle=h, usage=Usage(), final_state=BackendState.GONE)
        usage = self.usage(h)
        self._event(u, f"[rjob stop] {u.name}")
        u.state = BackendState.GONE
        shutil.rmtree(u.staging.parent, ignore_errors=True)
        return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)

    def open_channel(self, h: Handle) -> SessionChannel:
        u = self._unit(h)
        self._require_running(u)
        backend = self

        class _Chan:
            """One command per run(); no SSH keys/tokens exposed."""

            def run(self, argv: list[str], timeout_s: int) -> ExecResult:
                return backend._run(u, argv, u.policy_env, timeout_s)

            def close(self) -> None:
                pass

        return _Chan()


    def workdir(self, h: Handle) -> Path:
        """Host path of the unit's /job tree (gate connect cwd)."""
        return self._unit(h).staging

    def machine_entry(self, h: Handle, lease_id: str = "") -> dict[str, object]:
        """Public machine entry metadata — no keys/tokens.

        ``protocol=local``: the agent attaches via ``multivac-rsi connect`` through the
        Host gate. ``host/port/user`` name the machine; auth material never leaves
        the adapter/gate.
        """
        u = self._unit(h)
        self._require_running(u)
        return {
            "host": "127.0.0.1",
            "port": int(u.entry_port),
            "user": "job",
            "protocol": "local",
            "lease_id": str(lease_id) if lease_id else "",
        }



# ---------------------------------------------------------------------------
# MockOpenSandboxBackend
# ---------------------------------------------------------------------------


@dataclass
class _SandboxRecord:
    env_id: str
    env_name: str
    sandbox_id: str
    unique_name: str
    staging: Path
    created: float
    state: BackendState = BackendState.PENDING
    logs: list[tuple[float, str]] = field(default_factory=list)
    policy_env: dict[str, str] = field(default_factory=dict)
    polls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    retained: bool = False  # True after soft stop (destroy default)


class MockOpenSandboxBackend:
    """Local mock of Brainbox/OpenSandbox: Environment + Sandbox reconcile, no CLI."""

    is_staging_mock = True

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        python: str | None = None,
        queue_polls: int = 0,
        max_gpu: int = 1,
    ):
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="multivac-rsi-mock-sandbox-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self._python = python or sys.executable
        self.queue_polls = max(0, int(queue_polls))
        self._max_gpu = max_gpu
        self._units: dict[Handle, _SandboxRecord] = {}
        # Environment catalog: config hash -> env_id (immutable reuse).
        self._environments: dict[str, str] = {}
        # unique_name -> handle for create-reconcile (no double-create on retry).
        self._by_name: dict[str, Handle] = {}

    def supports(self, feature: str) -> bool:
        if feature in (
            "capabilities",
            "declare",
            "lifecycle",
            "provision",
            "exec",
            "copy",
            "destroy",
        ):
            return True
        if feature == "sessions":
            return False
        return False

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="mock-sandbox",
            env_out_of_band=True,
            max_gpu_per_lease=self._max_gpu,
            gpu_types=frozenset({"A10G"}),
            network_modes=frozenset({NetworkMode.OPEN, NetworkMode.WHITELIST}),
            read_only_mounts=False,
            read_write_mounts=False,
            env_injection=True,
            sessions=False,  # each exec is a one-shot command (pseudo-session)
            exclusive=False,
            measures_gpu_time=False,
            measures_gpu_idle=False,
            may_queue=True,
            may_preempt=True,
            supports_pools=False,
            notes="mock OpenSandbox; Environment+Sandbox ids only; no sandboxctl; no provider tokens",
        )

    def _unit(self, h: Handle) -> _SandboxRecord:
        u = self._units.get(h)
        if u is None or u.state == BackendState.GONE or u.retained:
            raise BackendError(f"sandbox {h} does not exist (stopped or gone)")
        return u

    def _require_running(self, u: _SandboxRecord) -> None:
        if u.state == BackendState.PENDING:
            raise BackendError(f"sandbox {u.sandbox_id} still pending")
        if u.state != BackendState.RUNNING:
            raise BackendError(f"sandbox {u.sandbox_id} not running (state={u.state.value})")

    def _map(self, u: _SandboxRecord, inner: str) -> Path:
        raw = inner.replace("\\", "/")
        if raw.startswith(_UNIT_PREFIX + "/") or raw == _UNIT_PREFIX:
            rel = raw[len(_UNIT_PREFIX) :].lstrip("/")
        elif raw.startswith("/"):
            raise BackendError(f"path escapes unit /job tree: {inner}")
        else:
            rel = raw
        staging = u.staging.resolve()
        out = (staging / rel).resolve() if rel else staging
        if staging not in out.parents and out != staging:
            raise BackendError(f"path escapes unit /job tree: {inner}")
        return out

    def _log(self, u: _SandboxRecord, msg: str) -> None:
        # Never include tokens/SAT in messages.
        ts = time.time()
        with u.lock:
            u.logs.append((ts, msg))

    def _run(self, u: _SandboxRecord, argv: list[str], env: Mapping[str, str], timeout_s: int) -> ExecResult:
        argv = list(argv)
        if argv and argv[0] in ("python", "python3"):
            argv[0] = self._python
        # Rewrite /job paths like local/rjob mocks.
        rewritten: list[str] = []
        pathlike = re.compile(r"^/[A-Za-z0-9_./\-]+$")
        for tok in argv:
            key, sep, val = tok.partition("=")
            target = val if (sep and pathlike.match(val)) else (tok if pathlike.match(tok) else None)
            if target is None:
                rewritten.append(tok)
                continue
            try:
                mapped = self._map(u, target)
            except BackendError:
                rewritten.append(tok)
                continue
            mapped.parent.mkdir(parents=True, exist_ok=True)
            rewritten.append(f"{key}={mapped}" if sep and target == val else str(mapped))
        argv = rewritten
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                argv,
                cwd=str(u.staging),
                env=_env_base(env),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            code, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            code = -9
            out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        except FileNotFoundError as e:
            code, out, err = 127, "", f"{e}"
        except OSError as e:
            raise BackendError(f"exec failed: {e}") from e
        dt = time.monotonic() - t0
        self._log(u, f"[sandbox exec {u.sandbox_id}] $ {' '.join(argv)}")
        return ExecResult(
            exit_code=code, stdout=out or "", stderr=err or "", duration_s=dt, timed_out=timed_out
        )

    def provision(self, req: ResolvedLease) -> Handle:
        if req.policy.mounts:
            # Conservative: mounts not supported — refuse rather than silently ignore.
            raise BackendError(
                "mock-sandbox does not support host mounts "
                f"(got {len(req.policy.mounts)}); use copy_in/copy_out"
            )
        cfg_hash = _hash_env_config(
            req.spec.image,
            req.spec.cpu,
            float(req.spec.mem_gb),
            req.spec.gpu,
        )
        env_name = f"env-{cfg_hash}"
        if cfg_hash not in self._environments:
            env_id = f"env-{uuid.uuid4().hex[:12]}"
            self._environments[cfg_hash] = env_id
        else:
            env_id = self._environments[cfg_hash]

        # Unique sandbox name for reconcile (lease id preferred).
        unique_name = f"sbx-{req.id}"
        existing = self._by_name.get(unique_name)
        if existing is not None:
            rec = self._units.get(existing)
            if rec is not None and not rec.retained and rec.state != BackendState.GONE:
                # Reconcile: do not double-create on retry while still live.
                self._log(rec, f"[sandbox reconcile] reused name={unique_name} id={rec.sandbox_id}")
                return existing

        sandbox_id = f"sbx-{uuid.uuid4().hex[:12]}"
        h = Handle(sandbox_id)
        staging = self.root / unique_name / "job"
        try:
            staging.mkdir(parents=True)
        except OSError as e:
            raise BackendError(str(e)) from e
        state = BackendState.PENDING if self.queue_polls > 0 else BackendState.RUNNING
        rec = _SandboxRecord(
            env_id=env_id,
            env_name=env_name,
            sandbox_id=sandbox_id,
            unique_name=unique_name,
            staging=staging,
            created=time.monotonic(),
            state=state,
            policy_env=dict(req.policy.env),
        )
        self._units[h] = rec
        self._by_name[unique_name] = h
        self._log(
            rec,
            f"[sandbox create] env={env_id}({env_name}) sandbox={sandbox_id} name={unique_name}",
        )
        if state == BackendState.RUNNING:
            self._log(rec, f"[sandbox status] {sandbox_id} Running")
        else:
            self._log(rec, f"[sandbox status] {sandbox_id} Pending")
        return h

    def status(self, h: Handle) -> BackendState:
        u = self._units.get(h)
        if u is None or u.retained or (u is not None and u.state == BackendState.GONE):
            return BackendState.GONE
        if u.state == BackendState.PENDING:
            u.polls += 1
            if u.polls >= self.queue_polls:
                u.state = BackendState.RUNNING
                self._log(u, f"[sandbox status] {u.sandbox_id} Running")
        return u.state

    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
             *, inactivity_timeout_s: int = 0) -> ExecResult:
        if int(inactivity_timeout_s or 0):
            raise BackendError(
                "this backend does not observe command progress, so it cannot apply "
                "inactivity_timeout_s; it declares exec_inactivity_bound=False")
        u = self._unit(h)
        self._require_running(u)
        merged = dict(u.policy_env)
        merged.update(env)
        return self._run(u, argv, merged, timeout_s)

    def copy_in(self, h: Handle, src: str, dst: str) -> None:
        u = self._unit(h)
        self._require_running(u)
        s, d = Path(src), self._map(u, dst)
        if not s.exists():
            raise BackendError(f"copy_in: {src} missing")
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
        self._log(u, f"[sandbox upload] -> {dst}")

    def copy_out(self, h: Handle, src: str, dst: str) -> None:
        u = self._unit(h)
        self._require_running(u)
        s = self._map(u, src)
        if not s.exists():
            raise FileNotFoundError(f"copy_out: {src} not found in unit")
        d = Path(dst)
        d.mkdir(parents=True, exist_ok=True)
        target = d / s.name
        if s.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(s, target)
        else:
            shutil.copy2(s, target)
        self._log(u, f"[sandbox download] {src} -> {dst}")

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
        """Default release = stop (retain record + staging). Use ``hard_delete`` to purge.

        ``status`` reports GONE after stop so callers treat the lease as released;
        the catalog entry remains until ``hard_delete``.
        """
        u = self._units.get(h)
        if u is None:
            return DestroyReport(handle=h, usage=Usage(), final_state=BackendState.GONE)
        usage = self.usage(h)
        self._log(u, f"[sandbox stop] {u.sandbox_id}")
        u.retained = True
        u.state = BackendState.GONE
        return DestroyReport(handle=h, usage=usage, final_state=BackendState.EXITED)

    def hard_delete(self, h: Handle) -> DestroyReport:
        """Permanent delete (explicit). Removes staging and catalog entry."""
        u = self._units.get(h)
        if u is None:
            return DestroyReport(handle=h, usage=Usage(), final_state=BackendState.GONE)
        usage = Usage(wall_s=time.monotonic() - u.created, gpu_s=None, gpu_idle_s=None)
        ts = time.time()
        with u.lock:
            u.logs.append((ts, f"[sandbox delete] {u.sandbox_id}"))
        u.state = BackendState.GONE
        u.retained = False
        self._by_name.pop(u.unique_name, None)
        self._units.pop(h, None)
        shutil.rmtree(u.staging.parent, ignore_errors=True)
        return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)

    def open_channel(self, h: Handle) -> SessionChannel:
        # Conservative: sessions=false; refuse rather than fake a persistent shell.
        raise BackendError("mock-sandbox does not support persistent sessions; use exec()")
