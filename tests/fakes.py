"""In-memory fake backend with GPUs, queueing, preemption and sessions, so the
gateway's scheduling-related paths can be tested without any infrastructure."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator, Mapping

from multivac_rsi.compute.backend import (
    BackendError,
    BackendState,
    Capabilities,
    DestroyReport,
    Handle,
    NetworkMode,
    ResolvedLease,
    SessionChannel,
)
from multivac_rsi.compute.lease import ExecResult, Usage


class IdleEvaluationBackend:
    """Declared backend for preflight tests that must never dispatch scoring."""
    def capabilities(self):
        from multivac_rsi.evaluation_backend import EvaluationCapabilities
        return EvaluationCapabilities(name='preflight-fixture', modalities=frozenset({'*'}),
                                      candidate_kinds=frozenset({'*'}))
    def evaluate(self, *args, **kwargs): raise AssertionError('unexpected evaluation')
    def status(self, *args, **kwargs): raise AssertionError('unexpected status')
    def wait(self, *args, **kwargs): raise AssertionError('unexpected wait')
    def cancel(self, *args, **kwargs): raise AssertionError('unexpected cancellation')
    def resume(self, *args, **kwargs): raise AssertionError('unexpected resume')
    def receipt(self, *args, **kwargs): raise AssertionError('unexpected receipt')
    def usage(self, *args, **kwargs): raise AssertionError('unexpected usage')


@dataclass
class _Unit:
    req: ResolvedLease
    state: BackendState
    files: dict[str, bytes] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.monotonic)
    gpu_idle_s: float | None = None


class FakeGpuBackend:
    """Every exec returns exit 0 and echoes argv. ``queue_polls`` controls how many
    ``status()`` calls a unit stays PENDING before RUNNING, and ``boot_polls``
    how many it then stays STARTING -- the gateway bounds the scheduler's queue
    and the pod coming up with separate deadlines, so a fake that only ever
    reported PENDING could not exercise the second one."""

    def __init__(self, queue_polls: int = 0, boot_polls: int = 0, max_gpu: int = 8, sessions: bool = True,
                 network_modes=frozenset({NetworkMode.NONE, NetworkMode.WHITELIST, NetworkMode.OPEN}),
                 inactivity_bound: bool = False):
        # Off by default, so every existing test keeps a backend that does not
        # declare the capability and the gateway's refusal stays reachable.
        self.inactivity_bound = bool(inactivity_bound)
        self.exec_inactivity: list[int] = []
        self.queue_polls = queue_polls
        self.boot_polls = boot_polls
        self.max_gpu = max_gpu
        self._sessions = sessions
        self._network_modes = frozenset(network_modes)
        self.units: dict[Handle, _Unit] = {}
        self._polls: dict[Handle, int] = {}
        self.provisioned: list[ResolvedLease] = []
        self.fail_next_provision = False
        self.last_exec_timeout_s: int | None = None
        self.exec_timeouts: list[int] = []
        self.omit_live_env: bool = False

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="fake-gpu", max_gpu_per_lease=self.max_gpu, gpu_types=frozenset({"A100-80G"}),
            network_modes=self._network_modes, read_only_mounts=True, read_write_mounts=True,
            env_injection=True, sessions=self._sessions, exclusive=True, measures_gpu_time=True,
            measures_gpu_idle=True, may_queue=self.queue_polls > 0, may_preempt=True, supports_pools=True,
            exec_inactivity_bound=self.inactivity_bound,
        )

    def _u(self, h: Handle) -> _Unit:
        u = self.units.get(h)
        if u is None or u.state == BackendState.GONE:
            raise BackendError(f"no unit {h}")
        return u

    def provision(self, req: ResolvedLease) -> Handle:
        if self.fail_next_provision:
            self.fail_next_provision = False
            raise BackendError("scheduler unavailable")
        h = Handle("fake-" + uuid.uuid4().hex[:8])
        self.units[h] = _Unit(req=req, state=BackendState.PENDING if self.queue_polls else BackendState.RUNNING)
        self._polls[h] = 0
        self.provisioned.append(req)
        return h

    def status(self, h: Handle) -> BackendState:
        u = self.units.get(h)
        if u is None:
            return BackendState.GONE
        if u.state in (BackendState.PENDING, BackendState.STARTING):
            self._polls[h] += 1
            if u.state == BackendState.PENDING and self._polls[h] >= self.queue_polls:
                u.state = BackendState.STARTING if self.boot_polls else BackendState.RUNNING
            elif u.state == BackendState.STARTING and self._polls[h] >= self.queue_polls + self.boot_polls:
                u.state = BackendState.RUNNING
        return u.state

    def preempt(self, h: Handle) -> None:
        self.units[h].state = BackendState.PREEMPTED

    def set_gpu_idle(self, h: Handle, idle_s: float) -> None:
        self.units[h].gpu_idle_s = idle_s

    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
             *, inactivity_timeout_s: int = 0) -> ExecResult:
        u = self._u(h)
        if u.state != BackendState.RUNNING:
            raise BackendError("unit not running")
        self.exec_inactivity.append(int(inactivity_timeout_s))
        self.last_exec_timeout_s = int(timeout_s)
        self.exec_timeouts.append(int(timeout_s))
        u.logs.append(" ".join(argv))
        # Simulate tip runner.main dump so Host pull-before-RELEASE tests work.
        import json as _json
        live = {
            "RSI_TURN_TIMEOUT_S": str(env.get("RSI_TURN_TIMEOUT_S") or ""),
            "RSI_CODEX_COMPUTE_HINT": str(env.get("RSI_CODEX_COMPUTE_HINT") or ""),
            "RSI_AGENT_GATE_present": bool(str(env.get("RSI_AGENT_GATE") or "").strip()),
            "model_id": str(env.get("RSI_CODEX_MODEL") or env.get("OPENAI_MODEL") or ""),
            "api_key_set": bool(str(env.get("RSI_LLM_API_KEY") or env.get("OPENAI_API_KEY") or "").strip()),
            "resolved_turn_timeout_s": (
                None
                if str(env.get("RSI_TURN_TIMEOUT_S") or "").strip() in {"0", "-1"}
                else 600
            ),
            "multivac_rsi_file": "fake",
            "multivac_rsi_version": "test",
            "sys_path_0": "",
        }
        live_blob = (_json.dumps(live, ensure_ascii=False, indent=2) + "\n").encode()
        if not self.omit_live_env:
            u.files.setdefault("/workspace/.rsi/worker_live_env.json", live_blob)
        # The runner prints the payload it dumps (multivac_rsi.runner.main), so a worker
        # that never dumped the file never printed the line either: omitting one
        # and keeping the other is a runner that cannot exist.
        marker = "" if self.omit_live_env else (
            "WORKER_LIVE_ENV_JSON=" + _json.dumps(live, ensure_ascii=False) + "\n")
        out = marker + " ".join(argv) + "\n" + "\n".join(f"{k}={v}" for k, v in sorted(env.items()))
        return ExecResult(exit_code=0, stdout=out, stderr="", duration_s=0.001)

    def copy_in(self, h: Handle, src: str, dst: str) -> None:
        from pathlib import Path
        self._u(h).files[dst] = Path(src).read_bytes()

    def copy_out(self, h: Handle, src: str, dst: str) -> None:
        from pathlib import Path
        u = self._u(h)
        if src not in u.files:
            raise FileNotFoundError(src)
        d = Path(dst)
        d.mkdir(parents=True, exist_ok=True)
        (d / Path(src).name).write_bytes(u.files[src])

    def logs(self, h: Handle, since: float | None = None) -> Iterator[str]:
        return iter(list(self.units[h].logs)) if h in self.units else iter(())

    def usage(self, h: Handle) -> Usage:
        u = self.units.get(h)
        if u is None:
            return Usage()
        return Usage(wall_s=time.monotonic() - u.created, gpu_s=(time.monotonic() - u.created) * u.req.spec.gpu,
                     gpu_idle_s=u.gpu_idle_s)

    def destroy(self, h: Handle) -> DestroyReport:
        u = self.units.get(h)
        if u is None:
            return DestroyReport(h, Usage(), BackendState.GONE)
        usage = self.usage(h)
        u.state = BackendState.GONE
        return DestroyReport(h, usage, BackendState.GONE)

    def open_channel(self, h: Handle) -> SessionChannel:
        if not self._sessions:
            raise BackendError("sessions unsupported")
        backend, unit = self, self._u(h)

        class _Ch:
            closed = False

            def run(self, argv: list[str], timeout_s: int) -> ExecResult:
                return backend.exec(h, argv, unit.req.policy.env, timeout_s)

            def close(self) -> None:
                self.closed = True

        return _Ch()


TEST_RUNNER_DIGEST = "sha256:" + "a" * 64
TEST_RUNNER_IMAGE = "registry.example/agent@" + TEST_RUNNER_DIGEST
