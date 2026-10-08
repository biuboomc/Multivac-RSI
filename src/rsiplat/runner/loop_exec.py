"""Glue the three-block RSI kernel to a pluggable harness *executor*.

The loop owns semantics. A harness (stub/dsh/codex/opencode/pi) is the
execute-step worker: ``run_turn`` does one unit of work inside the workspace.
This is not a Host chatting with an agent.

**Product default (free exploration):** outer shell = budget / lease / hidden
HEVAL. Inner = agent free exploration inside a persistent harness session
(``HarnessExecutor`` → ``harness/<id>/`` + ``.rsi/``). The agent requests
machines via ``rsiplat lease|wait|connect|release`` through the Host agent
gate (``RSI_AGENT_GATE``). Host does **not** stage InnerLoop turns as the
product story. Host ``ConnectCliExecutor`` is scaffold / smoke only
(``RSI_EXECUTE_MODE=connect-cli``). ``legacy-prompt`` remains rejected.

**Deprecated / non-product (Host InnerLoop scaffolding):**
``KeepGoalImprover``, ``KernelCycleImprover`` default KeepGoal wiring, and
``TemplatePlanImprover`` (in ``rsiplat.runner.legacy_improve``) exist for
tests and transitional Host loops. They never request hidden HEVAL. Product
docs/skills/CLI must not teach them as the main path.

When ``AgentContext.work`` is set, agent-visible internal checks may still run
via ``WorkContainer.exec``.

Completed cycles are appended to agent-visible ``.rsi/cycles.jsonl`` (and
``.rsi/last_cycle.json``) so multi-round InnerLoop history is durable and
inspectable without touching the host ledger or HEVAL.

When a ``WorkplaceInitializer`` (or equivalent) has written
``.rsi/initial_plan.json``, ``KernelCycleImprover`` seeds the first execute
prompt from that file (``seed_from_workplace=True``, default).
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from rsiplat.agent import AgentContext
from rsiplat.initialization import load_workplace_initial_plan
from rsiplat.targets import pick_selected_target
from rsiplat.kernel import CycleResult, ThreeBlockKernel
from rsiplat.runner.engines import ENGINE_CLASSES
from rsiplat.runner.cycle_history import (
    format_history_for_prompt,
    persist_cycle,
    read_cycles,
)
from rsiplat.runner.harness import AgentHarness, HarnessMessage, HarnessTurnResult
from rsiplat.agent_gate import AGENT_GATE_ENV

# ---------------------------------------------------------------------------
# Typed cycle payloads
# ---------------------------------------------------------------------------

CHECKS_REL = Path(".rsi") / "checks.json"


@dataclass(frozen=True)
class CheckSpec:
    """One agent-visible internal check to run inside the workspace."""

    name: str
    argv: tuple[str, ...]
    timeout_s: float = 60.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


@dataclass(frozen=True)
class Observation:
    """Structured output of Test/Observe: executor result + internal checks."""

    execution: Any
    checks: tuple[CheckResult, ...] = ()
    summary: str = ""
    ok: bool = True
    workspace: str | None = None
    meta: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ImprovementPlan:
    """Concrete next Execute plan (prompt) produced by Reflect/Improve."""

    prompt: str
    rationale: str = ""
    based_on_ok: bool | None = None
    meta: Mapping[str, object] = field(default_factory=dict)


class PlannerStrategy(Protocol):
    """Optional injectable planner; must not nest ``KernelCycleImprover``."""

    def plan(self, ctx: AgentContext, observation: Observation) -> ImprovementPlan: ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _workspace_of(ctx: AgentContext) -> Path:
    workdir = ctx.workspace
    if ctx.work is not None:
        root = getattr(ctx.work, "root", None) or getattr(ctx.work, "workdir", None)
        if root is not None:
            workdir = root
    return Path(workdir)


def _exec_timeout_s(default: int = 300) -> int:
    raw = os.environ.get("RSI_EXEC_TIMEOUT_S")
    if raw:
        try:
            return max(1, int(float(raw)))
        except ValueError:
            pass
    return default


def _ensure_work(ctx: AgentContext) -> Any | None:
    """Return a ready WorkContainer, starting it if needed; else None.

    Presence of ``ctx.work`` selects the container execute path. Start-if-needed
    keeps Host.initialize_agent and late attachment both working. Failures are
    left to the caller (mapped into ``HarnessTurnResult`` / ``CheckResult``).
    """
    work = getattr(ctx, "work", None)
    if work is None:
        return None
    if getattr(work, "ready", False):
        return work
    start = getattr(work, "start", None)
    if callable(start):
        start()
    if getattr(work, "ready", False):
        return work
    raise RuntimeError("work container is present but not ready")


def _parse_runner_stdout(
    stdout: str,
    *,
    stderr: str = "",
    exit_code: int | None = None,
    timed_out: bool = False,
    timeout_s: int | None = None,
) -> HarnessTurnResult:
    """Map ``python -m rsiplat.runner.main`` JSON (+ exec status) to a turn result."""
    if timed_out:
        return HarnessTurnResult(
            messages=(),
            status="error",
            error=f"work container exec timed out after {timeout_s}s",
        )
    blob = (stdout or "").strip()
    # Runner prints one JSON object; tolerate trailing noise.
    data: Any = None
    if blob:
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            # Try last non-empty line (in case of preamble).
            for line in reversed(blob.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
    if isinstance(data, dict) and ("status" in data or "messages" in data or "ok" in data):
        msgs_raw = data.get("messages") or []
        messages: list[HarnessMessage] = []
        if isinstance(msgs_raw, list):
            for m in msgs_raw:
                if isinstance(m, dict) and "content" in m:
                    meta_raw = m.get("meta") if isinstance(m.get("meta"), dict) else {}
                    messages.append(
                        HarnessMessage(
                            role=str(m.get("role") or "assistant"),
                            content=str(m.get("content") or ""),
                            meta=dict(meta_raw),
                        )
                    )
        status = str(data.get("status") or ("ok" if data.get("ok") else "error"))
        err = data.get("error")
        if status != "ok" and not err and stderr:
            err = stderr[-2000:]
        return HarnessTurnResult(
            messages=tuple(messages),
            status=status if status in ("ok", "error") else "error",
            error=None if status == "ok" else (str(err) if err else "harness turn failed"),
        )
    err_bits = []
    if exit_code not in (0, None):
        err_bits.append(f"exit_code={exit_code}")
    if stderr.strip():
        err_bits.append(stderr.strip()[-1500:])
    if blob:
        err_bits.append(f"unparseable runner output: {blob[:500]}")
    else:
        err_bits.append("empty runner output")
    return HarnessTurnResult(messages=(), status="error", error="; ".join(err_bits))


def _execution_ok(execution: Any) -> bool:
    if isinstance(execution, HarnessTurnResult):
        return execution.status == "ok"
    ok = getattr(execution, "ok", None)
    if isinstance(ok, bool):
        return ok
    return True


def _plan_prompt(plan: Any) -> str:
    if plan is None:
        return os.environ.get("RSI_PROMPT", "continue")
    if isinstance(plan, ImprovementPlan):
        return plan.prompt
    if isinstance(plan, str):
        return plan
    if isinstance(plan, dict) and plan.get("prompt"):
        return str(plan["prompt"])
    if isinstance(plan, Observation):
        return _plan_prompt(
            ImprovementPlan(
                prompt=_default_next_prompt(plan),
                rationale=plan.summary,
                based_on_ok=plan.ok,
            )
        )
    result = getattr(plan, "execution", None)
    if isinstance(result, HarnessTurnResult) and result.messages:
        last = result.messages[-1].content
        return f"Continue. Last executor output:\n{last[:800]}"
    return str(plan)


def _parse_check_specs(data: Any) -> tuple[CheckSpec, ...]:
    if not isinstance(data, list):
        raise ValueError("checks manifest must be a JSON list")
    out: list[CheckSpec] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"checks[{i}] must be an object")
        name = str(item.get("name") or f"check-{i}")
        argv = item.get("argv")
        if not isinstance(argv, (list, tuple)) or not argv:
            raise ValueError(f"checks[{i}].argv must be a non-empty list")
        timeout = float(item.get("timeout_s", 60.0))
        out.append(CheckSpec(name=name, argv=tuple(str(a) for a in argv), timeout_s=timeout))
    return tuple(out)


def discover_checks(workspace: Path) -> tuple[CheckSpec, ...]:
    """Load internal checks from env or ``<workspace>/.rsi/checks.json``.

    Never consults HEVAL or host-hidden evaluators.
    """
    raw = os.environ.get("RSI_INTERNAL_CHECKS")
    if raw:
        return _parse_check_specs(json.loads(raw))
    path = Path(workspace) / CHECKS_REL
    if path.is_file():
        return _parse_check_specs(json.loads(path.read_text(encoding="utf-8")))
    return ()


def run_check(spec: CheckSpec, workspace: Path, work: Any | None = None) -> CheckResult:
    """Run one agent-visible check; prefer ``work.exec`` when a container is ready.

    Never forwards host ``os.environ`` (no secret baking). Discovery still uses
    the host/agent workspace path; only the argv execution may move inside the
    work container.
    """
    if work is not None and getattr(work, "ready", False):
        try:
            res = work.exec(list(spec.argv), timeout_s=max(1, int(spec.timeout_s)))
        except Exception as e:  # BackendError / RuntimeError / etc.
            return CheckResult(name=spec.name, ok=False, error=str(e))
        if getattr(res, "timed_out", False):
            return CheckResult(
                name=spec.name,
                ok=False,
                exit_code=getattr(res, "exit_code", None),
                stdout=(getattr(res, "stdout", None) or "")[-4000:],
                stderr=(getattr(res, "stderr", None) or "")[-4000:],
                error=f"timeout after {spec.timeout_s}s",
            )
        code = int(getattr(res, "exit_code", 1))
        return CheckResult(
            name=spec.name,
            ok=code == 0,
            exit_code=code,
            stdout=(getattr(res, "stdout", None) or "")[-4000:],
            stderr=(getattr(res, "stderr", None) or "")[-4000:],
        )
    try:
        proc = subprocess.run(
            list(spec.argv),
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=spec.timeout_s,
            env=os.environ.copy(),
        )
        return CheckResult(
            name=spec.name,
            ok=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=(proc.stdout or "")[-4000:],
            stderr=(proc.stderr or "")[-4000:],
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return CheckResult(
            name=spec.name,
            ok=False,
            exit_code=None,
            stdout=out[-4000:],
            stderr=err[-4000:],
            error=f"timeout after {spec.timeout_s}s",
        )
    except OSError as e:
        return CheckResult(name=spec.name, ok=False, error=str(e))


def _default_next_prompt(
    observation: Observation,
    *,
    history_block: str = "",
    selected_target: str | None = None,
) -> str:
    lines: list[str] = []
    if observation.ok:
        lines.append("Previous cycle succeeded.")
    else:
        lines.append("Previous cycle needs fixes.")
    if selected_target:
        lines.append(f"Selected improvement target: {selected_target}")
    if observation.summary:
        lines.append(f"Summary: {observation.summary}")
    if observation.checks:
        for c in observation.checks:
            status = "ok" if c.ok else "FAIL"
            bit = f"Check {c.name}: {status}"
            if c.exit_code is not None:
                bit += f" exit={c.exit_code}"
            if c.error:
                bit += f" error={c.error}"
            lines.append(bit)
            if not c.ok and c.stderr.strip():
                lines.append(f"  stderr: {c.stderr.strip()[:400]}")
    execution = observation.execution
    if isinstance(execution, HarnessTurnResult):
        lines.append(f"Executor status: {execution.status}")
        if execution.error:
            lines.append(f"Executor error: {execution.error}")
        if execution.messages:
            last = execution.messages[-1].content
            lines.append(f"Last executor output:\n{last[:800]}")
    if history_block.strip():
        lines.append(history_block.strip())
    lines.append("Produce the next concrete improvement and apply it in the workspace.")
    return "\n".join(lines)


_KEEP_GOAL_TAIL = (
    "Continue the same task goal. Observation, iteration, and eval are optional "
    "skills (rsiplat-observe, rsiplat-iterate, rsiplat-eval, rsiplat-compute) — "
    "not Host-forced steps. Do not stop after a compute probe. Host is not "
    "rewriting this goal."
)


def _summarize(execution: Any, checks: Sequence[CheckResult]) -> str:
    exec_bit = "exec=ok"
    if isinstance(execution, HarnessTurnResult):
        exec_bit = f"exec={execution.status}"
        if execution.error:
            exec_bit += f"({execution.error})"
    if not checks:
        return exec_bit + "; checks=none"
    failed = [c.name for c in checks if not c.ok]
    if failed:
        return f"{exec_bit}; checks_failed={','.join(failed)}"
    return f"{exec_bit}; checks_ok={len(checks)}"


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------


def harness_session_env(
    base: Mapping[str, str] | None = None,
    *,
    include_os: bool = False,
) -> dict[str, str]:
    """Build env for in-harness / work-container execute processes.

    Injects ``RSI_AGENT_GATE`` (socket path only — never keys) so in-session
    ``rsiplat`` CLI can reach the Host agent gate. When ``include_os`` is false
    (work-container path), only the gate and a small allow-list of non-secret
    RSI_* knobs are passed — host secrets stay at the policy boundary.
    """
    allow = (
        AGENT_GATE_ENV,
        "RSI_HARNESS",
        "RSI_SESSION_ID",
        "RSI_CONTAINER_WORKDIR",
        "RSI_EXEC_TIMEOUT_S",
        "RSI_TURN_TIMEOUT_S",
        "RSI_HARNESS_SURFACE",
        "RSI_HARNESS_PROFILE",
        "RSI_HARNESS_PLUGINS",
        "RSI_HARNESS_SKILLS",
        "RSI_AGENT_DRIVER",
        "RSI_AGENT_BASE_URL",
        "RSI_AGENT_MODEL",
        "RSI_AGENT_API_KEY_ENV",
        "RSI_STUB_COMPUTE_SMOKE",
        "RSI_CONNECT_ROLE",
        "RSI_CONNECT_IMAGE",
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TERM",
    )
    if include_os:
        env = dict(base) if base is not None else dict(os.environ)
    else:
        src = base if base is not None else os.environ
        env = {k: str(src[k]) for k in allow if k in src and src[k] is not None}
    gate = os.environ.get(AGENT_GATE_ENV)
    if not gate and base is not None:
        gate = base.get(AGENT_GATE_ENV)
    if not gate:
        gate = env.get(AGENT_GATE_ENV)
    if gate:
        env[AGENT_GATE_ENV] = str(gate)
    return env


class HarnessExecutor:
    """Product default execute: persistent harness session (Option A).

    Starts / resumes an open-source harness adapter on the agent workspace
    (``.rsi/`` + ``harness/<id>/``). Injects ``RSI_AGENT_GATE`` so the agent
    inside the session can ``rsiplat lease|wait|connect|release`` itself.

    When ``ctx.work`` is present, the turn runs *inside* the work container via
    ``WorkContainer.exec`` (`python -m rsiplat.runner.main ... --prompt …`) with
    gate env injected (no host secret dump). Otherwise the in-process adapter
    path is used. Never requests HEVAL.
    """

    def __init__(self, engine_id: str | None = None, *, timeout_s: int | None = None,
                 agent_driver: object | None = None):
        self.engine_id = (engine_id or os.environ.get("RSI_HARNESS") or "stub").strip().lower()
        self.timeout_s = timeout_s
        # Optional AgentDriverSpec/dict.  This is deliberately independent of
        # the target model's Host generation/serve_url.
        self.agent_driver = agent_driver
        self._harness: AgentHarness | None = None
        self._workdir: Path | None = None
        self._mode: str | None = None  # "work" | "inprocess"
        self._opening_brief_ready: bool = False

    def _ensure_started(self, ctx: AgentContext) -> AgentHarness:
        if self._harness is None:
            try:
                cls = ENGINE_CLASSES[self.engine_id]
            except KeyError as e:
                known = ", ".join(sorted(ENGINE_CLASSES))
                raise ValueError(
                    f"unknown harness {self.engine_id!r}; known open-source adapters: {known}"
                ) from e
            self._harness = cls()
            self._workdir = _workspace_of(ctx)
            # Ensure process-visible gate for in-session CLI / stub smoke.
            gate = os.environ.get(AGENT_GATE_ENV)
            config: dict[str, object] = {}
            if gate:
                config["agent_gate"] = gate
                os.environ.setdefault(AGENT_GATE_ENV, gate)
            driver = self.agent_driver
            if driver is None:
                driver = os.environ.get("RSI_AGENT_BASE_URL")
                if driver:
                    driver = {
                        "kind": os.environ.get("RSI_AGENT_DRIVER", "local_serve"),
                        "base_url": driver,
                        "model": os.environ.get("RSI_AGENT_MODEL", ""),
                        "api_key_env": os.environ.get("RSI_AGENT_API_KEY_ENV", ""),
                    }
            if driver is not None:
                if hasattr(driver, "to_dict"):
                    config["agent_driver"] = driver.to_dict()
                elif isinstance(driver, Mapping):
                    config["agent_driver"] = dict(driver)
                else:
                    raise TypeError("agent_driver must be AgentDriverSpec or mapping")
            self._harness.start(workdir=self._workdir, config=config)
            self._mode = "inprocess"
            # Product hard step: materialize opening brief on disk at session start.
            # First run_turn still injects it as the leading user message.
            try:
                from rsiplat.initialization import write_opening_brief

                write_opening_brief(self._workdir, ctx=ctx, engine_id=self.engine_id)
                self._opening_brief_ready = True
            except Exception:
                self._opening_brief_ready = False
        return self._harness

    def _run_turn_in_work(self, work: Any, prompt: str) -> HarnessTurnResult:
        if self.engine_id not in ENGINE_CLASSES:
            known = ", ".join(sorted(ENGINE_CLASSES))
            return HarnessTurnResult(
                messages=(),
                status="error",
                error=f"unknown harness {self.engine_id!r}; known open-source adapters: {known}",
            )
        timeout = self.timeout_s or _exec_timeout_s(
            int(getattr(getattr(work, "spec", None), "timeout_s", 300) or 300)
        )
        workdir = os.environ.get("RSI_CONTAINER_WORKDIR") or "/workspace"
        argv = [
            "python",
            "-m",
            "rsiplat.runner.main",
            "--harness",
            self.engine_id,
            "--workdir",
            workdir,
            "--prompt",
            prompt,
        ]
        session_id = os.environ.get("RSI_SESSION_ID")
        if session_id:
            argv.extend(["--session-id", session_id])
        # Gate path only — no host secret baking into the unit.
        exec_env = harness_session_env(include_os=False)
        try:
            res = work.exec(argv, timeout_s=timeout, env=exec_env or None)
        except Exception as e:
            return HarnessTurnResult(messages=(), status="error", error=f"work.exec failed: {e}")
        self._mode = "work"
        return _parse_runner_stdout(
            getattr(res, "stdout", "") or "",
            stderr=getattr(res, "stderr", "") or "",
            exit_code=getattr(res, "exit_code", None),
            timed_out=bool(getattr(res, "timed_out", False)),
            timeout_s=timeout,
        )

    def _with_opening_brief(self, ctx: AgentContext, prompt: str, workspace: Path) -> str:
        """Prepend opening brief once per workspace session (product hard step)."""
        from rsiplat.initialization import prepare_turn_prompt

        goal = None
        task = getattr(ctx, "task", None)
        if task is not None:
            goal = str(getattr(task, "goal", "") or "").strip() or None
        return prepare_turn_prompt(
            workspace,
            prompt,
            ctx=ctx,
            engine_id=self.engine_id,
            goal=goal,
        )

    def run_turn(self, ctx: AgentContext, prompt: str) -> HarnessTurnResult:
        """One harness turn on the agent workspace (Option A same-session).

        Default: in-process adapter on ``_workspace_of(ctx)`` so ``.rsi/`` +
        ``harness/<id>/`` stay the persistent session surface. Opt into the
        isolated ``work.exec(runner --prompt)`` path with ``RSI_HARNESS_IN_WORK=1``
        (agent-runner image / explicit container execute).

        Product hard step: the first turn's user content includes the opening
        brief (names ``.rsi/inventory.json``); later turns are unchanged.
        """
        in_work = (os.environ.get("RSI_HARNESS_IN_WORK") or "").strip() in {"1", "true", "yes"}
        if in_work and getattr(ctx, "work", None) is not None:
            try:
                work = _ensure_work(ctx)
            except Exception as e:
                return HarnessTurnResult(
                    messages=(),
                    status="error",
                    error=f"work container start failed: {e}",
                )
            if work is not None:
                # Container path: runner.main also prepares the brief; still
                # prepend here so the argv prompt already carries it.
                ws = _workspace_of(ctx)
                turn_prompt = self._with_opening_brief(ctx, prompt, ws)
                return self._run_turn_in_work(work, turn_prompt)
        harness = self._ensure_started(ctx)
        assert self._workdir is not None
        turn_prompt = self._with_opening_brief(ctx, prompt, self._workdir)
        return harness.run_turn(turn_prompt, session_id=os.environ.get("RSI_SESSION_ID"))

    def execute(self, ctx: AgentContext, plan: Any) -> HarnessTurnResult:
        return self.run_turn(ctx, _plan_prompt(plan))

    def stop(self) -> None:
        if self._harness is not None:
            self._harness.stop()
            self._harness = None
            self._workdir = None
        self._mode = None


EXECUTE_MODE_ENV = "RSI_EXECUTE_MODE"
_HARNESS_MODES = frozenset({"", "harness", "session"})
_CONNECT_CLI_MODES = frozenset({"connect-cli", "connect", "cli"})
_LEGACY_REJECTED = frozenset({"legacy-prompt", "legacy", "prompt"})


def resolve_execute_mode(raw: str | None = None) -> str:
    """Return ``harness`` (product default) or ``connect-cli`` (scaffold).

    Unset / empty / ``harness`` / ``session`` → harness session path.
    ``connect-cli`` (aliases ``connect``, ``cli``) → Host ConnectCliExecutor
    scaffold / smoke only.
    ``legacy-prompt`` (and aliases) raise — no silent Host prompt-feed.
    """
    v = (raw if raw is not None else os.environ.get(EXECUTE_MODE_ENV, "")).strip().lower()
    if v in _LEGACY_REJECTED:
        raise ValueError(
            f"{EXECUTE_MODE_ENV}={v!r} is removed; product execute is harness session "
            "(HarnessExecutor). Use connect-cli only for scaffold/smoke ConnectCliExecutor."
        )
    if v in _CONNECT_CLI_MODES:
        return "connect-cli"
    if v in _HARNESS_MODES:
        return "harness"
    raise ValueError(
        f"unknown {EXECUTE_MODE_ENV}={v!r}; use harness (default) or connect-cli "
        f"(scaffold). legacy-prompt is rejected."
    )


def build_executor(engine_id: str | None = None):
    """Factory: product default ``HarnessExecutor``; scaffold ``ConnectCliExecutor``.

    ``RSI_EXECUTE_MODE`` unset / ``harness`` → ``HarnessExecutor(engine_id)``.
    ``connect-cli`` → ``ConnectCliExecutor()`` (scaffold / smoke only).
    """
    mode = resolve_execute_mode()
    if mode == "connect-cli":
        return ConnectCliExecutor()
    return HarnessExecutor(engine_id)


class ConnectCliExecutor:
    """Scaffold / smoke Host-side lease→connect path (NOT product main).

    Flow (gate-mediated; no keys / no rjob / no sandboxctl on the agent surface)::

        rsiplat lease request → wait → connect [-- argv] → release

    Kept for demos and ``RSI_EXECUTE_MODE=connect-cli``. Product Option A
    execute is ``HarnessExecutor``; the in-session agent calls the same CLI.
    Writes an agent-visible marker under ``<workspace>/.rsi/``. Does **not**
    call ``work.exec(runner --prompt)``.
    """

    MARKER_REL = Path(".rsi") / "connect_marker.txt"
    LAST_CONNECT_REL = Path(".rsi") / "last_connect.json"
    # Relative to unit workdir (local: unit dir; mock-rjob: /job staging).
    UNIT_MARKER = "rsi_connect_marker.txt"

    def __init__(
        self,
        *,
        role: str | None = None,
        image: str | None = None,
        connect_argv: Sequence[str] | None = None,
        timeout_s: int | None = None,
    ) -> None:
        self.role = (role or os.environ.get("RSI_CONNECT_ROLE") or "env").strip()
        self.image = (image or os.environ.get("RSI_CONNECT_IMAGE") or "local:connect-cli").strip()
        self._fixed_argv = tuple(connect_argv) if connect_argv is not None else None
        self.timeout_s = timeout_s

    def _default_connect_argv(self, prompt: str) -> list[str]:
        # Relative marker: works for LocalProcessBackend (cwd=unit) and
        # MockRjobBackend (cwd=staging=/job). Do not embed absolute /job inside
        # python -c — argv rewrite only maps standalone path tokens.
        note = (prompt or "continue")[:200]
        marker = self.UNIT_MARKER
        code = (
            "from pathlib import Path; "
            f"Path({marker!r}).write_text('connect-cli-ok\\n'); "
            "print('connect-cli-ok'); "
            f"print('plan_note=' + {note!r})"
        )
        return ["python", "-c", code]

    def run_turn(self, ctx: AgentContext, prompt: str) -> HarnessTurnResult:
        from rsiplat.agent_gate import AGENT_GATE_ENV, call_gate, gate_endpoint_from_env

        try:
            sock = gate_endpoint_from_env()
        except Exception as e:
            return HarnessTurnResult(
                messages=(),
                status="error",
                error=f"agent gate not available ({AGENT_GATE_ENV}): {e}",
            )

        timeout = self.timeout_s or _exec_timeout_s(120)
        argv = list(self._fixed_argv) if self._fixed_argv is not None else self._default_connect_argv(prompt)
        lid: str | None = None
        entry: dict[str, object] | None = None

        def _call(req: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            return call_gate(sock, req, timeout_s=float(timeout_s if timeout_s is not None else timeout))

        try:
            req = _call(
                {
                    "op": "lease.request",
                    "role": self.role,
                    "image": self.image,
                    "timeout_s": timeout,
                    "gpu": 0,
                },
                timeout_s=30.0,
            )
            if not req.get("ok"):
                err = req.get("error") or req
                return HarnessTurnResult(messages=(), status="error", error=f"lease.request failed: {err}")
            lid = str(req["result"]["id"])

            wait = _call(
                {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": min(60, timeout)},
                timeout_s=float(min(90, timeout + 30)),
            )
            if not wait.get("ok"):
                err = wait.get("error") or wait
                return HarnessTurnResult(messages=(), status="error", error=f"lease.wait failed: {err}")
            entry = (wait.get("result") or {}).get("entry")
            if isinstance(entry, dict):
                blob = json.dumps(entry).lower()
                if "begin" in blob and "private" in blob:
                    return HarnessTurnResult(
                        messages=(),
                        status="error",
                        error="machine entry leaked key material; refused",
                    )

            conn = _call(
                {
                    "op": "lease.connect",
                    "id": lid,
                    "argv": argv,
                    "timeout_s": timeout,
                },
                timeout_s=float(timeout + 30),
            )
            if not conn.get("ok"):
                err = conn.get("error") or conn
                return HarnessTurnResult(messages=(), status="error", error=f"lease.connect failed: {err}")
            result = conn.get("result") or {}
            stdout = str(result.get("stdout") or "")
            stderr = str(result.get("stderr") or "")
            exit_code = result.get("exit_code")
            if result.get("timed_out"):
                return HarnessTurnResult(
                    messages=(),
                    status="error",
                    error=f"connect timed out after {timeout}s",
                )
            if exit_code not in (0, None):
                return HarnessTurnResult(
                    messages=(),
                    status="error",
                    error=f"connect exit_code={exit_code}; stderr={stderr[-800:]}",
                )

            # Agent-visible workplace markers (observe / cycles still apply).
            workspace = _workspace_of(ctx)
            rsi_dir = workspace / ".rsi"
            rsi_dir.mkdir(parents=True, exist_ok=True)
            marker_path = workspace / self.MARKER_REL
            marker_path.write_text("connect-cli-ok\n", encoding="utf-8")
            last = {
                "ok": True,
                "lease_id": lid,
                "role": self.role,
                "image": self.image,
                "entry": entry,
                "exit_code": exit_code,
                "stdout_tail": stdout[-500:],
                "marker": str(self.MARKER_REL),
                "unit_marker": self.UNIT_MARKER,
                "heval_requested": False,
                "execute_mode": "connect-cli",
            }
            (workspace / self.LAST_CONNECT_REL).write_text(
                json.dumps(last, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            msg = (
                f"connect-cli ok lease={lid} exit={exit_code} "
                f"marker={self.MARKER_REL.as_posix()}"
            )
            return HarnessTurnResult(
                messages=(HarnessMessage(role="assistant", content=msg),),
                status="ok",
            )
        except Exception as e:
            return HarnessTurnResult(messages=(), status="error", error=f"connect-cli execute failed: {e}")
        finally:
            if lid is not None:
                try:
                    _call({"op": "lease.release", "id": lid}, timeout_s=30.0)
                except Exception:
                    pass

    def execute(self, ctx: AgentContext, plan: Any) -> HarnessTurnResult:
        return self.run_turn(ctx, _plan_prompt(plan))

    def stop(self) -> None:
        return None



# ---------------------------------------------------------------------------
# Observe
# ---------------------------------------------------------------------------


class PassThroughObserver:
    """Legacy observe = the executor result itself (agent may still inject this)."""

    def test_observe(self, ctx: AgentContext, execution: Any) -> Any:
        return execution


class WorkspaceObserver:
    """Run agent-visible internal checks in the workspace; never HEVAL.

    Checks come from (in order): constructor ``checks``, else discovery via
    ``RSI_INTERNAL_CHECKS`` env or ``<workspace>/.rsi/checks.json``.
    """

    def __init__(
        self,
        checks: Sequence[CheckSpec] | None = None,
        *,
        discover: bool = True,
    ) -> None:
        self._fixed = tuple(checks) if checks is not None else None
        self._discover = discover

    def test_observe(self, ctx: AgentContext, execution: Any) -> Observation:
        workspace = _workspace_of(ctx)
        if self._fixed is not None:
            specs = self._fixed
        elif self._discover:
            specs = discover_checks(workspace)
        else:
            specs = ()
        work = None
        check_source = "workspace"
        if getattr(ctx, "work", None) is not None:
            try:
                work = _ensure_work(ctx)
                if work is not None:
                    check_source = "work-container"
            except Exception as e:
                # Surface start failure as a synthetic failed check rather than HEVAL.
                fail = CheckResult(name="work-container", ok=False, error=str(e))
                summary = _summarize(execution, (fail,))
                ctx.log("observe", summary=summary, n_checks=1, ok=False, heval=False)
                return Observation(
                    execution=execution,
                    checks=(fail,),
                    summary=summary,
                    ok=False,
                    workspace=str(workspace),
                    meta={"heval_requested": False, "check_source": "work-container-error"},
                )
        results = tuple(run_check(spec, workspace, work=work) for spec in specs)
        ok = _execution_ok(execution) and all(c.ok for c in results)
        summary = _summarize(execution, results)
        ctx.log(
            "observe",
            summary=summary,
            n_checks=len(results),
            ok=ok,
            heval=False,
        )
        return Observation(
            execution=execution,
            checks=results,
            summary=summary,
            ok=ok,
            workspace=str(workspace),
            meta={"heval_requested": False, "check_source": check_source},
        )


# ---------------------------------------------------------------------------
# Reflect / Improve
# ---------------------------------------------------------------------------


class NextPlanImprover:
    """Legacy: next plan is the observation object itself."""

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> Any:
        return observation


class KeepGoalImprover:
    """DEPRECATED — non-product Host InnerLoop path.

    Keeps the original execute goal instead of Host-rewriting the next prompt.
    Product default is free exploration in the harness session; do not teach
    KeepGoal as the main path. Retained for transitional ``KernelCycleImprover``
    wiring and tests.
    """

    def __init__(self, goal: str | None = None) -> None:
        self._goal = (goal or "").strip() or None

    def set_goal(self, goal: str | None) -> None:
        g = (goal or "").strip()
        if g:
            self._goal = g

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> ImprovementPlan:
        if not isinstance(observation, Observation):
            observation = Observation(
                execution=observation,
                checks=(),
                summary=_summarize(observation, ()),
                ok=_execution_ok(observation),
            )
        selected_id: str | None = None
        compat = getattr(ctx, "compatibility", None)
        if compat is not None:
            targets = getattr(compat, "targets", ()) or ()
            resources = getattr(compat, "resources", None)
            chosen = pick_selected_target(targets, available_resources=resources)
            if chosen is not None:
                selected_id = chosen.id
        base = self._goal or "Continue the current task goal."
        prompt = base + "\n\n" + _KEEP_GOAL_TAIL
        meta: dict[str, object] = {
            "planner": "keep-goal",
            "heval_requested": False,
        }
        if selected_id is not None:
            meta["selected_target"] = selected_id
        plan = ImprovementPlan(
            prompt=prompt,
            rationale=observation.summary or "keep-goal",
            based_on_ok=observation.ok,
            meta=meta,
        )
        ctx.log(
            "improve",
            planner="keep-goal",
            based_on_ok=plan.based_on_ok,
            selected_target=selected_id,
        )
        return plan



class StrategyPlanImprover:
    """Reflect/improve via an injectable ``PlannerStrategy`` (no nested loop)."""

    def __init__(self, strategy: PlannerStrategy) -> None:
        self.strategy = strategy

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> ImprovementPlan:
        if not isinstance(observation, Observation):
            observation = Observation(
                execution=observation,
                checks=(),
                summary=_summarize(observation, ()),
                ok=_execution_ok(observation),
            )
        return self.strategy.plan(ctx, observation)


class ExecutorPlanImprover:
    """Optional: refine the next prompt with one extra harness turn.

    Reuses the *same* ``HarnessExecutor`` instance (already started by execute)
    so there is no second ``start`` and no nested ``KernelCycleImprover``.
    Falls back to the deprecated template plan if the planner turn errors.
    Non-product Host scaffolding.
    """

    def __init__(self, executor: HarnessExecutor) -> None:
        from rsiplat.runner.legacy_improve import TemplatePlanImprover

        self.executor = executor
        self._template = TemplatePlanImprover()

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> ImprovementPlan:
        draft = self._template.reflect_improve(ctx, observation)
        ask = (
            "Reply with ONLY the next execute prompt for the RSI loop.\n\n"
            f"{draft.prompt[:2000]}"
        )
        result = self.executor.run_turn(ctx, ask)
        if result.status != "ok" or not result.messages:
            return draft
        content = result.messages[-1].content.strip() or draft.prompt
        return ImprovementPlan(
            prompt=content,
            rationale=draft.rationale,
            based_on_ok=draft.based_on_ok,
            meta={"planner": "executor-turn", "fallback": "template"},
        )


# ---------------------------------------------------------------------------
# InnerLoop Improver: one kernel cycle per step
# ---------------------------------------------------------------------------


class KernelCycleImprover:
    """One ``InnerLoop.step`` = one Execute → Observe → Improve cycle.

    **Not the product default.** Product path is free exploration inside a
    harness session; Host does not stage this InnerLoop as the main story.
    This class remains for tests, recursive wrapping, and transitional Host
    loops.

    Defaults when used (deprecated KeepGoal wrapping):
    * observe = ``WorkspaceObserver`` (runs only if checks exist; no HEVAL)
    * improve = ``KeepGoalImprover`` (deprecated; does not replace the goal)
    * persist = append ``.rsi/cycles.jsonl`` after each completed cycle
    * first plan = ``initial_plan`` arg, else ``.rsi/initial_plan.json`` from
      ``WorkplaceInitializer`` when ``seed_from_workplace=True``

    ``agent_owned=False`` no longer auto-selects ``TemplatePlanImprover``;
    pass ``improver=`` explicitly for that shelved Host-written next-prompt path.

    Set ``planner_via_executor=True`` to refine the next prompt with one
    extra turn on the same harness (still no nested cycle / double-start).
    Set ``persist_cycles=False`` to disable workplace JSONL writes.

    Pair with initialization::

        InnerLoop(host, KernelCycleImprover(),
                  initializer=default_workplace_initializer())

    For recursive Level-n RSI, pass a ``RecursiveSubject`` (or any Executor)
    via ``executor=`` so the same Improver / three-block shape runs with a
    different Execute meaning — no second loop language.
    """

    def __init__(
        self,
        engine_id: str | None = None,
        *,
        executor=None,
        tester=None,
        improver=None,
        stop_on_executor_error: bool = True,
        planner_via_executor: bool = False,
        checks: Sequence[CheckSpec] | None = None,
        persist_cycles: bool = True,
        initial_plan: Any = None,
        seed_from_workplace: bool = True,
        agent_owned: bool | None = None,
    ) -> None:
        if executor is not None:
            self.executor = executor
        else:
            # Product default: HarnessExecutor (engine via RSI_HARNESS / arg).
            # RSI_EXECUTE_MODE=connect-cli → ConnectCliExecutor scaffold only.
            self.executor = build_executor(engine_id)
        if tester is None:
            tester = WorkspaceObserver(checks=checks)
        if agent_owned is None:
            raw = (os.environ.get("RSI_AGENT_OWNED_LOOP") or "").strip().lower()
            if raw in {"0", "false", "no", "off"}:
                agent_owned = False
            elif raw in {"1", "true", "yes", "on"}:
                agent_owned = True
            else:
                agent_owned = True
        self.agent_owned = bool(agent_owned)
        if improver is None:
            if planner_via_executor:
                if not isinstance(self.executor, HarnessExecutor):
                    raise TypeError(
                        "planner_via_executor requires a HarnessExecutor; "
                        "got custom executor={0!r}".format(type(self.executor).__name__)
                    )
                improver = ExecutorPlanImprover(self.executor)
            elif self.agent_owned:
                improver = KeepGoalImprover(
                    goal=_plan_prompt(initial_plan) if initial_plan is not None else None
                )
            else:
                # TemplatePlanImprover (Host-written next prompt) is shelved —
                # not auto-selected via agent_owned=False / RSI_AGENT_OWNED_LOOP=0.
                # Legacy tests must pass improver=TemplatePlanImprover() explicitly.
                raise ValueError(
                    "agent_owned=False no longer auto-wires TemplatePlanImprover "
                    "(Host-written next prompt). Pass improver= explicitly for "
                    "legacy tests, or leave agent_owned default (deprecated KeepGoal)."
                )
        elif self.agent_owned and isinstance(improver, KeepGoalImprover) and initial_plan is not None:
            improver.set_goal(_plan_prompt(initial_plan))
        self.kernel = ThreeBlockKernel(self.executor, tester, improver)
        self.stop_on_executor_error = stop_on_executor_error
        self.persist_cycles = persist_cycles
        self.seed_from_workplace = seed_from_workplace
        self.last: CycleResult | None = None
        self._next_plan: Any = initial_plan
        self._seeded_from_workplace = False

    def _maybe_seed_plan(self, ctx: AgentContext) -> None:
        """Load workplace initial plan once if no plan was supplied yet."""
        if self._next_plan is not None or not self.seed_from_workplace:
            return
        if self._seeded_from_workplace:
            return
        self._seeded_from_workplace = True
        loaded = load_workplace_initial_plan(_workspace_of(ctx))
        if loaded is None:
            return
        meta: dict[str, object] = {"planner": "workplace-init", "heval_requested": False}
        compat = getattr(ctx, "compatibility", None)
        if compat is not None:
            chosen = pick_selected_target(
                getattr(compat, "targets", ()) or (),
                available_resources=getattr(compat, "resources", None),
            )
            if chosen is not None:
                meta["selected_target"] = chosen.id
        self._next_plan = ImprovementPlan(
            prompt=loaded["prompt"],
            rationale=loaded.get("rationale") or "workplace initial plan",
            based_on_ok=None,
            meta=meta,
        )
        keep = getattr(self.kernel, "improver", None)
        if isinstance(keep, KeepGoalImprover):
            keep.set_goal(loaded["prompt"])
        ctx.log(
            "seed_plan",
            source="workplace",
            heval=False,
            selected_target=meta.get("selected_target"),
        )

    def step(self, ctx: AgentContext, i: int) -> bool:
        self._maybe_seed_plan(ctx)
        self.last = self.kernel.run_once(ctx, self._next_plan)
        self._next_plan = self.last.improvement
        if self.persist_cycles:
            workspace = _workspace_of(ctx)
            persist_cycle(
                workspace,
                cycle=i,
                observation=self.last.observation,
                improvement=self.last.improvement,
                execution=self.last.execution,
            )
            ctx.log("cycle_persist", cycle=i, path=str(workspace / ".rsi" / "cycles.jsonl"))
        execution = self.last.execution
        if self.stop_on_executor_error and isinstance(execution, HarnessTurnResult):
            if execution.status != "ok":
                return False
        return True

    def stop(self) -> None:
        stop = getattr(self.executor, "stop", None)
        if callable(stop):
            stop()


__all__ = [
    "CHECKS_REL",
    "CheckResult",
    "CheckSpec",
    "ConnectCliExecutor",
    "EXECUTE_MODE_ENV",
    "ExecutorPlanImprover",
    "HarnessExecutor",
    "ImprovementPlan",
    "KeepGoalImprover",
    "KernelCycleImprover",
    "NextPlanImprover",
    "Observation",
    "PassThroughObserver",
    "PlannerStrategy",
    "StrategyPlanImprover",
    "WorkspaceObserver",
    "build_executor",
    "discover_checks",
    "format_history_for_prompt",
    "harness_session_env",
    "persist_cycle",
    "read_cycles",
    "resolve_execute_mode",
    "run_check",
]
