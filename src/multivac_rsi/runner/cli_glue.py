"""Shared glue base: unified AgentHarness → open-source CLI/SDK engines.

Glue is platform-owned wiring. Agents iterate the HarnessSurface tree, not
this module (unless a future overlay explicitly allows it).
"""

from __future__ import annotations

import os
import re
import select
import shutil
import subprocess
import time
from pathlib import Path
from typing import Mapping, Sequence

try:
    import pty
except ImportError:  # Windows has no termios/PTY; use the pipe path below.
    pty = None

from multivac_rsi.runner.turn_deadline import capped_limit, safe_subprocess_timeout
from multivac_rsi.runner.harness import (
    HarnessCapabilities,
    HarnessMessage,
    HarnessTurnResult,
    accepted_proprietary_harnesses,
    require_open_source,
)
from multivac_rsi.runner.workspace import HarnessSurface

_PROXY_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_BAD_PROXY_MARKERS = ("kubebrain", "httpproxy-headless", ":3128")


def scrub_cluster_pip_proxy(env: dict[str, str] | None = None) -> tuple[str, ...]:
    """Drop kubebrain pip-proxy env (hangs NewAPI/Codex). Never logs values."""
    target = os.environ if env is None else env
    dropped: list[str] = []
    for key in _PROXY_KEYS:
        val = target.get(key) or ""
        low = val.lower()
        if any(m in low for m in _BAD_PROXY_MARKERS):
            target.pop(key, None)
            dropped.append(key)
    return tuple(dropped)


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\r")

#: How much of a failing engine's own output a turn error carries.  Enough for
#: a traceback with its context, short enough to sit in a run's report.
_ERROR_OUTPUT_CHARS = 4000


def _why_it_stopped(spoke: str, returncode: int) -> str:
    """The exit code, plus the engine's last words when it left any.

    Under a PTY both of a process's streams arrive on the master, so ``stderr``
    is empty for exactly the engines that require a terminal -- and those were
    the ones whose failures reported nothing but ``exit N``.  A turn could run
    for a quarter of an hour, write a candidate, and stop with no record of
    what it was doing, which is not something a later reader can recover.
    """
    label = "exit " + str(returncode)
    spoke = (spoke or "").strip()
    if not spoke:
        return label
    if len(spoke) > _ERROR_OUTPUT_CHARS:
        spoke = "...(earlier output dropped)...\n" + spoke[-_ERROR_OUTPUT_CHARS:]
    return label + ": " + spoke


class CliHarnessGlue:
    """Base adapter that binds an engine id to a command and a surface tree."""

    engine_id: str = ""
    open_source: bool = True
    license_note: str = "MIT/Apache-2.0 (verify per package)"
    # Candidate executables searched on PATH / optional install prefixes.
    binary_candidates: tuple[str, ...] = ()
    # Optional env pointing at install root, e.g. /opt/harness/codex
    install_env: str = ""
    # Some CLIs (OpenCode, Pi) hang on non-TTY pipes; allocate a PTY when True.
    needs_pty: bool = False
    # The adapter exports the session as a native trace (see trace_sources).
    native_trace_export: bool = False
    # The adapter exports a resumable native checkpoint of the session
    # (runner/native_checkpoint.py). Declared per engine, like the trace,
    # so the Host's retention asks the engine instead of naming one.
    native_checkpoint_export: bool = False
    # Every model request the engine makes goes to the configured driver
    # endpoint with the scoped key, so a Host budget proxy can meter it.
    driver_proxy_routed: bool = False
    # The packaged platform skills are seeded into this engine's surface,
    # where the engine discovers them.  Declared rather than a set of engine
    # names in runner/skills.py, which an added engine was simply missing
    # from: Claude Code renders a profile instead and reads no surface skills.
    platform_skills: bool = True
    # The engine installs a configured ``agent.harness_profile`` as its own
    # profile.  Declared rather than a set of engine names in self_iteration.
    harness_profile: bool = False
    # How the turn prompt reaches the engine. A prompt in argv is readable from
    # /proc by every process in the sandbox, the Agent's own among them, so a
    # task prompt naming a command the Agent later kills by matching command
    # lines makes the Agent's own session a match for it -- that is how a
    # tasr26 turn SIGTERMed itself. Under "stdin" an engine with needs_pty
    # takes it from a file while its output goes to the PTY; "sdk" never
    # builds a command line at all.
    prompt_delivery: str = "argv"
    #: The engine's own tool that opens an image file and shows it to the
    #: model, or ``None``. Switched on only when the configured driver declares
    #: ``image_input`` (see ``image_input_enabled``); otherwise the adapter
    #: keeps the engine text-only, as before.
    image_file_tool: str | None = None
    #: What this engine's model requests carry that a model or gateway may
    #: refuse. Every engine here sends its instructions as a system prompt and
    #: tool results back as tool-role messages, in its protocol's own shape;
    #: ``multivac_rsi.observation.capabilities`` matches them per protocol against
    #: a run's ``observation.driver_models`` (a gateway that refuses a system
    #: message on chat completions refuses pi, opencode and dsh, not
    #: claude-code on Messages).
    driver_request_features: tuple = ("system_message", "tool_role")

    #: Which environment names carry each gateway setting, most specific first.
    #: Declaring them is what lets one run config mean one thing for every
    #: engine; before this, each engine read its own names in its own order.
    driver_settings: Mapping[str, tuple] = {}
    #: What a setting is when nothing names it.
    driver_defaults: Mapping[str, str] = {}

    #: Gateway settings a run must supply once this engine is talking to a
    #: gateway at all.  Declared so that a model a run forgot to select is one
    #: error with one wording: it used to be a different one per engine, and
    #: for two of them no error at all -- Codex wrote a profile with no model
    #: line in it and DSH left the model to whatever its SDK defaults to.
    #: An engine checks them where it takes the gateway into use, because an
    #: engine with no configured endpoint is not talking to one and keeps
    #: whatever its own CLI or SDK does by itself.
    driver_required: tuple[str, ...] = ()

    def driver_setting(self, name: str) -> str:
        """One gateway setting, with the precedence every engine shares.

        The agent driver a run configured wins over the process environment,
        across every name it declares: a run config that selects a model must
        reach the harness, whichever harness it is, and a worker image that
        still carries a harness-specific name from some earlier run must not
        outrank it.  Within one source the engine's own name comes first.
        """
        names = self.driver_settings.get(name, ())
        for source in (getattr(self, "_agent_driver_env", None) or {}, os.environ):
            for key in names:
                value = str(source.get(key) or "").strip()
                if value:
                    return value
        return self.driver_defaults.get(name, "")

    @classmethod
    def image_tool_removed_by(cls, env: Mapping[str, str]) -> str | None:
        """Why this engine, configured by ``env``, has no ``image_file_tool``; ``None`` when it keeps it.

        The class attribute says what the engine *can* do; a configuration
        option may remove the tool (DSH's ``RSI_DSH_FILE_TOOLS=shell``). The
        observation preflight reads this with the role's own environment, so
        it never reports image delivery the configured engine cannot perform.
        """
        return None

    def image_input_enabled(self) -> bool:
        """Whether the configured driver declares image input and this engine can use it.

        The declaration is the driver's (``agent.driver.image_input``, exported
        as ``RSI_AGENT_IMAGE_INPUT``), never a model-name guess; an engine with
        no image tool ignores it.
        """
        if not self.image_file_tool:
            return False
        for source in (getattr(self, "_agent_driver_env", None) or {}, os.environ):
            value = str(source.get("RSI_AGENT_IMAGE_INPUT") or "").strip()
            if value:
                return value == "1"
        return False

    def gateway_settings(self) -> dict[str, str]:
        """Every declared setting, resolved once and nothing required of them."""
        return {name: self.driver_setting(name) for name in self.driver_settings}

    def gateway(self) -> dict[str, str]:
        """Every declared setting, resolved once, with what a run must supply checked."""
        from multivac_rsi.runner.provider_config import unconfigured

        values = self.gateway_settings()
        for name in self.driver_required:
            if not values.get(name):
                raise ValueError(unconfigured(self.engine_id, name, self.driver_settings))
        return values

    def gateway_document(self, **context: object):
        """What this engine writes to configure the gateway, or ``None``.

        ``None`` is not an omission: DSH passes the gateway to its SDK as call
        arguments and Claude Code exports it as environment, so neither has a
        file to declare.  Both still declare their settings and requirements.
        """
        return None

    def gateway_config_path(self) -> Path:
        """Where the document goes; only an engine that has one implements it."""
        raise NotImplementedError(f"{self.engine_id} configures no gateway file")

    def write_gateway_config(self, **context: object) -> Path | None:
        """Resolve, check and write this engine's gateway configuration."""
        document = self.gateway_document(**context)
        if document is None:
            # Nothing to write: either the engine configures the gateway some
            # other way, or no gateway is configured and the CLI keeps its own.
            return None
        path = self.gateway_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document.render(), encoding="utf-8")
        return path

    def __init__(self) -> None:
        self._workdir: Path | None = None
        self._surface: HarnessSurface | None = None
        self._started = False
        self._binary: str | None = None
        self._serve_url: str | None = None
        self._agent_driver_env: dict[str, str] = {}

    def capabilities(self) -> HarnessCapabilities:
        present = self.resolve_binary() is not None
        notes = [self.license_note, f"surface=harness/{self.engine_id}"]
        if not present:
            notes.append("engine binary not installed in this image")
        return HarnessCapabilities(
            name=self.engine_id,
            open_source=self.open_source,
            sessions=True,
            tools=True,
            subagents=False,
            notes=tuple(notes),
            native_trace_export=self.native_trace_export,
            native_checkpoint_export=self.native_checkpoint_export,
        )

    def search_prefixes(self) -> list[Path]:
        """The install roots an engine binary is looked for under, in order.

        Built here and read twice -- by :meth:`resolve_binary`, which looks in
        them, and by the not-installed refusal, which names them. Written twice
        they drifted, and the refusal was the copy that was wrong: it offered
        ``$INSTALL_PREFIX``, a variable nothing reads, for an engine that
        declares no ``install_env``; it said it had searched ``$X`` for an
        engine whose ``install_env`` is declared but unset, which is the one
        case this skips; and it never mentioned ``/opt/harness/<engine_id>``,
        which is always searched. A sentence about a search belongs to the
        search.
        """
        prefixes: list[Path] = []
        # Only a variable with something in it: an unset one contributes no
        # root, and the refusal says so rather than claiming this looked there.
        declared = os.environ.get(self.install_env or "") or ""
        if declared:
            prefixes.append(Path(declared))
        prefixes.append(Path(f"/opt/harness/{self.engine_id}"))
        # :full / host extract cache: /opt/harness/bin/<engine>
        prefixes.append(Path("/opt/harness"))
        return prefixes

    def unset_install_env(self) -> str | None:
        """This engine's install-prefix variable, when declared with nothing in it."""
        return self.install_env if self.install_env and not os.environ.get(self.install_env) else None

    def resolve_binary(self) -> str | None:
        prefixes = self.search_prefixes()
        for cand in self.binary_candidates:
            p = Path(cand)
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
            which = shutil.which(cand)
            if which:
                return which
            for root in prefixes:
                for sub in (root / "bin" / cand, root / cand):
                    if sub.is_file() and os.access(sub, os.X_OK):
                        return str(sub)
        return None

    def attach_for_export(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        """Bind to a workdir whose session runs in another process, so ``trace_sources`` can list it.

        Starts nothing and writes nothing: no binary, no environment, no
        surface files (``runner.main --export-native-trace``).
        """
        self._workdir = Path(workdir)
        mr = config.get("mount_root") if config else None
        self._surface = HarnessSurface(self._workdir, self.engine_id, mount_root=mr)  # type: ignore[arg-type]

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        require_open_source(self.capabilities(), accepted=accepted_proprietary_harnesses(os.environ))
        scrub_cluster_pip_proxy()
        self._workdir = Path(workdir)
        mr = config.get("mount_root") if config else None
        self._surface = HarnessSurface(self._workdir, self.engine_id, mount_root=mr)  # type: ignore[arg-type]
        self._surface.ensure()
        self._binary = self.resolve_binary()
        # Host-attached generation serve_url (config field only; engines keep
        # their own OPENAI_BASE_URL / provider wiring unless a wrapper sets it).
        serve_url = config.get("serve_url") if config else None
        self._serve_url = str(serve_url) if serve_url else None
        if self._serve_url:
            os.environ.setdefault("RSI_SERVE_URL", self._serve_url)
        # Agent driver is separate from the target generation serve URL.  A
        # local model-server endpoint may drive Codex/DSH/OpenCode/Pi without
        # making the trained model the controller by accident.
        driver_cfg = config.get("agent_driver") if config else None
        self._agent_driver_env = {}
        if isinstance(driver_cfg, Mapping):
            try:
                from multivac_rsi.agent_driver import AgentDriverSpec, driver_env

                # The selected driver is already the shared typed contract.
                # Rebuilding a hand-picked subset silently loses new protocol
                # fields and can override the correctly configured child env.
                spec = AgentDriverSpec(**dict(driver_cfg))
                self._agent_driver_env = driver_env(spec)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid agent driver configuration: {exc}") from exc
            if spec.api_key_env:
                key = os.environ.get(spec.api_key_env)
                if not key:
                    raise ValueError("configured agent driver credential environment variable is missing")
                self._agent_driver_env["OPENAI_API_KEY"] = key
        gen = None
        if config:
            gen = config.get("harness_generation") or config.get("generation_id")
        if gen or self._serve_url:
            rsi = self._workdir / ".rsi"
            rsi.mkdir(parents=True, exist_ok=True)
            if self._serve_url:
                (rsi / "serve_url").write_text(self._serve_url + "\n", encoding="utf-8")
            if gen:
                (rsi / "harness_generation").write_text(str(gen) + "\n", encoding="utf-8")
                if config and config.get("harness_attached"):
                    (rsi / "harness_attached").write_text("true\n", encoding="utf-8")
        self._started = True
        marker = self._workdir / ".rsi-harness"
        marker.write_text(self.engine_id + "\n", encoding="utf-8")

    def stop(self) -> None:
        self._started = False

    @property
    def surface(self) -> HarnessSurface | None:
        return self._surface

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        if not self._started or self._workdir is None or self._surface is None:
            return HarnessTurnResult(messages=(), status="error", error="harness not started")
        files = self._surface.list_files()
        binary = self._binary
        if binary is None:
            # Classified, because no number of further turns installs a
            # binary: a caller that retries this is burning the session.
            #
            # The message names what was looked for, so the one line that
            # reaches a report is enough to act on. It does not name the image,
            # which is the thing somebody would rebuild: a runner inside a
            # container is not told its own image, so a digest written here
            # would be a guess. The host that leased it records it instead --
            # agent_worker journals the image on agent_session_start, one event
            # before this session's end, under the same session_id.
            searched = ", ".join(self.binary_candidates) or "no binary candidate"
            places = ", ".join(str(root) for root in self.search_prefixes())
            unset = self.unset_install_env()
            return HarnessTurnResult(messages=(), status="error", error_kind="harness_not_installed",
                                     error=f"{self.engine_id} engine is not installed: searched for "
                                           f"{searched} on PATH and under {places}"
                                           + (f"; ${unset} is not set" if unset else ""))
        turn = self._run_engine(binary, prompt, session_id=session_id, surface_files=files)
        return self.classified_session_latch_refusal(turn)

    def turn_timeout_s(self) -> int | None:
        """Wall kill for one harness exec. ``RSI_TURN_TIMEOUT_S<=0`` means no kill.

        A positive value still bounds smoke/CI turns. Long agent-owned runs may
        set ``RSI_TURN_TIMEOUT_S=0`` so a live session is not aborted mid-work.
        """
        raw = (os.environ.get("RSI_TURN_TIMEOUT_S") or "600").strip()
        try:
            n = int(raw)
        except ValueError:
            return 600
        if n <= 0:
            return None
        return n

    @staticmethod
    def _normalize_invoke_limit(timeout_s: int | None, *, fallback: int | None) -> int | None:
        """Resolve wall limit; ``<=0`` means unbounded (never ``max(1, 0)`` → 1s).

        Callers that pass ``timeout_s=0`` (or a glue that mis-forwards nail 0)
        must not invent a 1-second PTY deadline — that matches the r1 FAIL
        ``timed out after 1 seconds`` symptom (H1).
        """
        limit = fallback if timeout_s is None else timeout_s
        if limit is None:
            return None
        try:
            n = int(limit)
        except (TypeError, ValueError):
            return fallback
        if n <= 0:
            return None
        return n

    def invoke(
        self,
        argv: Sequence[str],
        *,
        timeout_s: int | None = None,
        use_pty: bool | None = None,
        stdin_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run ``argv``, optionally feeding ``stdin_text`` instead of closing stdin.

        A CLI that reads its prompt on stdin keeps it out of ``/proc`` for every
        process in the sandbox, the Agent's own among them. Under a PTY the
        terminal is only the engine's output; its stdin is the prompt or
        /dev/null, never the terminal (see :meth:`_invoke_pty`).
        """
        assert self._workdir is not None
        want_pty = self.needs_pty if use_pty is None else use_pty
        # RSI_HARNESS_PTY=0 forces pipes even when needs_pty (debug / CI).
        if os.environ.get("RSI_HARNESS_PTY", "1").strip().lower() in {"0", "false", "no", "off"}:
            want_pty = False
        if want_pty and pty is not None:
            return self._invoke_pty(argv, timeout_s=timeout_s, stdin_text=stdin_text)
        # Close stdin: several CLIs (e.g. codex exec) otherwise wait for piped input.
        # Never past the session deadline: see multivac_rsi.runner.turn_deadline.
        limit = capped_limit(self._normalize_invoke_limit(timeout_s, fallback=self.turn_timeout_s()))
        return subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL if stdin_text is None else None,
            input=stdin_text,
            timeout=safe_subprocess_timeout(limit),
            cwd=str(self._workdir),
            env=self._engine_env(),
        )

    def invoke_with_prompt(
        self,
        argv: Sequence[str],
        text: str,
        *,
        argv_tail: Sequence[str] | None = None,
        timeout_s: int | None = None,
        unsupported_marker: str = "",
    ) -> subprocess.CompletedProcess[str]:
        """Run ``argv`` with the prompt off the command line where the engine allows it.

        Under ``prompt_delivery == "stdin"`` the text is piped and ``argv`` already says
        where the engine expects to read it. ``unsupported_marker`` is what a build that
        refuses a piped prompt prints; only then is ``argv_tail`` appended, because an
        engine handed the prompt both ways may send it twice.
        """
        if self.prompt_delivery != "stdin":
            return self.invoke([*argv, *(argv_tail or (text,))], timeout_s=timeout_s)
        proc = self.invoke(argv, timeout_s=timeout_s, stdin_text=text)
        if (proc.returncode != 0 and unsupported_marker
                and unsupported_marker in f"{proc.stdout}{proc.stderr}".lower()):
            return self.invoke([*argv, *(argv_tail or (text,))], timeout_s=timeout_s)
        return proc

    def _invoke_pty(
        self,
        argv: Sequence[str],
        *,
        timeout_s: int | None = None,
        stdin_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run argv with its output on a PTY, for CLIs that want a terminal to write to.

        Stdin is never the terminal. It used to be the PTY slave, and nothing
        ever wrote to the master, so anything that read the engine's stdin
        waited for good: the engine itself, or any process it handed that
        stdin to. It is now the prompt (``stdin_text``, from an unlinked
        temporary file, so it is in no command line and no named file) or
        /dev/null, and a reader gets end-of-file. Measured on opencode-ai
        1.18.31 and pi 0.85.1: each takes its prompt from a non-terminal
        stdin in run / print mode, and still writes its output to the PTY.
        """
        import tempfile
        assert self._workdir is not None
        # H1: limit<=0 / None → unbounded. Never ``max(1, int(0))`` → 1s kill.
        # Never past the session deadline: see multivac_rsi.runner.turn_deadline.
        limit = capped_limit(self._normalize_invoke_limit(timeout_s, fallback=self.turn_timeout_s()))
        unbounded = limit is None
        stdin = subprocess.DEVNULL
        if stdin_text is not None:
            stdin = tempfile.TemporaryFile()
            stdin.write(stdin_text.encode("utf-8"))
            stdin.seek(0)
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen(
                list(argv),
                stdin=stdin,
                stdout=slave,
                stderr=slave,
                cwd=str(self._workdir),
                env=self._engine_env(),
                close_fds=True,
            )
        finally:
            os.close(slave)
            if stdin is not subprocess.DEVNULL:
                stdin.close()

        # Keep only a tail. A 4h Codex transcript in RAM OOMs a 15Gi host.
        tail = bytearray()
        tail_cap = 2 * 1024 * 1024
        deadline = None if unbounded else time.monotonic() + int(limit)
        try:
            while True:
                if deadline is None:
                    remaining = 1.0
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        proc.kill()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        raise subprocess.TimeoutExpired(list(argv), limit)
                ready, _, _ = select.select([master], [], [], min(1.0, remaining))
                if ready:
                    try:
                        data = os.read(master, 65536)
                    except OSError:
                        break
                    if not data:
                        break
                    tail.extend(data)
                    if len(tail) > tail_cap:
                        del tail[: len(tail) - tail_cap]
                if proc.poll() is not None:
                    # Drain remaining output briefly after exit.
                    while True:
                        ready, _, _ = select.select([master], [], [], 0.05)
                        if not ready:
                            break
                        try:
                            data = os.read(master, 65536)
                        except OSError:
                            break
                        if not data:
                            break
                        tail.extend(data)
                        if len(tail) > tail_cap:
                            del tail[: len(tail) - tail_cap]
                    break
            rc = proc.wait(timeout=5)
        finally:
            try:
                os.close(master)
            except OSError:
                pass

        raw = bytes(tail).decode("utf-8", errors="replace")
        text = _ANSI_RE.sub("", raw)
        return subprocess.CompletedProcess(list(argv), rc, text, "")

    def _result_from_process(
        self,
        prompt: str,
        proc: subprocess.CompletedProcess[str],
        *,
        binary: str,
        surface_files: Sequence[str],
        reply: str | None = None,
    ) -> HarnessTurnResult:
        text = reply if reply is not None else (proc.stdout or "").strip()
        if not text:
            text = (proc.stderr or "").strip() or f"[{self.engine_id}] empty output"
        status = "ok" if proc.returncode == 0 else "error"
        err = None
        if proc.returncode != 0:
            err = _why_it_stopped(proc.stderr or proc.stdout, proc.returncode)
        return HarnessTurnResult(
            messages=(
                HarnessMessage(role="user", content=prompt),
                HarnessMessage(
                    role="assistant",
                    content=text,
                    meta={
                        "surface_files": list(surface_files),
                        "binary": binary,
                        "exit_code": proc.returncode,
                    },
                ),
            ),
            status=status,
            error=err,
        )

    def classified_proxy_failure(self, turn: HarnessTurnResult, *spoke: object) -> HarnessTurnResult:
        """Type a failed turn that carries the driver proxy's own refusal as text.

        A budgeted proxy answers a refusal it owns with ``<code> scope=<id>``,
        where the scope is the one the Host selected for this worker and
        exported as ``RSI_DRIVER_PROXY_SCOPE_ID``.  An engine that knows
        nothing of the proxy forwards that line as ordinary output, so without
        this the loop sees an untyped error and cannot tell a budget stop from
        an upstream failure it is allowed to retry.

        Shared rather than written per engine.  Codex and Claude Code each
        carried their own copy of it, and OpenCode and Pi -- which route every
        model request through the proxy -- carried none at all, so for those
        two a typed refusal arrived as plain text.  ``turn.status == "ok"``
        is left alone: the scope line only appears on a failure.
        """
        if turn.status == "ok":
            return turn
        from dataclasses import replace

        from multivac_rsi.runner.driver_errors import proxy_error_kind_from_text

        kind = proxy_error_kind_from_text(
            " ".join(str(part or "") for part in spoke),
            self._engine_env().get("RSI_DRIVER_PROXY_SCOPE_ID"))
        return turn if kind is None else replace(turn, error_kind=kind)

    def classified_session_latch_refusal(self, turn: HarnessTurnResult, *extra: object) -> HarnessTurnResult:
        """Classify permanent session-latch refusal text on failed turns for any CLI harness."""
        if turn.status == "ok" or turn.error_kind is not None:
            return turn
        from dataclasses import replace
        from multivac_rsi.runner.driver_errors import is_session_latch_refusal_text

        msg_texts = tuple(getattr(m, "content", "") for m in (turn.messages or ()))
        if is_session_latch_refusal_text(turn.error, *msg_texts, *extra):
            return replace(turn, error_kind="provider_refusal")
        return turn

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        """Subclasses override with a real non-interactive CLI. Default: --version only."""
        try:
            proc = self.invoke([binary, "--version"], timeout_s=30)
            return self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files,
                reply=(
                    f"[{self.engine_id}] no turn argv configured; version="
                    f"{(proc.stdout or proc.stderr or '').strip().splitlines()[:1]!r}"
                ),
            )
        except Exception as e:  # noqa: BLE001 — glue must not crash the runner
            return HarnessTurnResult(messages=(), status="error", error=str(e))

    def _engine_env(self) -> dict[str, str]:
        env = os.environ.copy()
        scrub_cluster_pip_proxy(env)
        env.update(self._agent_driver_env)
        assert self._surface is not None
        # Common convention: point engines at the iterable surface when they
        # support config/project dirs. Specific engines may remap in subclasses.
        env["RSI_HARNESS_SURFACE"] = str(self._surface.root)
        env["RSI_HARNESS_PROFILE"] = str(self._surface.paths.profile)
        env["RSI_HARNESS_PLUGINS"] = str(self._surface.paths.plugins)
        env["RSI_HARNESS_SKILLS"] = str(self._surface.paths.skills)
        # Option A: in-session multivac-rsi CLI needs the Host agent gate socket.
        gate = os.environ.get("RSI_AGENT_GATE")
        if gate:
            env["RSI_AGENT_GATE"] = gate
        # So multivac-rsi connect writes .rsi/last_connect.json under the agent workspace
        # (Codex sandbox may reset cwd; prefer RSI_WORKDIR over getcwd()).
        env["RSI_WORKDIR"] = str(self._workdir)
        # Lease exec drops OPENAI_*. The worker passes the key as RSI_LLM_API_KEY.
        key = (os.environ.get("RSI_LLM_API_KEY") or "").strip()
        if key and "OPENAI_API_KEY" not in env:
            env["OPENAI_API_KEY"] = key
        return env


__all__ = ["CliHarnessGlue", "scrub_cluster_pip_proxy"]
