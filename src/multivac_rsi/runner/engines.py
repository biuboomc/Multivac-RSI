"""Open-source harness engines registered for RSI_HARNESS selection.

Each class is platform glue: map AgentHarness.run_turn onto that project's
documented non-interactive CLI / SDK. Agents iterate the workspace surface,
not these classes.
"""

from __future__ import annotations

import os
import hashlib
import json
import math
import re
import tempfile
import uuid
from pathlib import Path
from typing import Mapping, Sequence

from multivac_rsi.generation_limits import DEFAULT_MAX_TOKENS, resolve_max_tokens
from multivac_rsi.runner.cli_glue import CliHarnessGlue
from multivac_rsi.runner.skills import PLATFORM_COMPUTE_SKILL, seed_discoverable_skills, seed_platform_skills
from multivac_rsi.runner.harness import HarnessCapabilities, HarnessMessage, HarnessTurnResult
from multivac_rsi.runner.turn_deadline import safe_subprocess_timeout


def _dsh_sdk_available() -> bool:
    try:
        import deepseek_harness  # noqa: F401
        return True
    except ImportError:
        return False


def _dsh_provider_timeout_patch(profile: Path, timeout_s: float) -> Path:
    """Bind the builtin DeepSeek provider's stream deadline, without secrets.

    Python SDK request_timeout_seconds governs JSON-RPC responses, not model
    streams. The SDK's supported loader overlay configures the actual provider.
    Its default sdk profile has no additional llm-deepseek config to preserve.
    """
    timeout_ms = timeout_s * 1000
    if not math.isfinite(timeout_ms) or not 0 < timeout_ms <= 2_147_483_647:
        raise ValueError("DSH provider timeout must fit a positive timer delay")
    data = (json.dumps([{"id": "llm-deepseek", "name": "@deepseek-ai/dsh-llm-deepseek",
                         "config": {"streamIdleTimeoutMs": timeout_ms}}], sort_keys=True) + "\n").encode()
    directory = Path(profile) / "runtime_patches"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("provider-timeout-" + hashlib.sha256(data).hexdigest()[:16] + ".json")
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.stat().st_size != len(data) or path.read_bytes() != data:
            raise ValueError("DSH provider timeout patch changed during the session")
    return path


#: ``agent.env`` name for the output cap of DSH's context-compaction request.
COMPACTION_MAX_TOKENS_ENV = "RSI_DSH_COMPACTION_MAX_TOKENS"
#: Its value that leaves DSH's own cap (``@deepseek-ai/dsh-compaction-basic``'s
#: ``maxTokens``, 8192 in 0.1.5) in force.
COMPACTION_HARNESS_DEFAULT = "harness"


def dsh_compaction_max_tokens(env: Mapping[str, str], allowance: int) -> int | None:
    """The output cap for DSH's summarization request, or None to keep DSH's own.

    DSH condenses an over-threshold conversation with one extra model call
    (``dsh-compaction-basic``, ``purpose: compaction``) whose output cap is its
    own ``maxTokens`` setting, 8192 by default, which "may include reasoning
    tokens", and the call sets no reasoning effort. A thinking model can spend
    all of it reasoning and return ``finish_reason=length`` with no summary;
    DSH then keeps the over-budget history and asks again at the next step, so
    each retry re-bills the whole prompt for nothing.

    Unset, the cap is the Driver's per-request allowance -- the same
    ``max_tokens`` every turn of the session gets (``RSI_MAX_TOKENS`` /
    ``resolve_max_tokens``). That is also what keeps the request inside the
    window: the provider patch gives DSH ``contextWindow = window - allowance``,
    so a summarized span plus this cap fits the Driver's declared window. A
    positive integer up to the allowance sets it explicitly; ``harness`` keeps
    DSH's default.
    """
    raw = str(env.get(COMPACTION_MAX_TOKENS_ENV) or "").strip()
    if not raw:
        return allowance
    if raw == COMPACTION_HARNESS_DEFAULT:
        return None
    if not raw.isdigit() or not 0 < int(raw) <= allowance:
        raise ValueError(COMPACTION_MAX_TOKENS_ENV + " must be a positive integer up to the session's"
                         " output allowance, or " + repr(COMPACTION_HARNESS_DEFAULT))
    return int(raw)


def _dsh_compaction_patch(profile: Path, max_tokens: int) -> Path:
    """Give DSH's compaction request the output cap :func:`dsh_compaction_max_tokens` chose.

    A loader patch replaces the row's ``config``; the shipped row has none, so
    the other compaction settings keep their DSH defaults.
    """
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("DSH compaction output cap must be a positive integer")
    data = (json.dumps([{"id": "compaction-basic", "name": "@deepseek-ai/dsh-compaction-basic",
                         "config": {"maxTokens": max_tokens}}], sort_keys=True) + "\n").encode()
    directory = Path(profile) / "runtime_patches"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("compaction-" + hashlib.sha256(data).hexdigest()[:16] + ".json")
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError("DSH compaction patch changed during the session")
    return path


def _dsh_web_tools_patch(profile: Path, mode: str) -> Path | None:
    """``RSI_DSH_WEB_TOOLS``: ``native`` keeps DSH's ``web_search``/``web_fetch``; ``disabled`` removes them.

    DSH's ``tool-web`` row gives the model ``web_search`` (the DeepSeek search
    API, called with the key in ``DEEPSEEK_API_KEY`` -- under a configured
    gateway that is the session's Driver credential) and ``web_fetch``. A
    session that must reach only its Driver (an evaluated session) disables
    the row; the search and fetch services stay mounted with no tool over them.
    """
    if mode == 'native':
        return None
    if mode != 'disabled':
        raise ValueError('RSI_DSH_WEB_TOOLS must be native or disabled')
    data = (json.dumps([{'id': 'tool-web', 'disabled': True}], sort_keys=True) + '\n').encode()
    directory = Path(profile)/'runtime_patches'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/('web-tools-'+hashlib.sha256(data).hexdigest()[:16]+'.json')
    try:
        with path.open('xb') as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError('DSH web tool configuration changed during the session')
    return path


#: ``RSI_DSH_FILE_TOOLS``: which of DSH's native file tools a session keeps.
DSH_FILE_TOOL_MODES = ("native", "shell", "shell_with_read")


def _dsh_runtime_version() -> str | None:
    """The installed DSH runtime's version: the image store layout belongs to it."""
    from importlib import metadata
    try:
        return metadata.version("deepseek-harness-runtime-bin")
    except metadata.PackageNotFoundError:
        return None


#: The attachment store's own home below the profile in ``shell_with_read``.
DSH_ATTACHMENT_HOME = 'multivac-rsi-attachments'
#: What ``shell_with_read`` removes from every agent (dsh_file_tools.mjs ``WRITERS``).
DSH_WITHHELD_WRITERS = ('write', 'edit')


def dsh_withheld_tools(file_tool_mode: str) -> tuple[str, ...]:
    """Tools the file tool mode removes, which no other policy may re-register."""
    return DSH_WITHHELD_WRITERS if file_tool_mode == 'shell_with_read' else ()


def _dsh_file_tools_patch(profile: Path, mode: str) -> Path | None:
    """Select a supported tool composition without changing OS permissions.

    DSH publishes files by cross-directory links and renames: ``write``/``edit``
    from a private sibling temp directory, and ``read_image`` by hard-linking
    the stored image from ``attachments/v1/tmp`` into ``attachments/v1/objects/<aa>``.
    Landlock ABI 1 refuses every cross-directory link or rename (EXDEV), so
    under the lease boundary those tools fail.

    * ``native`` -- DSH's own composition (all four tools);
    * ``shell`` -- ``tool-fs`` removed: no read, read_image, write or edit;
      the session works through its shell. It cannot show its model an image;
    * ``shell_with_read`` -- ``tool-fs`` kept with ``write`` and ``edit``
      removed for every agent (and denied if called), so writes go through the
      shell; ``read`` and ``read_image`` stay. The attachment store's object
      shards are made symlinks to its staging directory, so publishing an
      image is a same-directory link (``dsh_file_tools.mjs``). That holds for
      the store layout of the verified DSH runtime only: on another runtime
      version or layout the store is left alone and ``read_image`` is denied
      with a message naming ``scripts/probe_dsh_read_image_boundary.py``.
      The store also gets its own home, ``<profile>/multivac-rsi-attachments``.
      DSH sets its store home to mode 0700 when it first stores an image, and
      by default that home is the profile itself. On a lease the host creates
      the profile, so its owner is not the boundary's capability-less root,
      and 0700 shut the Agent out of its own sessions
      (``aisle-pka-smoke-20261117b``: EACCES on the next session append, and
      the native trace could not be exported).
    """
    if mode == 'native':
        return None
    if mode == 'shell':
        rows = [{'id': 'tool-fs', 'disabled': True}]
    elif mode == 'shell_with_read':
        module = Path(__file__).with_name('dsh_file_tools.mjs').resolve(strict=True)
        home = os.path.join(os.path.abspath(profile), DSH_ATTACHMENT_HOME)
        rows = [{'id': 'attachment-local', 'config': {'dshHome': home}},
                {'insert': [{'id': 'multivac-rsi-file-tool-policy', 'name': str(module),
                             'config': {'mode': mode,
                                        'module_sha256': hashlib.sha256(module.read_bytes()).hexdigest(),
                                        'runtime_version': _dsh_runtime_version()}}]}]
    else:
        raise ValueError('DSH file tools must select one of ' + ', '.join(DSH_FILE_TOOL_MODES))
    data = (json.dumps(rows, sort_keys=True) + '\n').encode()
    directory = Path(profile)/'runtime_patches'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/('file-tools-'+hashlib.sha256(data).hexdigest()[:16]+'.json')
    try:
        with path.open('xb') as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError('DSH file tool configuration changed during the session')
    return path


def _dsh_compatible_provider_patch(profile: Path, *, base_url: str, model: str,
                                   max_tokens: int, timeout_s: float,
                                   output_limit_parameter: str,
                                   api: str = "openai-completions",
                                   reasoning_effort: str | None = None,
                                   reasoning_levels: Mapping[str, str | None] | None = None,
                                   context_window: int | None = None,
                                   image_input: bool = False) -> Path:
    """Use the SDK's supported gateway adapter for a declared wire dialect.

    ``image_input`` declares the model as taking images (pi-ai's ``input``
    list), which is what lets DSH's ``read_image`` return an image block; the
    driver declares it, never a model-name guess.

    No model-name heuristics or custom credential proxy. The installed pi-ai
    adapter owns streaming and tool messages; the file holds credential names.
    """
    parameters = {"max_output_tokens"} if api == "openai-responses" else {"max_tokens", "max_completion_tokens"}
    if api not in {"openai-completions", "openai-responses"} or output_limit_parameter not in parameters:
        raise ValueError("unsupported output limit parameter")
    timeout_ms = timeout_s * 1000
    if not math.isfinite(timeout_ms) or not 0 < timeout_ms <= 2_147_483_647:
        raise ValueError("DSH provider timeout must fit a positive timer delay")
    if not base_url or not model or type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("configured DSH gateway requires endpoint, model and allowance")
    levels = {"off", "minimal", "low", "medium", "high", "xhigh"}
    if reasoning_effort is not None:
        if (reasoning_effort not in levels or not isinstance(reasoning_levels, Mapping)
                or reasoning_effort not in reasoning_levels or set(reasoning_levels) - levels
                or not set(reasoning_levels) - {"off"}
                or any(not isinstance(value, str) or not value for key, value in reasoning_levels.items()
                       if not (key == "off" and value is None))):
            raise ValueError("configured DSH reasoning selection requires explicit supported wire levels")
    elif reasoning_levels is not None:
        raise ValueError("reasoning levels require an explicit reasoning selection")
    if context_window is not None and (type(context_window) is not int or context_window <= max_tokens):
        raise ValueError("DSH context window must be an integer above the output allowance")
    compat = ({"supportsMaxOutputTokens": True} if api == "openai-responses" else
              {"maxTokensField": output_limit_parameter, "supportsReasoningEffort": reasoning_effort is not None})
    model_config = {"id": model, "maxTokens": max_tokens}
    if context_window is not None:
        # DSH compacts at a fraction of this window; unset, it assumes 128000.
        # Every request also reserves max_tokens, and a served endpoint
        # rejects input above window - max_tokens, so DSH gets that capacity.
        model_config["contextWindow"] = context_window - max_tokens
    if reasoning_effort is not None:
        model_config["reasoningEfforts"] = dict(reasoning_levels)
    if image_input:
        model_config["input"] = ["text", "image"]
    config = [{"id": "llm-pi-ai", "name": "@deepseek-ai/dsh-llm-pi-ai",
        "config": {"providers": {"multivac-rsi-compatible": {
            "apiKeyEnv": "DEEPSEEK_API_KEY", "api": api,
            "baseURL": base_url, "streamIdleTimeoutMs": timeout_ms,
            "timeoutMs": timeout_ms,
            "compat": compat,
            "models": [model_config],
        }}}}]
    data = (json.dumps(config, sort_keys=True) + "\n").encode()
    directory = Path(profile) / "runtime_patches"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("provider-compatible-" + hashlib.sha256(data).hexdigest()[:16] + ".json")
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError("DSH gateway patch changed during the session")
    return path


# Not a credential: sent only to a local serve configured without api_key_env.
KEYLESS_LOCAL_SERVE_KEY = "multivac-rsi-keyless-local-serve"


def _gateway_display(provider: str) -> str:
    """What a CLI shows for the configured gateway."""
    return "NewAPI" if provider.lower() == "newapi" else provider


def _bare_model(value: str) -> str:
    """A model id without the provider a run config may have prefixed to it."""
    return value.split("/", 1)[1] if "/" in value else value


def _toml_string(value: str) -> str:
    """Quote a value for Codex ``-c key=...`` TOML overrides."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


# NewAPI → Gemini rejects Responses requests whose assembled history ends on a
# model turn. Codex remote_compaction_v2 (and some post-DONE continuations)
# commonly produce that shape after a successful stepwise smoke.
_CODEX_MODEL_TURN_END = "Requests ending with a model turn are not supported"


def _codex_is_model_turn_end_error(blob: str) -> bool:
    return _CODEX_MODEL_TURN_END.lower() in (blob or "").lower()


def _codex_task_appears_done(blob: str) -> bool:
    """True when the turn body shows the model finished after release.

    Used only for honest degradation of the known NewAPI/Gemini model-turn
    residual — never to invent success when lease/release did not happen.
    """
    import re as _re

    text = blob or ""
    if _re.search(r"(?m)^DONE\s*$", text):
        return True
    if _re.search(r"\bDONE\b", text) and _re.search(
        r"(?i)lease\s+release|released|lease\.release", text
    ):
        return True
    return False


_DSH_MAX_TOKENS_FINISH_REASONS = frozenset({"max-tokens", "max_tokens", "length"})
DSH_MAX_TOKENS_NUDGE_LIMIT = 2
DSH_MAX_TOKENS_NUDGE_MIN_REMAINING_S = 60.0
DSH_MAX_TOKENS_NUDGE_PROMPT = (
    "Previous response hit max_tokens before emitting a final answer; "
    "emit your concise final answer directly without extended reasoning."
)


def _dsh_max_tokens_nudge_limit(env: Mapping[str, str] | None) -> int:
    raw = str((env or {}).get("RSI_DSH_MAX_TOKENS_NUDGES", "")).strip()
    if not raw:
        return DSH_MAX_TOKENS_NUDGE_LIMIT
    try:
        value = int(raw)
    except ValueError:
        return DSH_MAX_TOKENS_NUDGE_LIMIT
    return value if value >= 0 else DSH_MAX_TOKENS_NUDGE_LIMIT


def _dsh_last_step_had_tool_call(events: Sequence[object] | None) -> bool:
    saw_tool = False
    for event in events or ():
        if not isinstance(event, Mapping):
            continue
        etype = str(event.get("type") or "").strip().lower()
        if etype in {"step/start", "turn/start"}:
            saw_tool = False
            continue
        if etype in {"tool/start", "tool/call", "tool_call", "tool_use"}:
            data = event.get("data") if isinstance(event.get("data"), Mapping) else event
            tool_name = (
                data.get("name")
                or data.get("tool")
                or data.get("toolName")
                or event.get("name")
                or event.get("tool")
            )
            if isinstance(tool_name, str) and tool_name.strip():
                saw_tool = True
    return saw_tool


class DshHarness(CliHarnessGlue):
    """DeepSeek Harness via Python SDK (preferred) or `dsh` on PATH."""

    engine_id = "dsh"
    license_note = "DeepSeek Harness — MIT (deepseek-harness-sdk / dsh)"
    binary_candidates = ("dsh",)
    install_env = "RSI_DSH_HOME"
    #: DSH reads both its platform names and its SDK's own ``DSH_*`` names.
    option_prefixes = ("RSI_DSH_", "DSH_")
    driver_settings = {"base_url": ("DSH_BASE_URL", "DEEPSEEK_BASE_URL", "OPENAI_BASE_URL"),
                       "model": ("DSH_MODEL", "OPENAI_MODEL"),
                       "provider": ("DSH_PROVIDER",),
                       "api_key": ("DSH_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"),
                       "api_protocol": ("RSI_AGENT_API_PROTOCOL",)}
    # An unset provider stays unset: the SDK then selects its own builtin
    # DeepSeek adapter, which is what "deepseek-official" names.  A default
    # here would send that name explicitly and claim the two are the same.
    driver_defaults = {"api_protocol": "chat_completions"}
    driver_required = ("model",)
    #: DSH's own image tool. It returns an image only for a model its provider
    #: declares as taking one, which only the compatible provider patch can say,
    #: so a driver that declares image input always takes that path.
    image_file_tool = "read_image"
    #: ``RSI_DSH_FILE_TOOLS`` values (see ``_dsh_file_tools_patch``).
    file_tool_modes = DSH_FILE_TOOL_MODES

    @classmethod
    def image_tool_removed_by(cls, env):
        mode = str((env or {}).get("RSI_DSH_FILE_TOOLS") or "native")
        if mode == "shell":
            return ("RSI_DSH_FILE_TOOLS=shell removes DSH's file tools, read_image among them; "
                    "RSI_DSH_FILE_TOOLS=shell_with_read keeps read and read_image and leaves writes to the shell")
        if mode not in DSH_FILE_TOOL_MODES:
            return "RSI_DSH_FILE_TOOLS=%s is not one of %s" % (mode[:40], ", ".join(DSH_FILE_TOOL_MODES))
        return None

    # The SDK takes the prompt in-process, so no command line carries it.
    prompt_delivery = "sdk"
    driver_proxy_routed = True
    harness_profile = True
    # capabilities() reports this too; declared here so the registry reads the
    # same answer off the class that the live adapter gives.
    native_trace_export = True
    #: How this engine's archived session trace is read as activity
    #: (:mod:`multivac_rsi.activity.native`). A reference, so the runner imports no reader.
    native_activity = "multivac_rsi.activity.native:dsh"
    # Its SDK session store is the one native checkpoint format the platform
    # restores (runner/native_checkpoint.py, runner/dsh_restore.py).
    native_checkpoint_export = True

    _SESSION_EPOCHS_FILE = "multivac_dsh_epochs.json"

    def __init__(self):
        super().__init__()
        self._sdk_context = None
        self._sdk = None
        self._sdk_options = None
        self._native_restore = None
        self._native_restore_patch = None
        self._session_epochs: dict[str, int] = {}
        self._max_tokens_nudges: dict[str, int] = {}
        from multivac_rsi.runner.dsh_live_events import new_counts
        #: Turns whose events file had to be rewritten at the turn's end, and exceptions the live callback
        #: swallowed (runner.dsh_live_events). Both 0 in a session that went as it should.
        self.harness_events_rewrites = new_counts()

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        raw = config.get('native_session_restore')
        if raw is not None:
            if not isinstance(raw, Mapping):
                raise ValueError('native session restoration must be a checkpoint binding')
            self._native_restore = dict(raw)
        else:
            self._native_restore = None
        self._native_restore_patch = None
        self._session_epochs = {}
        self._max_tokens_nudges = {}
        super().start(workdir=workdir, config=config)
        assert self._surface is not None
        # DSH scans <dsh_home>/skills; dsh_home is the surface profile.
        seed_discoverable_skills(self._surface.paths.profile / "skills")

    def stop(self):
        context = self._sdk_context
        self._sdk_context = self._sdk = self._sdk_options = None
        try:
            if context is not None:
                context.__exit__(None, None, None)
        finally:
            super().stop()

    def capabilities(self) -> HarnessCapabilities:
        caps = super().capabilities()
        notes = list(caps.notes)
        if _dsh_sdk_available():
            notes.append("sdk=deepseek_harness")
        return HarnessCapabilities(
            name=caps.name,
            open_source=caps.open_source,
            sessions=caps.sessions,
            tools=caps.tools,
            subagents=caps.subagents,
            notes=tuple(notes),
            native_trace_export=True,
            native_checkpoint_export=self.native_checkpoint_export,
        )

    def resolve_binary(self) -> str | None:
        if _dsh_sdk_available():
            return "deepseek_harness.sdk"
        return super().resolve_binary()

    def _epochs_path(self) -> Path:
        assert self._surface is not None
        profile = self._surface.paths.profile
        if profile.is_symlink():
            raise ValueError("dsh profile directory must not be a symlink")
        path = profile / self._SESSION_EPOCHS_FILE
        if path.is_symlink():
            raise ValueError("dsh session epochs file must not be a symlink")
        return path

    def _read_session_epochs(self) -> dict[str, int]:
        if self._surface is None:
            return {}
        return _read_session_epochs_file(self._epochs_path(), label="dsh")

    def _write_session_epochs(self, epochs: Mapping[str, int]) -> None:
        if self._surface is None:
            return
        _write_session_epochs_file(self._epochs_path(), epochs, label="dsh")

    @staticmethod
    def _session_id_for_epoch(session_id: str | None, epoch: int) -> str | None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("session epoch must be a non-negative integer")
        if session_id is None:
            return None if epoch == 0 else f"default-r{epoch}"
        return session_id if epoch == 0 else f"{session_id}-r{epoch}"

    def _current_epoch(self, session_id: str | None) -> int:
        key = session_id or "default"
        memory_epochs = getattr(self, "_session_epochs", None)
        if not isinstance(memory_epochs, dict):
            memory_epochs = {}
            self._session_epochs = memory_epochs
        epoch = max(memory_epochs.get(key, 0), self._read_session_epochs().get(key, 0))
        epoch_re = re.compile(re.escape(key) + r"-r([1-9][0-9]*)")
        restore = getattr(self, "_native_restore", None)
        if isinstance(restore, Mapping):
            restored_sid = restore.get("session_id")
            if isinstance(restored_sid, str):
                match = epoch_re.fullmatch(restored_sid)
                if match:
                    epoch = max(epoch, int(match.group(1)))
        if self._surface is not None and session_id is not None:
            sessions_dir = self._surface.paths.profile / "sessions"
            if sessions_dir.is_dir():
                all_zstd = sorted(sessions_dir.rglob("session.v3.jsonl.zstd"))
                for path in all_zstd:
                    match = epoch_re.fullmatch(path.parent.name)
                    if match:
                        epoch = max(epoch, int(match.group(1)))
        memory_epochs[key] = epoch
        return epoch

    def _effective_session_id(self, session_id: str | None, *, epoch: int | None = None) -> str | None:
        target_epoch = self._current_epoch(session_id) if epoch is None else epoch
        return self._session_id_for_epoch(session_id, target_epoch)

    def active_session_id(self, session_id: str) -> str:
        return self._effective_session_id(session_id) or session_id

    def prepare_fresh_session(self, session_id: str | None = None) -> None:
        """Advance and persist the DSH session epoch so the next turn starts a fresh SDK session."""
        key = session_id or "default"
        new_epoch = self._current_epoch(session_id) + 1
        epochs = self._read_session_epochs()
        memory_epochs = getattr(self, "_session_epochs", None)
        if isinstance(memory_epochs, dict):
            for existing_key, existing_epoch in memory_epochs.items():
                epochs[existing_key] = max(epochs.get(existing_key, 0), existing_epoch)
        else:
            self._session_epochs = {}
        epochs[key] = new_epoch
        if self._surface is not None:
            self._write_session_epochs(epochs)
        self._session_epochs[key] = new_epoch
        self._native_restore = None
        self._native_restore_patch = None
        context = self._sdk_context
        self._sdk_context = self._sdk = self._sdk_options = None
        if context is not None:
            context.__exit__(None, None, None)

    def trace_sources(self, session_id: str) -> tuple:
        from multivac_rsi.runner.trace_evidence import TraceSource
        if self._workdir is None or self._surface is None:
            return ()
        sources = []
        used_labels: set[str] = set()
        event_path = self._workdir / ".rsi/harness_trajectory.jsonl"
        if event_path.is_file():
            sources.append(TraceSource(self._workdir, ".rsi/harness_trajectory.jsonl", "harness_events.jsonl", kind="sdk_events"))
        profile = self._surface.paths.profile
        sessions_dir = profile / "sessions"
        if sessions_dir.is_dir():
            all_zstd = sorted(sessions_dir.rglob("session.v3.jsonl.zstd"))
            for epoch in range(self._current_epoch(session_id) + 1):
                expected_sid = self._session_id_for_epoch(session_id, epoch)
                base_label = "native/session.jsonl" if epoch == 0 else f"native/session-r{epoch}.jsonl"
                for path in all_zstd:
                    if path.parent.name == expected_sid:
                        label = _dedup_trace_label(base_label, used_labels)
                        sources.append(TraceSource(profile, path.relative_to(profile).as_posix(), label, format="zstd_jsonl"))
        return tuple(sources)

    def checkpoint_sources(self, session_id: str) -> tuple:
        from pathlib import PurePosixPath
        active_sid = self.active_session_id(session_id)
        return tuple(
            source for source in self.trace_sources(session_id)
            if source.kind == "native_jsonl"
            and source.format == "zstd_jsonl"
            and PurePosixPath(source.relative_path).parent.name == active_sid
        )

    def restore_checkpoint(
        self,
        archive_path: Path,
        workdir: Path,
        session_id: str,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        secrets=(),
        env: Mapping[str, str] | None = None,
        overwrite: bool = False,
    ) -> dict:
        import hashlib
        from pathlib import PurePosixPath
        import tarfile
        from multivac_rsi.runner.native_checkpoint import (
            TraceEvidenceError,
            _write_restored_file,
            validate_native_checkpoint,
        )
        from multivac_rsi.runner.workspace import HarnessSurface

        archive_path = Path(archive_path)
        workdir = Path(workdir)
        verified = validate_native_checkpoint(
            archive_path,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            engine="dsh",
        )
        if self._surface is not None:
            profile = self._surface.paths.profile
        elif env and env.get("RSI_HARNESS_PROFILE"):
            profile = Path(str(env["RSI_HARNESS_PROFILE"]))
        else:
            profile = HarnessSurface(workdir, "dsh").paths.profile
        relative = PurePosixPath(verified["session_relative_path"])
        with tarfile.open(archive_path, "r:gz") as archive:
            raw = archive.extractfile(relative.as_posix()).read()
        if hashlib.sha256(raw).hexdigest() != verified["session_sha256"]:
            raise TraceEvidenceError("checkpoint changed after validation")
        dest = _write_restored_file(profile, relative, raw, overwrite=overwrite)
        binding = {
            "session_id": verified["session_id"],
            "session_relative_path": verified["session_relative_path"],
            "session_sha256": verified["session_sha256"],
            "minimum_seq": verified["minimum_seq"],
        }
        self._native_restore = dict(binding)
        return {
            "ok": True,
            "engine": "dsh",
            "schema_version": verified["schema_version"],
            "session_id": verified["session_id"],
            "native_session_id": verified["session_id"],
            "restored_paths": [str(dest)],
            "binding": binding,
            "archive_sha256": verified["archive_sha256"],
        }

    def live_trace_sources(self, session_id: str) -> tuple:
        """What runner.live_stream reads while a turn runs: the events file, which runner.dsh_live_events
        writes as each event arrives. Not the runtime's own ``session.v3.jsonl.zstd``: a compressed stream
        cannot be read from an offset."""
        return tuple(source for source in self.trace_sources(session_id) if source.kind == "sdk_events")

    def run_turn(self, prompt: str, *, session_id: str | None = None):
        # Validate provider even when the SDK/binary is absent (cli_glue would
        # otherwise return a surface-ready ok diagnostic and hide the misconfig).
        provider = self.driver_setting("provider")
        if provider.lower() == "openai":
            return HarnessTurnResult(
                messages=(),
                status="error",
                error=(
                    "DSH_PROVIDER=openai is not registered; use deepseek-official "
                    "(default) with DSH_BASE_URL/DEEPSEEK_BASE_URL or OPENAI_BASE_URL "
                    "pointing at an OpenAI-compatible gateway (e.g. NewAPI), plus "
                    "DSH_API_KEY/DEEPSEEK_API_KEY/OPENAI_API_KEY. Cap tokens with "
                    "DSH_MAX_TOKENS; the selected endpoint enforces its limits."
                ),
            )
        return super().run_turn(prompt, session_id=session_id)

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        assert self._workdir is not None and self._surface is not None
        engine_env = self._engine_env()
        provider = self.driver_setting("provider")
        if provider.lower() == "openai":
            return HarnessTurnResult(
                messages=(),
                status="error",
                error=(
                    "DSH_PROVIDER=openai is not registered; use deepseek-official "
                    "(default) with DSH_BASE_URL/DEEPSEEK_BASE_URL or OPENAI_BASE_URL "
                    "pointing at an OpenAI-compatible gateway (e.g. NewAPI), plus "
                    "DSH_API_KEY/DEEPSEEK_API_KEY/OPENAI_API_KEY. Cap tokens with "
                    "DSH_MAX_TOKENS; the selected endpoint enforces its limits."
                ),
            )
        try:
            from deepseek_harness import DeepSeekHarness
        except ImportError:
            if binary == "deepseek_harness.sdk":
                return HarnessTurnResult(
                    messages=(), status="error",
                    error="deepseek-harness-sdk not installed",
                )
            return HarnessTurnResult(messages=(), status="error", error="DSH turns require deepseek-harness-sdk; a CLI version probe cannot execute research")

        kwargs: dict[str, object] = {
            "cwd": str(self._workdir),
            "dsh_home": str(self._surface.paths.profile),
            "env": engine_env,
            "request_timeout_seconds": float(engine_env.get("RSI_AGENT_TIMEOUT_S") or 7200),
        }
        if not provider or provider == "deepseek-official":
            try:
                patch = _dsh_provider_timeout_patch(
                    self._surface.paths.profile, float(kwargs["request_timeout_seconds"]),
                )
            except (OSError, ValueError):
                return HarnessTurnResult(messages=(), status="error", error="DSH provider timeout patch is invalid or changed")
            kwargs["patches"] = (str(patch),)
        # The gateway through the declaration every engine shares, so a run
        # config that selects a model reaches DSH as it reaches the others.
        settings = self.gateway_settings()
        base_url = settings["base_url"]
        if base_url:
            # A configured gateway must be fully configured, with the same
            # check and the same wording as the other four harnesses. With no
            # endpoint there is no gateway, and the SDK keeps its own builtin.
            try:
                settings = self.gateway()
            except ValueError as error:
                return HarnessTurnResult(messages=(), status="error", error=str(error))
            kwargs["base_url"] = base_url
        if settings["model"]:
            kwargs["model"] = settings["model"]
        if provider:
            kwargs["provider"] = provider
        api_key = settings["api_key"]
        if not api_key and engine_env.get("RSI_AGENT_DRIVER") == "local_serve":
            # A keyless local serve accepts any bearer, but DSH providers
            # refuse to send a request without one.
            api_key = KEYLESS_LOCAL_SERVE_KEY
        if api_key:
            kwargs["api_key"] = api_key
        # Preserve the configured allowance, including reasoning.
        kwargs["max_tokens"] = resolve_max_tokens(
            model=str(kwargs.get("model") or "") or None,
            env=engine_env,
            # This engine, by name: the allowance table reads a name in an
            # engine's own namespace only for that engine, and leaving it to
            # RSI_HARNESS makes the reading depend on what the image set.
            harness=self.engine_id,
        )
        parameter = engine_env.get("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", "max_tokens")
        protocol = settings["api_protocol"]
        reasoning_effort = engine_env.get("RSI_DSH_REASONING_EFFORT")
        reasoning_levels = None
        context_window = engine_env.get("RSI_DSH_CONTEXT_WINDOW")
        if context_window is not None:
            if not context_window.isdigit():
                return HarnessTurnResult(messages=(), status="error", error="invalid configured DSH context window")
            context_window = int(context_window)
        if reasoning_effort is not None:
            if reasoning_effort not in {"off", "minimal", "low", "medium", "high", "xhigh"}:
                return HarnessTurnResult(messages=(), status="error", error="unsupported configured reasoning effort")
            try:
                reasoning_levels = json.loads(engine_env.get("RSI_DSH_REASONING_LEVELS", "null"))
            except ValueError:
                return HarnessTurnResult(messages=(), status="error", error="invalid configured reasoning levels")
            kwargs["reasoning_effort"] = reasoning_effort
        if protocol not in {"chat_completions", "responses"}:
            return HarnessTurnResult(messages=(), status="error", error="unsupported driver API protocol")
        # The built-in DeepSeek adapter flattens HTTP error envelopes to the
        # message string. Scoped proxy errors need the verified compatible
        # adapter to retain scope and code, including the max_tokens dialect.
        image_input = self.image_input_enabled()
        if (parameter == "max_completion_tokens" or protocol == "responses" or reasoning_effort is not None
                or context_window is not None or image_input or engine_env.get('RSI_DRIVER_PROXY_SCOPE_ID')):
            try:
                patch = _dsh_compatible_provider_patch(
                    self._surface.paths.profile, base_url=base_url,
                    model=str(kwargs.get("model") or ""),
                    max_tokens=int(kwargs["max_tokens"]),
                    timeout_s=float(kwargs["request_timeout_seconds"]),
                    output_limit_parameter=parameter,
                    api="openai-responses" if protocol == "responses" else "openai-completions",
                    reasoning_effort=reasoning_effort,
                    reasoning_levels=reasoning_levels,
                    context_window=context_window,
                    image_input=image_input,
                )
            except (OSError, ValueError):
                return HarnessTurnResult(messages=(), status="error", error="DSH gateway configuration is invalid or changed")
            kwargs["provider"] = "multivac-rsi-compatible"
            kwargs["patches"] = (str(patch),)
        elif parameter != "max_tokens":
            return HarnessTurnResult(messages=(), status="error", error="unsupported driver output limit parameter")
        try:
            compaction_cap = dsh_compaction_max_tokens(engine_env, int(kwargs["max_tokens"]))
            if compaction_cap is not None:
                compaction = _dsh_compaction_patch(self._surface.paths.profile, compaction_cap)
                kwargs['patches'] = (*kwargs.get('patches', ()), str(compaction))
        except (OSError, ValueError) as error:
            return HarnessTurnResult(messages=(), status='error',
                                     error='DSH compaction configuration is invalid or changed: ' + str(error))
        try:
            web_tools = _dsh_web_tools_patch(self._surface.paths.profile, engine_env.get('RSI_DSH_WEB_TOOLS', 'native'))
            if web_tools is not None:
                kwargs['patches'] = (*kwargs.get('patches', ()), str(web_tools))
        except (OSError, ValueError):
            return HarnessTurnResult(messages=(), status='error', error='DSH web tool configuration is invalid or changed')
        try:
            file_tools = _dsh_file_tools_patch(self._surface.paths.profile,
                engine_env.get('RSI_DSH_FILE_TOOLS', 'native'))
            if file_tools is not None:
                kwargs['patches'] = (*kwargs.get('patches', ()), str(file_tools))
        except (OSError, ValueError):
            return HarnessTurnResult(messages=(), status='error', error='DSH file tool configuration is invalid or changed')
        try:
            from multivac_rsi.runner.dsh_tool_capabilities import standing_tool_patch
            standing_tools = standing_tool_patch(self._surface.paths.profile,
                engine_env.get('RSI_DSH_ESCALATION_FIELDS', 'native'),
                withheld=dsh_withheld_tools(engine_env.get('RSI_DSH_FILE_TOOLS', 'native')))
            if standing_tools is not None:
                kwargs['patches'] = (*kwargs.get('patches', ()), str(standing_tools))
        except (OSError, ValueError):
            return HarnessTurnResult(messages=(), status='error', error='DSH standing tool configuration is invalid or changed')
        try:
            from multivac_rsi.runner.native_gate_tools import native_gate_patch
            runtime_config=json.loads(engine_env.get('RSI_AGENT_RUNTIME_CONFIG') or '{}')
            native_tools = native_gate_patch(self._surface.paths.profile,
                engine_env.get('RSI_DSH_GATE_TOOLS', 'none'), engine_env.get('RSI_AGENT_GATE'),
                submission_fields=runtime_config.get('submission_fields'))
            if native_tools is not None:
                kwargs['patches'] = (*kwargs.get('patches', ()), str(native_tools))
                if self._sdk_context is None and self._native_restore is None:
                    from multivac_rsi.runner.native_gate_tools import evaluation_tool_guide
                    prompt=evaluation_tool_guide(runtime_config.get('submission_fields'))+prompt
        except (OSError, ValueError):
            return HarnessTurnResult(messages=(), status='error', error='DSH native Gate tool configuration is invalid or changed')
        try:
            effective_session_id = self._effective_session_id(session_id)
        except ValueError as error:
            return HarnessTurnResult(messages=(), status="error", error=str(error))
        if self._native_restore is not None:
            from multivac_rsi.runner.native_checkpoint import _is_valid_epoch_session_id
            restored_sid = self._native_restore.get('session_id')
            if (
                not isinstance(session_id, str)
                or not _is_valid_epoch_session_id(restored_sid, session_id)
                or effective_session_id != restored_sid
            ):
                return HarnessTurnResult(messages=(), status='error', error='native restored session identity differs')
            try:
                if self._native_restore_patch is None:
                    from multivac_rsi.runner.dsh_restore import native_restore_patch
                    self._native_restore_patch = native_restore_patch(self._surface.paths.profile, self._workdir, self._native_restore)
                kwargs['patches'] = (*kwargs.get('patches', ()), str(self._native_restore_patch))
            except (OSError, ValueError):
                return HarnessTurnResult(messages=(), status='error', error='native restoration checkpoint is invalid or changed')
        from multivac_rsi.runner.turn_deadline import ERROR_KIND as DEADLINE_KIND, ProcessStop, TurnDeadline, raise_at_deadline, seconds_left
        try:
            if self._sdk_context is None:
                self._sdk_options = kwargs
                self._sdk_context = DeepSeekHarness(**kwargs)  # type: ignore[arg-type]
                self._sdk = self._sdk_context.__enter__()
            elif kwargs != self._sdk_options:
                return HarnessTurnResult(messages=(), status="error", error="DSH runtime options changed during a live session")
            if self._sdk is None:
                return HarnessTurnResult(messages=(), status="error", error="DSH runtime did not initialize")
            # Preserve actual SDK events for the ownership audit. This is
            # observational evidence; it never generates a research action.
            # Written as the turn goes, so a turn in progress can be shown, and
            # left at the turn's end exactly as the old end-of-turn writer left
            # it (runner.dsh_live_events).
            from multivac_rsi.runner.dsh_live_events import TurnEvents, takes_notifications
            header = json.dumps({"event": "run_turn", "requester": "agent",
                "session_id": effective_session_id, "engine": "dsh", "model": kwargs.get("model"),
                "provider": kwargs.get("provider") or "deepseek-official",
                "max_tokens": kwargs["max_tokens"], "api_protocol": protocol,
                "output_limit_parameter": parameter,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}) + "\n"
            notifies = takes_notifications(self._sdk.run)
            live = TurnEvents(self._workdir / ".rsi" / "harness_trajectory.jsonl", header=header,
                              session_id=effective_session_id, api_key=api_key, counts=self.harness_events_rewrites,
                              live=notifies)
            notify = {"on_notification": live.on_notification} if notifies else {}
            # The SDK turn has no wall bound of its own; it ends at the session
            # deadline so the runner still exports and reports (turn_deadline).
            # An engine that swallows the alarm while it waits on a process is
            # ended by stopping its processes (turn_deadline.ProcessStop).
            stopper = ProcessStop()
            nudge_limit = _dsh_max_tokens_nudge_limit(engine_env)
            nudges_map = getattr(self, "_max_tokens_nudges", None)
            if not isinstance(nudges_map, dict):
                nudges_map = {}
                self._max_tokens_nudges = nudges_map
            session_key = effective_session_id or "__default__"
            session_nudges = nudges_map.get(session_key, 0)
            turn_nudges = 0
            all_events: list[object] = []
            events: list[object] = []

            def _remaining_s() -> float | None:
                candidates = [val for val in (seconds_left(engine_env), seconds_left()) if val is not None]
                return min(candidates) if candidates else None

            try:
                with stopper, raise_at_deadline():
                    result = self._sdk.run(prompt, session_id=effective_session_id, **notify)
                    events = list(getattr(result, "events", ()) or ())
                    all_events.extend(events)
                    while (
                        str(getattr(result, "finish_reason", None) or "").strip().lower()
                        in _DSH_MAX_TOKENS_FINISH_REASONS
                        and not (getattr(result, "final_response", None) or "").strip()
                        and not _dsh_last_step_had_tool_call(events)
                        and session_nudges < nudge_limit
                        and not stopper.fired
                    ):
                        left = _remaining_s()
                        if left is not None and left < DSH_MAX_TOKENS_NUDGE_MIN_REMAINING_S:
                            break
                        session_nudges += 1
                        nudges_map[session_key] = session_nudges
                        turn_nudges += 1
                        result = self._sdk.run(DSH_MAX_TOKENS_NUDGE_PROMPT, session_id=effective_session_id, **notify)
                        events = list(getattr(result, "events", ()) or ())
                        all_events.extend(events)
            except TurnDeadline as error:
                live.abandon(at_deadline=True)
                return HarnessTurnResult(messages=(), status="error", error=str(error), error_kind=DEADLINE_KIND)
            except BaseException as error:
                if stopper.fired:
                    live.abandon(at_deadline=True)
                    return HarnessTurnResult(messages=(), status="error", error_kind=DEADLINE_KIND,
                        error=f"turn was still running at the session deadline; its processes were stopped ({type(error).__name__})")
                live.abandon()
                raise
            if stopper.fired:
                live.abandon(at_deadline=True)
                return HarnessTurnResult(messages=(), status="error", error_kind=DEADLINE_KIND,
                    error="turn was still running at the session deadline; its processes were stopped")
            live.finish(all_events)
            raw_text = getattr(result, "final_response", None) or ""
            empty_final = not raw_text.strip()
            finish = getattr(result, "finish_reason", None)
            text = raw_text if raw_text else f"[dsh] finish_reason={finish!r} (empty final_response)"
            status = "ok"
            err = None
            error_kind = None
            refusal_codes = {"content_filter", "refusal", "safety"}
            if finish and str(finish).lower() in {"error", "failed", "aborted", *refusal_codes}:
                status = "error"
                failure = None
                for event in reversed(all_events):
                    if isinstance(event, Mapping) and event.get("type") == "turn/end":
                        failure = ((event.get("data") or {}).get("reason") or {}).get("error")
                        break
                err = str(failure.get("message") or text) if isinstance(failure, Mapping) else text
                code = str(failure.get("code") or "").lower() if isinstance(failure, Mapping) else ""
                from multivac_rsi.runner.driver_errors import PI_AI_CODES, proxy_error_kind
                # The DSH SDK reports proxy HTTP 5xx responses as code SERVER.
                error_kind=proxy_error_kind(failure,engine_env.get('RSI_DRIVER_PROXY_SCOPE_ID'),
                                            codes=PI_AI_CODES|{'server'})
                if (str(finish).lower() in refusal_codes or code in refusal_codes
                    or err.strip().lower() in {"model stopped: " + reason for reason in refusal_codes}):
                    error_kind = "provider_refusal"
                if api_key:
                    err = err.replace(api_key, "[REDACTED]")
            assistant_meta: dict[str, object] = {
                "surface_files": list(surface_files),
                "binary": "sdk",
                "finish_reason": finish,
                "empty_final_response": empty_final,
            }
            if turn_nudges > 0:
                assistant_meta["max_tokens_nudges"] = turn_nudges
            if (
                empty_final
                and str(finish or "").strip().lower() in _DSH_MAX_TOKENS_FINISH_REASONS
                and (session_nudges >= nudge_limit or _dsh_last_step_had_tool_call(events))
            ):
                assistant_meta["max_tokens_nudges_exhausted"] = True
            return HarnessTurnResult(
                messages=(
                    HarnessMessage(role="user", content=prompt),
                    HarnessMessage(
                        role="assistant",
                        content=text,
                        meta=assistant_meta,
                    ),
                ),
                status=status,
                error=err,
                error_kind=error_kind,
            )
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))


# Codex features that add hosted tools, images or remote plugins, which a
# metered, text-only driver cannot carry; remote_compaction_v2 makes NewAPI /
# Gemini reject a request that ends on a model turn after DONE. ``view_image``
# (a local file shown to the model as an inline ``input_image``) is switched
# back on when the driver declares image input; see ``_disabled_features``.
_CODEX_DISABLED_FEATURES = ("remote_compaction_v2", "browser_use", "browser_use_external", "computer_use",
                            "image_generation", "apps", "in_app_browser", "remote_plugin", "view_image",
                            "tool_suggest")


def _on_unless_off(name: str, environ=None) -> bool:
    raw = ((environ if environ is not None else os.environ).get(name) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def codex_resume_enabled(environ=None) -> bool:
    """Whether Codex turns continue one session (``RSI_CODEX_RESUME``, default on)."""
    return _on_unless_off("RSI_CODEX_RESUME", environ)


def opencode_resume_enabled(environ=None) -> bool:
    """Whether OpenCode turns continue one session (``RSI_OPENCODE_RESUME``, default on)."""
    return _on_unless_off("RSI_OPENCODE_RESUME", environ)


def pi_resume_enabled(environ=None) -> bool:
    """Whether Pi turns continue one session (``RSI_PI_RESUME``, default on)."""
    return _on_unless_off("RSI_PI_RESUME", environ)


def _dedup_trace_label(label: str, used_labels: set[str]) -> str:
    """Return a collision-free trace archive label and record it in ``used_labels``."""
    if label in used_labels:
        suffix = 1
        stem, ext = label.rsplit(".", 1) if "." in label else (label, "")
        candidate = f"{stem}-{suffix}.{ext}" if ext else f"{stem}-{suffix}"
        while candidate in used_labels:
            suffix += 1
            candidate = f"{stem}-{suffix}.{ext}" if ext else f"{stem}-{suffix}"
        label = candidate
    used_labels.add(label)
    return label


def _read_session_epochs_file(path: Path, *, label: str) -> dict[str, int]:
    """Read a validated session-epoch mapping from ``path`` (must not be a symlink)."""
    if path.is_symlink():
        raise ValueError(f"{label} session epochs file must not be a symlink")
    if not path.exists():
        return {}
    if not path.is_file():
        raise ValueError(f"{label} session epochs path must be a regular file")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"invalid {label} session epochs file: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{label} session epochs file must contain a JSON object")
    epochs: dict[str, int] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or type(value) is not int or value < 0:
            raise ValueError(f"{label} session epochs file contains invalid entry")
        epochs[key] = value
    return epochs


def _write_session_epochs_file(path: Path, epochs: Mapping[str, int], *, label: str) -> None:
    """Atomically write ``epochs`` to ``path`` with 0o600 permissions and symlink checks."""
    import tempfile

    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink() or path.is_symlink():
        raise ValueError(f"{label} session epochs path must not be a symlink")
    payload = (json.dumps(dict(epochs), sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".multivac_session_epochs.", dir=parent)
    tmp_path = Path(tmp_name)
    fd_owned = True
    stream = None
    try:
        os.fchmod(fd, 0o600)
        stream = os.fdopen(fd, "wb")
        fd_owned = False
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        stream = None
        os.replace(tmp_path, path)
    except BaseException:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
        elif fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class CodexHarness(CliHarnessGlue):
    engine_id = "codex"
    #: This engine speaks one wire protocol and cannot be asked for another, so
    #: a run that declares a different ``api_protocol`` is refused before it
    #: starts rather than 404ing on every turn. See _wire_api below for why it
    #: is fixed, and AgentProcessSpec for where the refusal happens.
    wire_api_protocol = "responses"
    license_note = "OpenAI Codex CLI — Apache-2.0 (@openai/codex)"
    binary_candidates = ("codex",)
    install_env = "RSI_CODEX_HOME"
    driver_required = ("model",)
    driver_settings = {"base_url": ("RSI_CODEX_BASE_URL", "OPENAI_BASE_URL"),
                       "model": ("RSI_CODEX_MODEL", "OPENAI_MODEL"),
                       "provider": ("RSI_CODEX_PROVIDER",),
                       "api_key": ("OPENAI_API_KEY",)}
    driver_defaults = {"provider": "newapi"}
    prompt_delivery = "stdin"
    native_trace_export = True
    native_checkpoint_export = True
    #: How this engine's archived session trace is read as activity
    #: (:mod:`multivac_rsi.activity.native`). A reference, so the runner imports no reader.
    native_activity = "multivac_rsi.activity.native:codex"
    driver_proxy_routed = True
    harness_profile = True
    image_file_tool = "view_image"
    #: Defaults for a configured Compute worker (multivac_rsi.harness_engine.compute_worker_env).
    #: Codex's own default sandbox (workspace-write) wraps every command in bubblewrap,
    #: which needs a user namespace the worker lease does not grant: every command,
    #: including ``true``, failed with "bwrap: setting up uid map: Operation not
    #: permitted". The lease is the sandbox here, as it is for DSH.
    compute_worker_env = {"RSI_CODEX_SANDBOX": "danger-full-access"}

    def _disabled_features(self) -> tuple[str, ...]:
        """Codex features turned off; ``view_image`` stays on for a declared vision driver."""
        if self.image_input_enabled():
            return tuple(name for name in _CODEX_DISABLED_FEATURES if name != "view_image")
        return _CODEX_DISABLED_FEATURES

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        raw_restore = config.get("native_session_restore") if config else None
        if raw_restore is not None:
            if not isinstance(raw_restore, Mapping):
                raise ValueError("native session restoration must be a checkpoint binding")
            self._native_restore = dict(raw_restore)
            pinned = raw_restore.get("thread_id") or raw_restore.get("native_session_id")
            self._restored_thread_id = str(pinned).strip() if isinstance(pinned, str) and pinned.strip() else None
        else:
            self._native_restore = None
            self._restored_thread_id = None
        super().start(workdir=workdir, config=config)
        assert self._surface is not None
        seed_platform_skills(self._surface)
        gate = config.get("agent_gate") if config else None
        if gate:
            os.environ.setdefault("RSI_AGENT_GATE", str(gate))
        # Codex reads AGENTS.md in the workdir; the compute smoke points it at the seeded skill.
        agents = Path(workdir) / "AGENTS.md"
        skill_rel = f"harness/codex/skills/{PLATFORM_COMPUTE_SKILL}"
        if self._compute_hint() and not agents.is_file():
            agents.write_text(
                "# Agent notes\n\n"
                "Mandatory when RSI_AGENT_GATE is set:\n"
                "1. In this session, call `multivac-rsi` step by step "
                "(lease request → wait → connect → release). "
                "Do NOT rely on a helper script.\n"
                "2. Do NOT invent lease ids. Do NOT write `.rsi/last_connect.json` "
                "with an empty lease_id.\n"
                "3. Prefer letting `multivac-rsi connect … -- …` write last_connect "
                "(initiated_from=model-via-multivac-rsi-cli).\n"
                "4. After release, print DONE as your FINAL message and stop.\n"
                "   Do not keep planning or calling tools after DONE.\n"
                f"Full skill: `{skill_rel}`.\n",
                encoding="utf-8",
            )
        self._install_profile()

    @staticmethod
    def _compute_hint() -> bool:
        """The Option A compute smoke protocol; ``RSI_CODEX_COMPUTE_HINT=0`` turns it off for research runs."""
        return (os.environ.get("RSI_CODEX_COMPUTE_HINT") or "1").strip().lower() not in {"0", "false", "no", "off"}

    def _augment_prompt(self, prompt: str) -> str:
        """Append a short Option A compute reminder when the agent gate is live.

        Set ``RSI_CODEX_COMPUTE_HINT=0`` to skip (eval hillclimb full-loop smokes
        need the gate for submit-attempt without forcing lease/connect).
        """
        if not os.environ.get("RSI_AGENT_GATE") or not self._compute_hint():
            return prompt
        skill_rel = f"harness/codex/skills/{PLATFORM_COMPUTE_SKILL}"
        role = (os.environ.get("RSI_CONNECT_ROLE") or "env").strip() or "env"
        image = (os.environ.get("RSI_CONNECT_IMAGE") or "local:agent").strip() or "local:agent"
        gpu = (os.environ.get("RSI_CONNECT_GPU") or "").strip()
        gpu_flag = f" --gpu {gpu}" if gpu != "" else ""
        wait_timeout = (os.environ.get("RSI_CONNECT_WAIT_TIMEOUT") or "60").strip() or "60"
        req_timeout = (os.environ.get("RSI_CONNECT_REQ_TIMEOUT") or "60").strip() or "60"
        connect_cmd = (
            os.environ.get("RSI_CONNECT_PROBE_CMD")
            or "python -c 'print(\"ok\")'"
        ).strip()
        hint = (
            "\n\n[multivac-rsi-compute] RSI_AGENT_GATE is set. FIRST tool actions: "
            "call multivac-rsi CLI in separate steps (not a helper script). "
            "Do not call lease.status. Do not only plan. "
            "Do not write last_connect.json with empty lease_id.\n"
            f"  1) multivac-rsi lease request --role {role} --image {image}"
            f"{gpu_flag} --timeout {req_timeout}\n"
            f"  2) multivac-rsi lease wait <ID> --until READY --timeout {wait_timeout}\n"
            f"  3) multivac-rsi connect <ID> -- {connect_cmd}\n"
            "  4) multivac-rsi lease release <ID>\n"
            "Then print DONE as your FINAL message and stop (no further tool calls or planning). "
            "Successful connect auto-writes `.rsi/last_connect.json` "
            "(initiated_from=model-via-multivac-rsi-cli). Full skill: "
            + skill_rel
        )
        return prompt + hint

    def _codex_model(self) -> str:
        return self.driver_setting("model")

    def _codex_base_url(self) -> str:
        return self.driver_setting("base_url")

    def _codex_provider(self) -> str:
        return self.driver_setting("provider")

    def _codex_home(self) -> Path:
        assert self._workdir is not None
        return Path(self._workdir) / ".codex"

    @staticmethod
    def _auto_compact_limit() -> int:
        raw = (os.environ.get("RSI_CODEX_AUTO_COMPACT_TOKEN_LIMIT") or "100000000").strip()
        if not raw.isdigit() or int(raw) < 1:
            raise ValueError("RSI_CODEX_AUTO_COMPACT_TOKEN_LIMIT must be a positive integer")
        return int(raw)

    @staticmethod
    def _provider_retries() -> dict[str, int]:
        # Codex backs off 0.2 s doubling per retry, so its default 5 stream retries ride out ~6 s of
        # gateway trouble; 12 cover ~14 min. Unset keeps Codex's own defaults.
        entries = {}
        for key, env in (("request_max_retries", "RSI_CODEX_REQUEST_MAX_RETRIES"),
                         ("stream_max_retries", "RSI_CODEX_STREAM_MAX_RETRIES")):
            raw = (os.environ.get(env) or "").strip()
            if not raw:
                continue
            if not raw.isdigit() or int(raw) > 100:
                raise ValueError(f"{env} must be an integer from 0 to 100")
            entries[key] = int(raw)
        return entries

    @staticmethod
    def _wire_api() -> str:
        # Codex CLI >=0.154: only wire_api="responses" is accepted.
        # RSI_CODEX_WIRE_API=chat is REJECTED ("no longer supported") -- do not set it
        # expecting chat/completions. If the channel lacks /v1/responses
        # (newapi-final-validation + claude-opus-5), use OpenCodeHarness (chat path).
        wire = (os.environ.get("RSI_CODEX_WIRE_API") or "").strip().lower()
        fixed = CodexHarness.wire_api_protocol
        return fixed if wire != fixed else wire

    @staticmethod
    def _network_access() -> bool:
        # workspace-write default denies connect(2) (UDS EPERM). Minimal relax:
        # allow network so AF_UNIX connect to agent.gate.sock works without
        # danger-full-access. Override with RSI_CODEX_NETWORK_ACCESS=0.
        net = (os.environ.get("RSI_CODEX_NETWORK_ACCESS") or "1").strip().lower()
        return net not in {"0", "false", "no", "off"}

    def prepare_fresh_session(self, session_id: str | None = None) -> None:
        """Mark turn 0 to start a fresh Codex rollout while retaining prior rollouts on disk."""
        self._fresh_session = True
        ignored = set(getattr(self, "_ignored_rollouts", ()) or ())
        ignored.update(p.resolve() for p in self._rollouts())
        self._ignored_rollouts = ignored

    def _rollouts(self) -> list[Path]:
        if self._workdir is None:
            return []
        return sorted((self._codex_home() / "sessions").glob("**/rollout-*.jsonl"))

    def trace_sources(self, session_id: str) -> tuple:
        # One CODEX_HOME per Agent workdir, so its rollouts are this Agent's native session.
        from multivac_rsi.runner.trace_evidence import TraceSource
        sources = []
        used_labels: set[str] = set()
        for path in self._rollouts():
            label = _dedup_trace_label(f"native/{path.name}", used_labels)
            sources.append(TraceSource(self._codex_home(), path.relative_to(self._codex_home()).as_posix(), label))
        return tuple(sources)

    def checkpoint_sources(self, session_id: str) -> tuple:
        from multivac_rsi.runner.trace_evidence import TraceSource
        ignored = set(getattr(self, "_ignored_rollouts", ()) or ())
        candidates = [p for p in self._rollouts() if p.resolve() not in ignored]
        if not candidates:
            return ()
        candidates.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
        root = self._codex_home()
        primary = candidates[0]
        return (
            TraceSource(root, primary.relative_to(root).as_posix(), f"native/{primary.name}", format="jsonl"),
        )

    def restore_checkpoint(
        self,
        archive_path: Path,
        workdir: Path,
        session_id: str,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        secrets=(),
        env: Mapping[str, str] | None = None,
        overwrite: bool = False,
    ) -> dict:
        import hashlib
        from pathlib import PurePosixPath
        import tarfile
        from multivac_rsi.runner.native_checkpoint import (
            TraceEvidenceError,
            _write_restored_file,
            validate_native_checkpoint,
        )

        archive_path = Path(archive_path)
        workdir = Path(workdir)
        verified = validate_native_checkpoint(
            archive_path,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            engine="codex",
        )
        codex_home = Path(str(env["CODEX_HOME"])) if (env and env.get("CODEX_HOME")) else (workdir / ".codex")
        restored_paths: list[str] = []
        with tarfile.open(archive_path, "r:gz") as archive:
            for item in verified["files"]:
                rel = PurePosixPath(item["path"])
                raw = archive.extractfile(rel.as_posix()).read()
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise TraceEvidenceError("checkpoint changed after validation")
                dest = _write_restored_file(codex_home, rel, raw, overwrite=overwrite)
                restored_paths.append(str(dest))
        meta = verified.get("metadata") if isinstance(verified.get("metadata"), dict) else {}
        thread_id = str(meta.get("thread_id") or verified.get("native_session_id") or session_id)
        binding = {
            "engine": "codex",
            "session_id": verified["session_id"],
            "native_session_id": thread_id,
            "thread_id": thread_id,
            "session_relative_path": verified["session_relative_path"],
            "session_sha256": verified["session_sha256"],
        }
        self._native_restore = dict(binding)
        self._restored_thread_id = thread_id
        self._fresh_session = False
        return {
            "ok": True,
            "engine": "codex",
            "schema_version": verified["schema_version"],
            "session_id": verified["session_id"],
            "native_session_id": thread_id,
            "thread_id": thread_id,
            "restored_paths": restored_paths,
            "binding": binding,
            "archive_sha256": verified["archive_sha256"],
        }

    def _install_profile(self) -> None:
        """Render the harness profile as Codex's global ``AGENTS.md`` and user skills, every turn."""
        if self._surface is not None:
            _render_profile(self._surface.paths.profile, self._codex_home(), "AGENTS.md")

    def _model_catalog(self, binary: str) -> Path | None:
        """A model catalog that gives the configured model direct tools.

        Codex bundles some models as ``code_mode_only``: every tool runs inside
        its code-mode host. A build without that host fails those tool calls,
        so the model's entry is switched to direct tools; others stay as shipped.
        """
        if (Path(binary).parent / "codex-code-mode-host").exists():
            return None
        path = self._codex_home() / "model_catalog.json"
        if path.is_file():
            return path
        import subprocess
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run([binary, "debug", "models", "--bundled"], capture_output=True, text=True,
                                  timeout=120, env={**os.environ, "CODEX_HOME": str(path.parent)})
            catalog = json.loads(proc.stdout)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        entries = [entry for entry in (catalog.get("models") or [] if isinstance(catalog, dict) else [])
                   if isinstance(entry, dict) and entry.get("slug") == self._codex_model()
                   and entry.get("tool_mode") == "code_mode_only"]
        if not entries:
            return None
        for entry in entries:
            entry["tool_mode"] = None
        path.write_text(json.dumps(catalog), encoding="utf-8")
        return path

    def gateway_config_path(self) -> Path:
        return self._codex_home() / "config.toml"

    def gateway_document(self, *, catalog: Path | None = None):
        """Codex's profile: the gateway from the declaration, the rest its own policy.

        Proven on control-host: NewAPI works with model_providers + env_key + wire_api
        responses. Built-in openai_base_url + ChatGPT login path returns 401.
        """
        from multivac_rsi.runner.provider_config import (
            OMIT, Computed, CredentialRef, Setting, Table, document,
        )

        settings = self.gateway()
        tables = [
            Table("", {
                "model": Setting("model"),
                "model_provider": Setting("provider"),
                # Top-level only (must appear before any [table] header).
                "model_auto_compact_token_limit": self._auto_compact_limit(),
                # Hosted web search is a provider-side tool the metered driver
                # refuses. Codex 0.154 reads web_search; models without bundled
                # metadata otherwise get the hosted tool by default.
                "web_search": "disabled",
                "model_catalog_json": str(catalog) if catalog is not None else OMIT,
            }),
            Table(Computed(lambda values: "model_providers." + values["provider"]), {
                "name": Computed(lambda values: _gateway_display(values["provider"])),
                "base_url": Setting("base_url"),
                "env_key": CredentialRef("name"),
                "wire_api": self._wire_api(),
                **self._provider_retries(),
            }),
            Table("features", {name: False for name in self._disabled_features()}),
            # Keep RSI_* visible inside Codex shell sandbox (last_connect harvest).
            Table("shell_environment_policy", {"inherit": "all"}),
        ]
        if self._network_access():
            tables.append(Table("sandbox_workspace_write", {"network_access": True}))
        return document("toml", tuple(tables), settings,
                        credential_variable=self.driver_settings["api_key"][0])

    def _write_codex_provider_config(self, *, catalog: Path | None = None) -> Path:
        """Write CODEX_HOME/config.toml from the declaration above."""
        self.write_gateway_config(catalog=catalog)
        return self._codex_home()

    def _engine_env(self) -> dict[str, str]:
        env = super()._engine_env()
        if self._workdir is not None and (
            self._codex_base_url()
            or getattr(self, "_native_restore", None)
            or getattr(self, "_restored_thread_id", None)
            or self._rollouts()
        ):
            env["CODEX_HOME"] = str(self._codex_home())
        return env

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        assert self._workdir is not None
        self._install_profile()
        out = Path(self._workdir) / ".rsi-last-message.txt"
        base_url = self._codex_base_url()
        model = self._codex_model()
        # Default workspace-write. UDS to agent.gate.sock needs
        # sandbox_workspace_write.network_access=true (seccomp otherwise EPERM).
        # Prefer that over danger-full-access. RSI_CODEX_SANDBOX overrides mode.
        sandbox = (os.environ.get("RSI_CODEX_SANDBOX") or "workspace-write").strip() or "workspace-write"
        # One Codex session per Agent session, by default. With --ephemeral every
        # turn was a new conversation: a continuation retry reached a model that
        # had never seen the task, and no rollout existed to export as the native
        # trace. v02acc-b3-20261111a and v02bfix-a3-20261112a (child) each began
        # turns 2 and 3 at the same ~8k-token context and ended
        # continuation_missing. RSI_CODEX_RESUME=0 keeps the old per-turn session.
        resume_mode = codex_resume_enabled()
        turn_i = int(getattr(self, "_codex_turn_count", 0) or 0)
        ignored_rollouts = getattr(self, "_ignored_rollouts", None)
        # A restarted runner continues the session its CODEX_HOME already holds unless
        # fresh-session recovery explicitly requests a new rollout (and refuses to resume
        # an old rollout if turn 0 failed before creating a new one).
        pinned_thread = getattr(self, "_restored_thread_id", None)
        if getattr(self, "_fresh_session", False):
            resuming = False
            pinned_thread = None
        elif pinned_thread:
            resuming = resume_mode and bool(self._rollouts())
        elif ignored_rollouts:
            resuming = resume_mode and any(p.resolve() not in ignored_rollouts for p in self._rollouts())
        else:
            resuming = resume_mode and (turn_i > 0 or bool(self._rollouts()))
        if resuming:
            # `exec resume` takes no --sandbox; the mode is a config value there.
            resume_target = str(pinned_thread) if pinned_thread else "--last"
            argv = [binary, "-a", "never", "exec", "resume", resume_target, "--skip-git-repo-check",
                    "-c", f"sandbox_mode={_toml_string(sandbox)}"]
        else:
            argv = [binary, "-a", "never", "exec"]
            if not resume_mode:
                argv.append("--ephemeral")
            argv.extend(["--skip-git-repo-check", "--sandbox", sandbox])
        if base_url:
            # Custom provider config must be loaded — never --ignore-user-config.
            try:
                self._write_codex_provider_config(catalog=self._model_catalog(binary))
            except ValueError as error:
                return HarnessTurnResult(messages=(), status="error", error=str(error))
            # Belt-and-suspenders vs config.toml (Codex 0.145+ --disable).
            argv.extend(["--disable", "remote_compaction_v2"])
            argv.extend(["-c", f"model_auto_compact_token_limit={self._auto_compact_limit()}"])
        else:
            # No proxy URL: keep prior isolation from the host user config.
            argv.append("--ignore-user-config")
            # Still apply network_access for UDS when staying on workspace-write.
            net = (os.environ.get("RSI_CODEX_NETWORK_ACCESS") or "1").strip().lower()
            if sandbox == "workspace-write" and net not in {"0", "false", "no", "off"}:
                argv.extend(["-c", "sandbox_workspace_write.network_access=true"])
                argv.extend(["-c", "shell_environment_policy.inherit=all"])
        if base_url and sandbox == "workspace-write":
            # Reinforce config.toml via -c (Codex merges overrides).
            net = (os.environ.get("RSI_CODEX_NETWORK_ACCESS") or "1").strip().lower()
            if net not in {"0", "false", "no", "off"}:
                argv.extend(["-c", "sandbox_workspace_write.network_access=true"])
        # `codex exec resume` has no -C option. CliHarnessGlue.invoke already
        # runs in self._workdir, so the resumed session keeps the same cwd.
        if not resuming:
            argv.extend(["-C", str(self._workdir)])
        argv.extend(["-o", str(out)])
        if not base_url and model:
            argv.extend(["-c", f"model={_toml_string(model)}"])
        # Both `codex exec [PROMPT]` and `codex exec resume [SESSION_ID] [PROMPT]`
        # document "-" as read the instructions from stdin. Passing the text as well
        # would append it a second time as a <stdin> block.
        text = self._augment_prompt(prompt)
        argv.append("-")
        try:
            proc = self.invoke_with_prompt(argv, text)
            self._fresh_session = False
            self._codex_turn_count = int(getattr(self, "_codex_turn_count", 0) or 0) + 1
            reply = out.read_text(encoding="utf-8").strip() if out.exists() else None
            turn = self._codex_result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files, reply=reply or None,
            )
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))
        if turn.status != "ok":
            # The proxy's typed failure reaches Codex only as message text.
            from dataclasses import replace
            from multivac_rsi.runner.driver_errors import proxy_error_kind_from_text
            seen = " ".join(str(part or "") for part in (reply, getattr(proc, "stdout", ""),
                                                          getattr(proc, "stderr", ""), turn.error))
            kind = proxy_error_kind_from_text(seen, self._engine_env().get("RSI_DRIVER_PROXY_SCOPE_ID"))
            # A response stream the proxy closes mid-way (upstream broke after it started) reaches
            # Codex only as a closed stream; once its own retries are spent the turn ends like this.
            if kind is None and re.search(r"(?m)^ERROR: stream disconnected before completion\b", seen):
                kind = "driver_upstream_failed"
            if kind is not None:
                turn = replace(turn, error_kind=kind)
        return turn

    def _codex_result_from_process(
        self,
        prompt: str,
        proc: object,
        *,
        binary: str,
        surface_files: Sequence[str],
        reply: str | None = None,
    ) -> HarnessTurnResult:
        """Map Codex exit → turn result; degrade known post-DONE model-turn 400.

        Policy:
        - exit 0 → ok
        - non-zero + model-turn 400 + DONE/release evidence → ok + residual meta
          (Codex teardown/compaction failed after the agent finished the task)
        - otherwise → error (do not pretend)
        Lease/gate success remains the smoke's job (summary.ok), not inventable here.
        """
        # Duck-typed like CliHarnessGlue._result_from_process (tests pass simple stubs).
        if not hasattr(proc, "returncode"):
            return HarnessTurnResult(messages=(), status="error", error="invalid process result")
        base = self._result_from_process(
            prompt,
            proc,  # type: ignore[arg-type]
            binary=binary,
            surface_files=surface_files,
            reply=reply,
        )
        if int(getattr(proc, "returncode", 1) or 0) == 0:
            return base
        blob = "\n".join(
            [reply or "", proc.stdout or "", proc.stderr or "", base.error or ""]
        )
        if not (
            _codex_is_model_turn_end_error(blob) and _codex_task_appears_done(blob)
        ):
            return base
        msgs = list(base.messages)
        if msgs:
            last = msgs[-1]
            meta = dict(last.meta)
            meta["codex_turn_end_residual"] = "model_turn_400_after_done"
            meta["codex_exit_code"] = getattr(proc, "returncode", None)
            msgs[-1] = HarnessMessage(
                role=last.role,
                content=last.content,
                meta=meta,
            )
        note = (
            "codex residual: NewAPI/Gemini rejected a post-DONE request ending on a "
            "model turn (often remote compaction); task body shows DONE after release — "
            "marking turn ok with residual (lease success still verified via gate)."
        )
        return HarnessTurnResult(
            messages=tuple(msgs),
            status="ok",
            error=note,
        )


#: The one name OpenCode can ask for an output allowance by.
#:
#: Measured, not assumed.  Its ``@ai-sdk/openai-compatible`` provider
#: serializes the AI SDK's ``maxOutputTokens`` as ``max_tokens`` -- the
#: published package contains ``max_tokens: maxOutputTokens`` in both its chat
#: and completion models and the string ``max_completion_tokens`` nowhere at
#: all -- and the vendored ``opencode-ai@1.18.31`` has no setting that names
#: the field: its provider configuration schema (``packages/core/src/v1/
#: config/provider.ts`` at v1.18.31) gives a model ``limit``, ``options``,
#: ``headers``, ``cost`` and capability flags, and nothing that selects a wire
#: field name.  The only ``max_tokens`` -> ``max_completion_tokens`` rewrite in
#: that build is hard-coded inside the built-in ``snowflake-cortex`` provider's
#: own ``fetch`` and is unreachable from configuration.  A
#: ``compatibility.maxTokensField`` key does exist -- in a *later* schema
#: (``https://opencode.ai/config.json`` today declares it with the enum
#: ``max_completion_tokens`` / ``max_tokens``) -- but not in this build, which
#: would ignore it where it stands.  So the other field is refused below
#: rather than written into a file that would look configured and not be.
OUTPUT_LIMIT_FIELD = "max_tokens"


class OpenCodeHarness(CliHarnessGlue):
    engine_id = "opencode"
    image_file_tool = "read"
    license_note = "OpenCode — MIT (opencode-ai / anomalyco/opencode)"
    binary_candidates = ("opencode", "opencode-ai")
    install_env = "RSI_OPENCODE_HOME"
    driver_settings = {"base_url": ("RSI_OPENCODE_BASE_URL", "OPENAI_BASE_URL"),
                       "model": ("RSI_OPENCODE_MODEL", "OPENAI_MODEL"),
                       "provider": ("RSI_OPENCODE_PROVIDER",),
                       "api_key": ("OPENAI_API_KEY",),
                       "output_limit_parameter": ("RSI_AGENT_OUTPUT_LIMIT_PARAMETER",)}
    driver_defaults = {"provider": "newapi", "output_limit_parameter": OUTPUT_LIMIT_FIELD}
    driver_required = ("model",)
    # ``opencode run`` with no message reads it from a non-terminal stdin
    # (measured on 1.18.31), so the prompt is kept out of /proc: the PTY
    # carries only its output (see CliHarnessGlue._invoke_pty).
    prompt_delivery = "stdin"
    # OpenCode's output is a terminal UI; it is kept on a PTY.
    needs_pty = True
    # A leased worker reaches the control host and nothing else: a direct
    # connection to the configured gateway times out there, measured at 25 s,
    # while the same request through the control host answers in under a
    # second.  So an engine that is handed the gateway address verbatim
    # cannot reach a model from a worker at all -- which is what this engine
    # did, reporting only that it could not connect.  Routed, it is handed
    # the proxy's own endpoint on the control host instead.
    driver_proxy_routed = True
    # OpenCode reads a global ``AGENTS.md`` and ``skills/<name>/SKILL.md``
    # from its config directory ($XDG_CONFIG_HOME/opencode), so a configured
    # profile is rendered there before every turn, as for Codex.
    harness_profile = True
    # Sessions live in OpenCode's local database; ``opencode export`` writes
    # each as JSON, which trace_sources turns into JSONL under the workdir.
    native_trace_export = True
    native_checkpoint_export = True
    #: How this engine's archived session trace is read as activity
    #: (:mod:`multivac_rsi.activity.native`). A reference, so the runner imports no reader.
    native_activity = "multivac_rsi.activity.native:opencode"

    _SESSION_PIN_FILE = "opencode_session_pin.json"
    _SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
    _SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        super().start(workdir=workdir, config=config)
        assert self._surface is not None
        seed_platform_skills(self._surface)
        gate = config.get("agent_gate") if config else None
        if gate:
            os.environ.setdefault("RSI_AGENT_GATE", str(gate))
        # Writable XDG so provider config can land (ephemeral under workdir).
        xdg = Path(workdir) / ".xdg"
        (xdg / "config").mkdir(parents=True, exist_ok=True)
        (xdg / "data").mkdir(parents=True, exist_ok=True)
        (xdg / "state").mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("XDG_CONFIG_HOME", str(xdg / "config"))
        os.environ.setdefault("XDG_DATA_HOME", str(xdg / "data"))
        os.environ.setdefault("XDG_STATE_HOME", str(xdg / "state"))
        from multivac_rsi.runner.native_checkpoint import is_valid_opencode_session_id
        # Same-session multi-turn: preserve restored/pinned OpenCode session ID across start().
        self._opencode_turn_count = 0
        restored_pin = None
        binding = config.get("native_session_restore") if isinstance(config, Mapping) else None
        if isinstance(binding, Mapping) and binding.get("pinned", True) is not False:
            cand = binding.get("opencode_session_id") or binding.get("native_session_id")
            if is_valid_opencode_session_id(cand):
                restored_pin = str(cand)
        if not restored_pin:
            existing = getattr(self, "_opencode_session", None)
            if is_valid_opencode_session_id(existing):
                restored_pin = str(existing)
        if not restored_pin:
            restored_pin = self._read_session_pin(Path(workdir))
        self._opencode_session = restored_pin
        self._install_profile()

    def _config_dir(self) -> Path:
        """OpenCode's global config directory, where it reads AGENTS.md and skills/."""
        return self.gateway_config_path().parent

    def _install_profile(self) -> None:
        """Render the harness profile as OpenCode's global ``AGENTS.md`` and skills, every turn.

        A layer above may replace the profile between turns, so it is rendered
        again before each one; skills the profile no longer has are removed.
        """
        if self._surface is not None:
            _render_profile(self._surface.paths.profile, self._config_dir(), "AGENTS.md")

    def _cli(self, binary: str, *args: str, timeout_s: int = 120) -> str | None:
        """Stdout of an OpenCode housekeeping command, or None when it fails.

        Not a turn: no PTY, no prompt, stdin closed. ``session list`` and
        ``export`` read OpenCode's local database and answer in about a second.

        Stdout is a regular file, not a pipe: OpenCode (Bun) exits before a
        pipe drains, so a pipe returned the first 131072 bytes of a long
        session's export (measured on 1.18.31) -- JSON that does not parse,
        and a required trace lost after a 7.5 h session
        (v02ocpi-opencode-20261113a). A file receives every byte.
        """
        import subprocess
        import tempfile
        try:
            with tempfile.TemporaryFile() as output:
                proc = subprocess.run([binary, *args], stdout=output, stderr=subprocess.DEVNULL,
                                      timeout=safe_subprocess_timeout(timeout_s), stdin=subprocess.DEVNULL,
                                      cwd=str(self._workdir), env=self._engine_env())
                output.seek(0)
                text = output.read().decode("utf-8", errors="replace")
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        return text if proc.returncode == 0 else None

    def _sessions(self, binary: str | None = None) -> list[dict]:
        """OpenCode's sessions in this workdir, oldest first."""
        binary = binary or self._binary
        if not binary or self._workdir is None:
            return []
        out = self._cli(binary, "session", "list", "--format", "json") or ""
        start = out.find("[")
        try:
            rows = json.loads(out[start:]) if start >= 0 else []
        except ValueError:
            return []
        here = Path(self._workdir).resolve()
        mine = []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or not str(row.get("id") or "").startswith("ses_"):
                continue
            try:
                if Path(str(row.get("directory") or "")).resolve() != here:
                    continue
            except OSError:
                continue
            mine.append(row)
        return sorted(mine, key=lambda row: (row.get("created") or 0, str(row["id"])))

    def _opencode_data_dir(
        self,
        workdir: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Path:
        wd = Path(workdir) if workdir is not None else (Path(self._workdir) if self._workdir is not None else Path("."))
        local_dir = wd / ".xdg" / "data" / "opencode"
        if env and env.get("XDG_DATA_HOME"):
            env_xdg_path = Path(str(env["XDG_DATA_HOME"]))
            # Only honor env XDG_DATA_HOME for restore if it stays strictly inside workdir;
            # never let a stale host XDG_DATA_HOME escape workdir during checkpoint restore.
            if workdir is not None:
                try:
                    if env_xdg_path.resolve(strict=False).is_relative_to(wd.resolve(strict=False)):
                        return env_xdg_path / "opencode"
                except OSError:
                    pass
                return local_dir
            return env_xdg_path / "opencode"
        if workdir is not None or local_dir.exists():
            return local_dir
        env_xdg = os.environ.get("XDG_DATA_HOME")
        if env_xdg:
            env_dir = Path(env_xdg) / "opencode"
            if env_dir.exists():
                return env_dir
        return local_dir

    def _session_pin_path(self, workdir: Path | None = None) -> Path:
        wd = Path(workdir) if workdir is not None else Path(self._workdir or ".")
        if wd.is_symlink():
            raise ValueError("opencode workdir must not be a symlink")
        rsi_dir = wd / ".rsi"
        if rsi_dir.is_symlink():
            raise ValueError("opencode .rsi directory must not be a symlink")
        pin_path = rsi_dir / self._SESSION_PIN_FILE
        if pin_path.is_symlink():
            raise ValueError("opencode session pin file must not be a symlink")
        return pin_path

    def _read_session_pin(self, workdir: Path | None = None) -> str | None:
        if workdir is None and self._workdir is None:
            return None
        try:
            pin_path = self._session_pin_path(workdir)
        except ValueError:
            return None
        if not pin_path.is_file():
            return None
        try:
            data = json.loads(pin_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        from multivac_rsi.runner.native_checkpoint import is_valid_opencode_session_id
        if isinstance(data, dict):
            sid = data.get("opencode_session_id")
            if is_valid_opencode_session_id(sid):
                return str(sid)
        return None

    def _write_session_pin(
        self,
        opencode_sid: str,
        *,
        session_id: str | None = None,
        workdir: Path | None = None,
    ) -> Path:
        from multivac_rsi.runner.native_checkpoint import is_valid_opencode_session_id
        if not is_valid_opencode_session_id(opencode_sid):
            raise ValueError(f"invalid opencode session id: {opencode_sid!r}")
        pin_path = self._session_pin_path(workdir)
        pin_path.parent.mkdir(parents=True, exist_ok=True)
        staging = pin_path.with_name(f".{pin_path.name}.tmp.{os.getpid()}")
        if staging.is_symlink():
            raise ValueError("opencode session pin staging path must not be a symlink")
        payload = {"opencode_session_id": opencode_sid}
        if session_id:
            payload["session_id"] = session_id
        with staging.open("w", encoding="utf-8") as output:
            os.chmod(staging, 0o600)
            json.dump(payload, output, sort_keys=True)
            output.write("\n")
        os.replace(staging, pin_path)
        os.chmod(pin_path, 0o600)
        return pin_path

    def prepare_fresh_session(self, session_id: str | None = None) -> None:
        """Mark turn 0 to start a fresh OpenCode session while keeping prior exports."""
        self._fresh_session = True
        self._opencode_session = None
        if self._workdir is not None:
            try:
                pin_path = self._session_pin_path(self._workdir)
                if pin_path.is_file():
                    pin_path.unlink()
            except (OSError, ValueError):
                pass

    def _pinned_session(self, binary: str | None = None) -> str | None:
        """The OpenCode session this Agent session continues, once one exists.

        The oldest session in the workdir: the first turn creates it, and a
        subagent session created later is never mistaken for it. A restarted
        runner finds the same one in the same OpenCode data directory or pin file.
        """
        pinned = getattr(self, "_opencode_session", None)
        if not pinned and self._workdir is not None:
            pinned = self._read_session_pin(self._workdir)
            if pinned:
                self._opencode_session = pinned
        if not pinned:
            ignored = set(getattr(self, "_ignored_sessions", ()) or ())
            sessions = [row for row in self._sessions(binary) if str(row["id"]) not in ignored]
            pinned = str(sessions[0]["id"]) if sessions else None
            self._opencode_session = pinned
            if pinned and self._workdir is not None:
                try:
                    self._write_session_pin(pinned, workdir=self._workdir)
                except (OSError, ValueError):
                    pass
        return pinned

    def _trace_dir(self) -> Path:
        assert self._workdir is not None
        return Path(self._workdir) / ".rsi" / "opencode-trace"

    @classmethod
    def _is_sqlite_file(cls, path: Path) -> bool:
        if path.name.endswith(cls._SQLITE_SUFFIXES):
            return True
        try:
            with path.open("rb") as inp:
                return inp.read(16) == b"SQLite format 3\x00"
        except OSError:
            return False

    @classmethod
    def _backup_sqlite(cls, src: Path, dst: Path) -> None:
        """Take a consistent WAL-safe single-file DELETE-mode SQLite snapshot via sqlite3.Connection.backup()."""
        import sqlite3
        from multivac_rsi.runner.native_checkpoint import _sqlite_ro_uri

        if src.is_symlink() or not src.is_file():
            raise ValueError("sqlite checkpoint source must be a regular file")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            raise ValueError("sqlite backup destination must not be a symlink")
        if dst.exists():
            dst.unlink()
        try:
            src_conn = sqlite3.connect(str(src), timeout=10.0)
        except sqlite3.Error:
            src_conn = sqlite3.connect(_sqlite_ro_uri(src, immutable=False), uri=True)
        try:
            dst_conn = sqlite3.connect(str(dst))
            try:
                src_conn.backup(dst_conn)
                # Switch backup destination out of WAL mode so the archived DB is a
                # strictly self-contained single-file DELETE-mode SQLite database.
                dst_conn.execute("PRAGMA journal_mode=DELETE")
                dst_conn.commit()
            finally:
                dst_conn.close()
        finally:
            src_conn.close()
        for suf in cls._SQLITE_SIDECAR_SUFFIXES:
            sidecar = dst.with_name(dst.name + suf)
            if sidecar.is_symlink():
                raise ValueError("sqlite backup sidecar must not be a symlink")
            if sidecar.is_file():
                sidecar.unlink()
        os.chmod(dst, 0o600)

    @classmethod
    def _read_session_id_from_sqlite(cls, db_path: Path) -> str | None:
        import sqlite3
        from multivac_rsi.runner.native_checkpoint import _sqlite_ro_uri, is_valid_opencode_session_id

        if db_path.is_symlink() or not db_path.is_file():
            return None
        try:
            conn = sqlite3.connect(_sqlite_ro_uri(db_path, immutable=False), uri=True)
        except sqlite3.Error:
            return None
        try:
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.execute("PRAGMA query_only = ON")
            tables = {
                str(r[0]).lower(): str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                if r and isinstance(r[0], str)
            }
            sess_table = tables.get("session")
            if not sess_table:
                return None
            quoted = '"' + sess_table.replace('"', '""') + '"'
            cols = [str(c[1]) for c in conn.execute(f"PRAGMA table_info({quoted})").fetchall()]
            if "id" not in cols:
                return None
            row = conn.execute(f"SELECT id FROM {quoted} ORDER BY rowid ASC LIMIT 1").fetchone()
            if row and is_valid_opencode_session_id(row[0]):
                return str(row[0])
        except sqlite3.Error:
            return None
        finally:
            conn.close()
        return None

    def _detect_opencode_session_id(self, data_dir: Path | None = None) -> str | None:
        from multivac_rsi.runner.native_checkpoint import is_valid_opencode_session_id

        pinned = getattr(self, "_opencode_session", None)
        if is_valid_opencode_session_id(pinned):
            return str(pinned)
        if self._workdir is not None:
            file_pin = self._read_session_pin(self._workdir)
            if file_pin:
                return file_pin
        if self._binary and self._workdir is not None:
            ignored = set(getattr(self, "_ignored_sessions", ()) or ())
            sessions = [row for row in self._sessions(self._binary) if str(row["id"]) not in ignored]
            if sessions and is_valid_opencode_session_id(sessions[0].get("id")):
                return str(sessions[0]["id"])
        target_dir = data_dir if data_dir is not None else (self._opencode_data_dir() if self._workdir is not None else None)
        if target_dir is not None and target_dir.is_dir() and not target_dir.is_symlink():
            for child in sorted(target_dir.rglob("*")):
                if child.is_symlink() or not child.is_file():
                    continue
                if child.name.endswith(self._SQLITE_SIDECAR_SUFFIXES):
                    continue
                if self._is_sqlite_file(child):
                    found = self._read_session_id_from_sqlite(child)
                    if found:
                        return found
        if self._workdir is not None:
            tdir = self._trace_dir()
            if tdir.is_dir() and not tdir.is_symlink():
                for p in sorted(tdir.glob("*.jsonl")):
                    if p.is_symlink() or not p.is_file():
                        continue
                    try:
                        first = p.read_text(encoding="utf-8", errors="replace").splitlines()[0]
                        row = json.loads(first)
                        if isinstance(row, dict) and row.get("type") == "session":
                            info = row.get("info") if isinstance(row.get("info"), dict) else {}
                            if is_valid_opencode_session_id(info.get("id")):
                                return str(info["id"])
                    except (OSError, IndexError, ValueError):
                        continue
        return None

    def cleanup_checkpoint_staging(self) -> None:
        """Remove temporary SQLite checkpoint staging files after export."""
        import shutil

        if self._workdir is None:
            return
        staging_root = Path(self._workdir) / ".rsi" / "opencode-checkpoint-staging"
        if staging_root.is_symlink():
            return
        if staging_root.is_dir():
            shutil.rmtree(staging_root, ignore_errors=True)

    def stop(self) -> None:
        self.cleanup_checkpoint_staging()
        super().stop()

    def checkpoint_sources(self, session_id: str) -> tuple:
        import shutil
        from multivac_rsi.runner.trace_evidence import TraceEvidenceError, TraceSource

        if self._workdir is None:
            return ()
        workdir = Path(self._workdir)
        rsi_dir = workdir / ".rsi"
        if workdir.is_symlink() or rsi_dir.is_symlink():
            raise TraceEvidenceError("opencode checkpoint directory cannot be a symlink")
        staging_root = rsi_dir / "opencode-checkpoint-staging"
        if staging_root.is_symlink():
            raise TraceEvidenceError("opencode checkpoint staging cannot be a symlink")
        if staging_root.exists():
            shutil.rmtree(staging_root)
        staging_root.mkdir(mode=0o700, parents=True, exist_ok=True)

        data_dir = self._opencode_data_dir()
        if data_dir.is_symlink():
            raise TraceEvidenceError("opencode data directory cannot be a symlink")

        sqlite_sources: list[TraceSource] = []
        other_store_sources: list[TraceSource] = []
        trace_sources_list: list[TraceSource] = []
        used_labels: set[str] = set()

        if data_dir.is_dir():
            for dirpath, dirnames, filenames in os.walk(data_dir, topdown=True, followlinks=False):
                cur = Path(dirpath)
                # Reject symlinks inside opencode data store
                for dname in list(dirnames):
                    if (cur / dname).is_symlink():
                        raise TraceEvidenceError("opencode data store cannot contain symlinks")
                dirnames.sort()
                for fname in sorted(filenames):
                    fpath = cur / fname
                    if fpath.is_symlink():
                        raise TraceEvidenceError("opencode data store cannot contain symlinks")
                    if not fpath.is_file():
                        continue
                    if fname.endswith(self._SQLITE_SIDECAR_SUFFIXES):
                        continue
                    rel_in_data = fpath.relative_to(data_dir).as_posix()
                    rel_in_archive = f"xdg_data/opencode/{rel_in_data}"
                    dst = staging_root / rel_in_archive
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    label = _dedup_trace_label(f"opencode/{rel_in_data}", used_labels)
                    if self._is_sqlite_file(fpath):
                        self._backup_sqlite(fpath, dst)
                        sqlite_sources.append(
                            TraceSource(staging_root, rel_in_archive, label, format="sqlite", kind="native_sqlite")
                        )
                    else:
                        shutil.copyfile(fpath, dst)
                        os.chmod(dst, 0o600)
                        fmt = "json" if fname.endswith(".json") else ("jsonl" if fname.endswith(".jsonl") else "binary")
                        other_store_sources.append(
                            TraceSource(staging_root, rel_in_archive, label, format=fmt, kind="native_store")
                        )

        opencode_sid = self._detect_opencode_session_id(data_dir)
        tdir = self._trace_dir()
        if tdir.is_symlink():
            raise TraceEvidenceError("opencode trace directory cannot be a symlink")
        if tdir.is_dir():
            trace_files: list[Path] = []
            for p in sorted(tdir.glob("*.jsonl")):
                if p.is_symlink():
                    raise TraceEvidenceError("opencode trace file cannot be a symlink")
                if p.is_file():
                    trace_files.append(p)
            if opencode_sid:
                expected_name = re.sub(r"[^A-Za-z0-9_-]", "_", opencode_sid) + ".jsonl"
                trace_files.sort(
                    key=lambda p: (
                        0 if p.name == expected_name else (1 if opencode_sid in p.name else 2),
                        p.name,
                    )
                )
            for p in trace_files:
                rel_in_archive = f"opencode_trace/{p.name}"
                dst = staging_root / rel_in_archive
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst)
                os.chmod(dst, 0o600)
                label = _dedup_trace_label(f"native/opencode-{p.name}", used_labels)
                trace_sources_list.append(
                    TraceSource(staging_root, rel_in_archive, label, format="jsonl", kind="native_jsonl")
                )

        if not sqlite_sources and not other_store_sources and not trace_sources_list:
            return ()

        ordered = [*sqlite_sources, *other_store_sources, *trace_sources_list]
        meta_payload: dict[str, object] = {"session_id": session_id, "cwd": str(workdir)}
        if opencode_sid:
            meta_payload["opencode_session_id"] = opencode_sid
        meta_rel = "meta/opencode_session.json"
        meta_dst = staging_root / meta_rel
        meta_dst.parent.mkdir(parents=True, exist_ok=True)
        with meta_dst.open("w", encoding="utf-8") as out:
            os.chmod(meta_dst, 0o600)
            json.dump(meta_payload, out, sort_keys=True)
            out.write("\n")
        ordered.append(
            TraceSource(staging_root, meta_rel, "meta/opencode_session.json", format="json", kind="metadata")
        )
        return tuple(ordered)

    def checkpoint_metadata(self, session_id: str) -> dict:
        if self._workdir is None:
            return {}
        data_dir = self._opencode_data_dir()
        has_store = data_dir.is_dir() and any(
            p.is_file() and not p.is_symlink() and not p.name.endswith(self._SQLITE_SIDECAR_SUFFIXES)
            for p in data_dir.rglob("*")
        )
        opencode_sid = self._detect_opencode_session_id(data_dir)
        meta: dict[str, object] = {
            "cwd": str(self._workdir),
            "format": "opencode_session_store" if has_store else "opencode_export_jsonl",
        }
        if opencode_sid:
            meta["opencode_session_id"] = opencode_sid
            meta["native_session_id"] = opencode_sid
        return meta

    def restore_checkpoint(
        self,
        archive_path: Path,
        workdir: Path,
        session_id: str,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        secrets=(),
        env: Mapping[str, str] | None = None,
        overwrite: bool = False,
    ) -> dict:
        import hashlib
        from pathlib import PurePosixPath
        import shutil
        import subprocess
        import tarfile
        from multivac_rsi.runner.native_checkpoint import (
            TraceEvidenceError,
            _safe_read_tar_member,
            _write_restored_file,
            is_valid_opencode_session_id,
            validate_native_checkpoint,
        )

        archive_path = Path(archive_path)
        workdir = Path(workdir)
        if workdir.is_symlink():
            raise TraceEvidenceError("opencode workdir cannot be a symlink")
        verified = validate_native_checkpoint(
            archive_path,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            engine="opencode",
        )
        opencode_data_dir = self._opencode_data_dir(workdir=workdir, env=env)
        xdg_data_dir = opencode_data_dir.parent
        rsi_dir = workdir / ".rsi"
        trace_dir = rsi_dir / "opencode-trace"
        for check_dir in (xdg_data_dir.parent, xdg_data_dir, opencode_data_dir, rsi_dir, trace_dir):
            if check_dir.is_symlink():
                raise TraceEvidenceError("opencode restore directory cannot be a symlink")

        restored_paths: list[str] = []
        restored_store_files: list[Path] = []
        restored_trace_files: list[Path] = []
        meta_sid: str | None = None
        total_read = 0

        with tarfile.open(archive_path, "r:gz") as archive:
            for item in verified["files"]:
                member_rel = PurePosixPath(item["path"])
                member = archive.getmember(member_rel.as_posix())
                raw = _safe_read_tar_member(archive, member, max_bytes - total_read)
                total_read += len(raw)
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise TraceEvidenceError("checkpoint changed after validation")

                if member_rel.as_posix() == "meta/opencode_session.json":
                    try:
                        parsed_meta = json.loads(raw.decode("utf-8"))
                        if isinstance(parsed_meta, dict):
                            cand = parsed_meta.get("opencode_session_id")
                            if is_valid_opencode_session_id(cand):
                                meta_sid = str(cand)
                    except (UnicodeDecodeError, ValueError):
                        pass
                    continue

                if member_rel.parts[:2] == ("xdg_data", "opencode") and len(member_rel.parts) >= 3:
                    sub_rel = PurePosixPath(*member_rel.parts[2:])
                    is_sqlite = item.get("format") == "sqlite" or sub_rel.name.endswith(self._SQLITE_SUFFIXES)
                    if is_sqlite and overwrite:
                        target_db = opencode_data_dir / sub_rel
                        for suf in self._SQLITE_SIDECAR_SUFFIXES:
                            sidecar = target_db.with_name(target_db.name + suf)
                            if sidecar.is_symlink():
                                raise TraceEvidenceError("opencode sqlite sidecar cannot be a symlink")
                            if sidecar.is_file():
                                sidecar.unlink()
                    dest = _write_restored_file(opencode_data_dir, sub_rel, raw, overwrite=overwrite)
                    restored_store_files.append(dest)
                    restored_paths.append(str(dest))
                elif member_rel.parts[0] == "opencode_trace" or member_rel.name.endswith(".jsonl"):
                    dest = _write_restored_file(trace_dir, PurePosixPath(member_rel.name), raw, overwrite=overwrite)
                    restored_trace_files.append(dest)
                    restored_paths.append(str(dest))
                else:
                    dest = _write_restored_file(opencode_data_dir, member_rel, raw, overwrite=overwrite)
                    restored_store_files.append(dest)
                    restored_paths.append(str(dest))

        vmeta = verified.get("metadata") if isinstance(verified.get("metadata"), dict) else {}
        opencode_sid: str | None = None
        for cand in (
            meta_sid,
            vmeta.get("opencode_session_id"),
            verified.get("native_session_id"),
            vmeta.get("sqlite_first_session_id"),
        ):
            if is_valid_opencode_session_id(cand):
                opencode_sid = str(cand)
                break
        if opencode_sid is None:
            for db_candidate in restored_store_files:
                if self._is_sqlite_file(db_candidate):
                    found = self._read_session_id_from_sqlite(db_candidate)
                    if found:
                        opencode_sid = found
                        break
        if opencode_sid is None and restored_trace_files:
            for tf in restored_trace_files:
                try:
                    first_line = tf.read_text(encoding="utf-8", errors="replace").splitlines()[0]
                    row = json.loads(first_line)
                    if isinstance(row, dict) and row.get("type") == "session":
                        info = row.get("info") if isinstance(row.get("info"), dict) else {}
                        if is_valid_opencode_session_id(info.get("id")):
                            opencode_sid = str(info["id"])
                            break
                except (OSError, IndexError, ValueError):
                    continue

        imported_via_cli = False
        restore_mode = "sqlite_store" if restored_store_files else "exported_jsonl"
        if not restored_store_files and restored_trace_files:
            # Legacy exported JSONL checkpoint: pick the trace matching opencode_sid (not blind [0]),
            # reconstruct OpenCode export JSON, and attempt best-effort ``opencode import`` with isolated XDG.
            primary_trace = restored_trace_files[0]
            if opencode_sid:
                expected_trace_name = f"{opencode_sid}.jsonl"
                for cand_tf in restored_trace_files:
                    if cand_tf.name == expected_trace_name or opencode_sid in cand_tf.name:
                        primary_trace = cand_tf
                        break
            session_info: dict = {}
            messages: list[dict] = []
            for line in primary_trace.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("type") == "session" and isinstance(row.get("info"), dict):
                    session_info = dict(row["info"])
                elif row.get("type") == "message":
                    msg_doc = {k: v for k, v in row.items() if k != "type"}
                    messages.append(msg_doc)
            export_doc = {"info": session_info, "messages": messages}
            safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", opencode_sid or session_id) or "session"
            export_json_bytes = (json.dumps(export_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            export_json_path = _write_restored_file(
                trace_dir, PurePosixPath(f"{safe_name}.export.json"), export_json_bytes, overwrite=True
            )
            restored_paths.append(str(export_json_path))
            binary = self._binary or shutil.which("opencode") or shutil.which("opencode-ai")
            if binary:
                try:
                    xdg_root = workdir / ".xdg"
                    xdg_cfg = xdg_root / "config"
                    xdg_state = xdg_root / "state"
                    for check_p in (xdg_root, xdg_cfg, xdg_state):
                        if check_p.is_symlink():
                            raise TraceEvidenceError("opencode XDG directory cannot be a symlink")
                    xdg_cfg.mkdir(parents=True, exist_ok=True)
                    xdg_state.mkdir(parents=True, exist_ok=True)
                    xdg_data_dir.mkdir(parents=True, exist_ok=True)
                    import_env = {**os.environ, **(dict(env) if env else {})}
                    import_env["XDG_DATA_HOME"] = str(xdg_data_dir)
                    import_env["XDG_CONFIG_HOME"] = str(xdg_cfg)
                    import_env["XDG_STATE_HOME"] = str(xdg_state)
                    proc = subprocess.run(
                        [binary, "import", str(export_json_path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        stdin=subprocess.DEVNULL,
                        cwd=str(workdir),
                        env=import_env,
                        timeout=30,
                    )
                    imported_via_cli = proc.returncode == 0
                except (OSError, subprocess.SubprocessError, ValueError):
                    imported_via_cli = False

            should_pin_meta = bool(opencode_sid) and imported_via_cli
            meta_bytes = (
                json.dumps(
                    {
                        "engine": "opencode",
                        "session_id": verified["session_id"],
                        "opencode_session_id": opencode_sid,
                        "restore_mode": restore_mode,
                        "imported_via_cli": imported_via_cli,
                        "pinned": should_pin_meta,
                        "export_json": str(export_json_path),
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            meta_path = _write_restored_file(
                rsi_dir, PurePosixPath("opencode_restore_meta.json"), meta_bytes, overwrite=True
            )
            restored_paths.append(str(meta_path))

        # Only pin ses_... when the session actually exists in OpenCode's DB
        # (sqlite_store restored OR legacy JSONL successfully imported via CLI).
        should_pin = bool(opencode_sid) and (restore_mode == "sqlite_store" or imported_via_cli)
        if should_pin and opencode_sid:
            self._opencode_session = opencode_sid
            self._fresh_session = False
            self._write_session_pin(opencode_sid, session_id=verified["session_id"], workdir=workdir)
        else:
            self._opencode_session = None
            pin_path = self._session_pin_path(workdir)
            if pin_path.is_file():
                pin_path.unlink()

        binding = {
            "engine": "opencode",
            "session_id": verified["session_id"],
            "native_session_id": (opencode_sid if should_pin else None) or verified["session_id"],
            "opencode_session_id": opencode_sid if should_pin else None,
            "session_relative_path": verified["session_relative_path"],
            "session_sha256": verified["session_sha256"],
            "restore_mode": restore_mode,
            "pinned": should_pin,
        }
        self._native_restore = dict(binding)
        return {
            "ok": True,
            "engine": "opencode",
            "schema_version": verified["schema_version"],
            "session_id": verified["session_id"],
            "native_session_id": opencode_sid or verified["session_id"],
            "opencode_session_id": opencode_sid,
            "restore_mode": restore_mode,
            "imported_via_cli": imported_via_cli,
            "pinned": should_pin,
            "restored_paths": restored_paths,
            "binding": binding,
            "archive_sha256": verified["archive_sha256"],
        }

    def _export_session(self, binary: str, session: str) -> None:
        """Rewrite one session's export as JSONL: a ``session`` row, then a ``message`` row each.

        ``opencode export`` prints one pretty-printed JSON document; the trace
        evidence reads JSON objects one per line, so the document is split at
        its own message boundaries and nothing inside a message is changed.
        Works on a session whose turn was killed: the export of one that the
        deadline ended still shows the tool call that was running.
        """
        out = self._cli(binary, "export", session)
        start = (out or "").find("{")
        try:
            document = json.loads(out[start:]) if out and start >= 0 else None
        except ValueError:
            document = None
        if not isinstance(document, dict) or not isinstance(document.get("messages"), list):
            return
        rows = [{"type": "session", "info": document.get("info")}]
        rows.extend({"type": "message", **message} for message in document["messages"]
                    if isinstance(message, dict))
        folder = self._trace_dir()
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (re.sub(r"[^A-Za-z0-9_-]", "_", session) + ".jsonl")
        temporary = target.with_suffix(".jsonl.partial")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        os.replace(temporary, target)

    def trace_sources(self, session_id: str) -> tuple:
        """This workdir's OpenCode sessions, exported now; the last export when that fails."""
        from multivac_rsi.runner.trace_evidence import TraceSource
        if self._workdir is None:
            return ()
        if self._binary:
            for session in self._sessions(self._binary):
                self._export_session(self._binary, str(session["id"]))
        folder = self._trace_dir()
        used_labels: set[str] = set()
        return tuple(
            TraceSource(folder, path.name, _dedup_trace_label(f"native/opencode-{path.name}", used_labels))
            for path in sorted(folder.glob("*.jsonl"))
        )

    def _engine_env(self) -> dict[str, str]:
        env = super()._engine_env()
        # The run's output allowance, through the one lever OpenCode gives for
        # it.  Measured off ``opencode-ai@1.18.31``:
        # ``ProviderTransform.maxOutputTokens`` is ``Math.min(model.limit
        # .output, outputTokenMax) || outputTokenMax`` and its result goes to
        # ``streamText`` as ``maxOutputTokens``, which
        # ``@ai-sdk/openai-compatible`` serializes as ``max_tokens``.
        # ``outputTokenMax`` is the built-in ``OUTPUT_TOKEN_MAX`` of 32000
        # unless ``OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX`` names another
        # (``packages/opencode/src/effect/runtime-flags.ts``, which takes a
        # positive integer and ignores anything else).  So the engine was not
        # sending no allowance -- it was sending 32000, a number no run chose,
        # which a bound declared below it refuses outright and a bound above it
        # meters as if the Agent had asked for 32000.  Naming the ceiling makes
        # the request carry the configured allowance: for a provider the
        # catalogue does not know, which is every gateway this writes a
        # provider for, ``limit.output`` merges to 0 and ``0 || ceiling`` is
        # the ceiling exactly; for one it does know, the smaller of the two
        # wins, which is still never above what the run configured.
        if self._workdir is not None and (Path(self._workdir) / ".xdg" / "data" / "opencode").is_dir():
            env["XDG_DATA_HOME"] = str(Path(self._workdir) / ".xdg" / "data")
        env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = str(
            resolve_max_tokens(model=self.driver_setting("model") or None,
                               harness=self.engine_id))
        return env

    def gateway_config_path(self) -> Path:
        cfg_home = Path(
            os.environ.get("XDG_CONFIG_HOME")
            or str(Path(self._workdir or ".") / ".xdg" / "config")
        )
        return cfg_home / "opencode" / "opencode.json"

    def gateway_document(self, **context: object):
        """XDG opencode.json for an openai-compatible gateway (provider=newapi)."""
        from multivac_rsi.runner.provider_config import Computed, CredentialRef, Setting, document

        if not self.driver_setting("base_url") or not self.driver_setting("api_key"):
            # No gateway configured: OpenCode keeps its own configuration.
            return None
        settings = self.gateway()
        parameter = settings["output_limit_parameter"]
        if parameter != OUTPUT_LIMIT_FIELD:
            # Refused rather than written: see OUTPUT_LIMIT_FIELD for why this
            # build can only ask by that one name.  A metered driver admits
            # exactly the field the run configured, so a run that configures
            # the other one has selected a harness that cannot satisfy it, and
            # saying so here beats every request coming back as
            # driver_request_or_usage_invalid with no field named.
            raise ValueError(
                f"opencode asks for its output allowance as {OUTPUT_LIMIT_FIELD} and cannot name "
                f"{parameter!r}: the vendored opencode-ai@1.18.31 provider configuration has no "
                f"output-allowance field selector, so configure the agent driver's "
                f"output_limit_parameter as {OUTPUT_LIMIT_FIELD} or select another harness")
        body = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                Setting("provider"): {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": Computed(lambda values: _gateway_display(values["provider"])),
                    # OpenCode resolves this at runtime; the credential must
                    # not be persisted in the worker workspace or artifacts.
                    "options": {"baseURL": Setting("base_url"),
                                "apiKey": CredentialRef("braced")},
                    # The allowance is not configured here; see
                    # ``_engine_env``.  OpenCode's per-model ``limit.output``
                    # is the same slot its models.dev catalogue fills, and its
                    # schema requires ``limit.context`` beside it, so writing
                    # one would replace a real context window with a number
                    # this run has nothing to say about.
                    # ``modalities`` is what lets OpenCode's ``read`` hand an
                    # image to the model; written only for a driver that
                    # declares image input, so a text model stays text-only.
                    "models": {Setting("model", via=_bare_model):
                               {"name": Setting("model", via=_bare_model),
                                **({"modalities": {"input": ["text", "image"], "output": ["text"]}}
                                   if self.image_input_enabled() else {})}},
                }
            },
        }
        return document("json", body, settings,
                        credential_variable=self.driver_settings["api_key"][0])

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        assert self._workdir is not None
        self._install_profile()
        try:
            self.write_gateway_config()
        except ValueError as e:
            return HarnessTurnResult(messages=(), status="error", error=str(e))
        argv = [binary, "run", "--auto", "--dir", str(self._workdir)]
        # The same declaration the document uses, so the model OpenCode is asked
        # for is the model the document configures. Reading the process
        # environment here instead meant a run config could select one model and
        # a stale worker environment ask for another.
        model = self.driver_setting("model")
        if model:
            # OpenCode wants provider/model; a bare id takes the declared provider.
            if "/" not in model:
                model = self.driver_setting("provider") + "/" + model
            argv.extend(["-m", model])
        # One OpenCode session per Agent session, by default, as for Codex
        # (703e5309): without it every turn was a new conversation, so a
        # continuation turn reached a model that had never seen the task.
        # RSI_OPENCODE_RESUME=0 keeps the old per-turn session. A Host session
        # id is never an OpenCode id (those are ``ses_...``), so the session is
        # the one OpenCode itself created in this workdir.
        resume = opencode_resume_enabled()
        turns = int(getattr(self, "_opencode_turn_count", 0) or 0)
        fresh_session = bool(getattr(self, "_fresh_session", False))
        if fresh_session:
            ignored = set(getattr(self, "_ignored_sessions", ()) or ())
            ignored.update(str(row["id"]) for row in self._sessions(binary))
            self._ignored_sessions = ignored
            self._opencode_session = None
        if resume and not fresh_session:
            from multivac_rsi.runner.native_checkpoint import is_valid_opencode_session_id
            native = str(session_id) if is_valid_opencode_session_id(session_id) else self._pinned_session(binary)
            if native and not is_valid_opencode_session_id(native):
                native = None
            if native:
                argv.extend(["--session", native])
            elif turns > 0 and not getattr(self, "_ignored_sessions", None):
                argv.append("--continue")
        try:
            proc = self.invoke_with_prompt(argv, prompt)
            self._fresh_session = False
            self._opencode_turn_count = turns + 1
            if resume:
                self._pinned_session(binary)
            turn = self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files,
            )
            # The proxy's typed refusal reaches OpenCode only as output text,
            # and under a PTY both streams arrive on stdout, so both are read.
            return self.classified_proxy_failure(
                turn, getattr(proc, "stdout", ""), getattr(proc, "stderr", ""), turn.error)
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))


class PiHarness(CliHarnessGlue):
    engine_id = "pi"
    image_file_tool = "read"
    license_note = "Pi agent harness — MIT (@earendil-works/pi-coding-agent)"
    binary_candidates = ("pi",)
    install_env = "RSI_PI_HOME"
    driver_settings = {"base_url": ("RSI_PI_BASE_URL", "OPENAI_BASE_URL"),
                       "model": ("RSI_PI_MODEL", "OPENAI_MODEL"),
                       "provider": ("RSI_PI_PROVIDER",),
                       "api_key": ("OPENAI_API_KEY",),
                       "api_protocol": ("RSI_AGENT_API_PROTOCOL",),
                       "output_limit_parameter": ("RSI_AGENT_OUTPUT_LIMIT_PARAMETER",)}
    # Pi talks to the gateway as a plain OpenAI provider, where the others name
    # the gateway itself; declared rather than buried so the difference is visible.
    driver_defaults = {"provider": "openai", "api_protocol": "chat_completions",
                       "output_limit_parameter": "max_tokens"}
    driver_required = ("model",)
    # ``pi -p`` reads piped stdin as the prompt when it is given no message
    # (measured on 0.85.1); see OpenCodeHarness.prompt_delivery.
    prompt_delivery = "stdin"
    # Pi (Node) keeps its output on a PTY, as OpenCode does.
    needs_pty = True
    # A leased worker reaches the control host and nothing else: a direct
    # connection to the configured gateway times out there, measured at 25 s,
    # while the same request through the control host answers in under a
    # second.  So an engine that is handed the gateway address verbatim
    # cannot reach a model from a worker at all -- which is what this engine
    # did, reporting only that its request timed out.  Routed, it is handed
    # the proxy's own endpoint on the control host instead.
    driver_proxy_routed = True
    # Pi reads a global ``AGENTS.md`` and ``skills/<name>/SKILL.md`` from its
    # agent directory (PI_CODING_AGENT_DIR, default ~/.pi/agent), so a
    # configured profile is rendered there before every turn, as for Codex.
    harness_profile = True
    # Pi appends each session to a JSONL file in --session-dir as it goes.
    native_trace_export = True
    native_checkpoint_export = True
    #: How this engine's archived session trace is read as activity
    #: (:mod:`multivac_rsi.activity.native`). A reference, so the runner imports no reader.
    native_activity = "multivac_rsi.activity.native:pi"

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        super().start(workdir=workdir, config=config)
        assert self._surface is not None
        seed_platform_skills(self._surface)
        gate = config.get("agent_gate") if config else None
        if gate:
            os.environ.setdefault("RSI_AGENT_GATE", str(gate))
        # Ensure HOME is writable for ~/.pi/agent/models.json (prefer workdir).
        home = Path(workdir) / ".home"
        home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HOME", str(home))
        from multivac_rsi.runner.native_checkpoint import is_safe_session_uuid
        binding = config.get("native_session_restore") if isinstance(config, Mapping) else None
        if isinstance(binding, Mapping):
            cand = binding.get("session_uuid") or binding.get("native_session_id")
            if isinstance(cand, str) and is_safe_session_uuid(cand.strip()):
                self._pinned_session_uuid = cand.strip()
        self._install_profile()

    def _agent_dir(self) -> Path:
        """Pi's agent directory: models.json, the global AGENTS.md and skills/."""
        return self.gateway_config_path().parent

    def _write_image_settings(self) -> None:
        """Have Pi's ``read`` send an image's own bytes instead of resizing it first.

        Pi resizes every image it reads with Photon (``@silvia-odwyer/photon-node``,
        a WASM module it loads at run time, outside its bundle). The vendored
        Pi 0.85.1 carries only its ``@earendil-works`` modules, so Photon is
        missing, the resize returns nothing, and ``read`` replaces every image
        with "[Image omitted: could not be resized below the inline image size
        limit.]" -- the model never sees one (measured 2026-11-15, a 6 KB PNG).
        With ``images.autoResize`` off Pi skips Photon and sends the file as it
        is: the driver bound still refuses an image over 10 MiB and charges the
        declared per-image cost, and the provider downsizes as it always does.
        Merged into Pi's global settings so nothing else there changes.
        """
        path = self._agent_dir() / "settings.json"
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            settings = {}
        if not isinstance(settings, dict):
            settings = {}
        images = settings.get("images") if isinstance(settings.get("images"), dict) else {}
        if images.get("autoResize") is False:
            return
        settings["images"] = {**images, "autoResize": False}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    def _install_profile(self) -> None:
        """Render the harness profile as Pi's global ``AGENTS.md`` and skills, every turn."""
        if self._surface is not None:
            _render_profile(self._surface.paths.profile, self._agent_dir(), "AGENTS.md")

    _SESSION_EPOCHS_FILE = "multivac_session_epochs.json"
    _LEGACY_SESSION_EPOCHS_FILE = "session_epochs.json"
    _SESSION_PIN_FILE = "multivac_session_pin.json"

    def _session_dir(self, workdir: Path | None = None) -> Path:
        """Where Pi keeps this Agent's sessions: one directory per Agent workdir."""
        wd = Path(workdir) if workdir is not None else Path(self._workdir)
        return wd / ".rsi" / "pi-sessions"

    def _pin_path(self, workdir: Path | None = None) -> Path:
        folder = self._session_dir(workdir)
        if folder.parent.is_symlink() or folder.is_symlink():
            raise ValueError("pi session directory must not be a symlink")
        path = folder / self._SESSION_PIN_FILE
        if path.is_symlink():
            raise ValueError("pi session pin file must not be a symlink")
        return path

    def _read_session_pin(self, session_id: str | None = None, *, workdir: Path | None = None) -> str | None:
        if workdir is None and self._workdir is None:
            return None
        try:
            pin_path = self._pin_path(workdir)
        except ValueError:
            return None
        if not pin_path.is_file():
            return None
        try:
            data = json.loads(pin_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        from multivac_rsi.runner.native_checkpoint import is_safe_session_uuid
        if isinstance(data, dict):
            pinned_sid = data.get("session_id")
            if session_id and pinned_sid and pinned_sid != session_id:
                return None
            uid = data.get("session_uuid")
            if isinstance(uid, str) and is_safe_session_uuid(uid.strip()):
                return uid.strip()
        return None

    def _write_session_pin(
        self,
        session_uuid: str,
        *,
        session_id: str | None = None,
        workdir: Path | None = None,
    ) -> Path:
        from multivac_rsi.runner.native_checkpoint import is_safe_session_uuid
        if not is_safe_session_uuid(session_uuid):
            raise ValueError(f"invalid pi session_uuid: {session_uuid!r}")
        pin_path = self._pin_path(workdir)
        pin_path.parent.mkdir(parents=True, exist_ok=True)
        staging = pin_path.with_name(f".{pin_path.name}.tmp.{os.getpid()}")
        if staging.is_symlink():
            raise ValueError("pi session pin staging path must not be a symlink")
        payload = {"session_uuid": session_uuid}
        if session_id:
            payload["session_id"] = session_id
        with staging.open("w", encoding="utf-8") as output:
            os.chmod(staging, 0o600)
            json.dump(payload, output, sort_keys=True)
            output.write("\n")
        os.replace(staging, pin_path)
        os.chmod(pin_path, 0o600)
        return pin_path

    def _epochs_path(self) -> Path:
        folder = self._session_dir()
        if folder.parent.is_symlink() or folder.is_symlink():
            raise ValueError("pi session directory must not be a symlink")
        path = folder / self._SESSION_EPOCHS_FILE
        if path.is_symlink():
            raise ValueError("pi session epochs file must not be a symlink")
        return path

    def _read_session_epochs(self) -> dict[str, int]:
        if self._workdir is None:
            return {}
        return _read_session_epochs_file(self._epochs_path(), label="pi")

    def _write_session_epochs(self, epochs: Mapping[str, int]) -> None:
        _write_session_epochs_file(self._epochs_path(), epochs, label="pi")

    def _session_files(self, session_uuid: str) -> list[Path]:
        if self._workdir is None:
            return []
        folder = self._session_dir()
        if not folder.is_dir():
            return []
        return sorted(folder.glob(f"*{session_uuid}.jsonl"))

    @staticmethod
    def _session_uuid_for_epoch(session_id: str | None, epoch: int, *, turn: int | None = None) -> str:
        import uuid
        if type(epoch) is not int or epoch < 0:
            raise ValueError("session epoch must be a non-negative integer")
        key = session_id or "default"
        base = f"multivac-rsi-pi:{key}" if epoch == 0 else f"multivac-rsi-pi:{key}:r{epoch}"
        name = base if turn is None else f"{base}:turn-{turn}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, name))

    def _current_epoch(self, session_id: str | None) -> int:
        key = session_id or "default"
        memory_epochs = getattr(self, "_session_epochs", None)
        if not isinstance(memory_epochs, dict):
            memory_epochs = {}
            self._session_epochs = memory_epochs
        epoch = max(memory_epochs.get(key, 0), self._read_session_epochs().get(key, 0))
        if self._workdir is not None:
            while self._session_files(self._session_uuid_for_epoch(session_id, epoch + 1)):
                epoch += 1
        memory_epochs[key] = epoch
        return epoch

    def prepare_fresh_session(self, session_id: str | None = None) -> None:
        """Advance and persist the Pi session epoch so turn 0 starts a fresh native session."""
        self._pinned_session_uuid = None
        if self._workdir is not None:
            try:
                pin_path = self._pin_path(self._workdir)
                if pin_path.is_file():
                    pin_path.unlink()
            except (OSError, ValueError):
                pass
        key = session_id or "default"
        new_epoch = self._current_epoch(session_id) + 1
        epochs = self._read_session_epochs()
        memory_epochs = getattr(self, "_session_epochs", None)
        if isinstance(memory_epochs, dict):
            for existing_key, existing_epoch in memory_epochs.items():
                epochs[existing_key] = max(epochs.get(existing_key, 0), existing_epoch)
        else:
            self._session_epochs = {}
        epochs[key] = new_epoch
        self._write_session_epochs(epochs)
        self._session_epochs[key] = new_epoch

    def trace_sources(self, session_id: str) -> tuple:
        """Pi's session files: one session directory per Agent workdir, as Codex's CODEX_HOME."""
        from multivac_rsi.runner.trace_evidence import TraceSource
        if self._workdir is None:
            return ()
        folder = self._session_dir()
        used_labels: set[str] = set()
        return tuple(
            TraceSource(folder, path.name, _dedup_trace_label(f"native/pi-{path.name}", used_labels))
            for path in sorted(folder.glob("*.jsonl"))
        )

    def checkpoint_sources(self, session_id: str) -> tuple:
        """Pi native checkpoint sources: active epoch JSONL first, plus other session JSONLs & epoch state."""
        from multivac_rsi.runner.trace_evidence import TraceEvidenceError, TraceSource

        if self._workdir is None:
            return ()
        folder = self._session_dir()
        if Path(self._workdir).is_symlink() or folder.parent.is_symlink() or folder.is_symlink():
            raise TraceEvidenceError("pi session directory cannot be a symlink")
        if not folder.is_dir():
            return ()
        all_jsonl: list[Path] = []
        for path in sorted(folder.glob("*.jsonl")):
            if path.is_symlink():
                raise TraceEvidenceError("pi session file cannot be a symlink")
            if path.is_file():
                all_jsonl.append(path)
        if not all_jsonl:
            return ()

        active_uuid = self._session_uuid(session_id)
        active_matches = [p for p in all_jsonl if active_uuid in p.name]
        if active_matches:
            active_matches.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
            primary = active_matches[0]
        else:
            all_sorted = sorted(all_jsonl, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
            primary = all_sorted[0]

        ordered_paths = [primary] + [p for p in all_jsonl if p != primary]
        sources: list[TraceSource] = []
        used_labels: set[str] = set()
        for path in ordered_paths:
            label = _dedup_trace_label(f"native/pi-{path.name}", used_labels)
            sources.append(TraceSource(folder, path.name, label, format="jsonl", kind="native_jsonl"))

        for epochs_name in (self._SESSION_EPOCHS_FILE, self._LEGACY_SESSION_EPOCHS_FILE):
            ep_path = folder / epochs_name
            if ep_path.is_symlink():
                raise TraceEvidenceError("pi session epochs file cannot be a symlink")
            if ep_path.is_file():
                sources.append(
                    TraceSource(folder, ep_path.name, f"meta/{ep_path.name}", format="json", kind="metadata")
                )
        return tuple(sources)

    def checkpoint_metadata(self, session_id: str) -> dict:
        if self._workdir is None:
            return {}
        active_uuid = self._session_uuid(session_id)
        epoch = self._current_epoch(session_id)
        meta: dict[str, object] = {
            "epoch": epoch,
            "cwd": str(self._workdir),
        }
        if self._session_files(active_uuid):
            meta["session_uuid"] = active_uuid
            meta["native_session_id"] = active_uuid
        return meta

    def restore_checkpoint(
        self,
        archive_path: Path,
        workdir: Path,
        session_id: str,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        secrets=(),
        env: Mapping[str, str] | None = None,
        overwrite: bool = False,
    ) -> dict:
        import hashlib
        from pathlib import PurePosixPath
        import tarfile
        from multivac_rsi.runner.native_checkpoint import (
            TraceEvidenceError,
            _safe_read_tar_member,
            _write_restored_file,
            is_safe_session_uuid,
            validate_native_checkpoint,
        )

        archive_path = Path(archive_path)
        workdir = Path(workdir)
        if workdir.is_symlink():
            raise TraceEvidenceError("pi workdir cannot be a symlink")
        verified = validate_native_checkpoint(
            archive_path,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            engine="pi",
        )
        rsi_dir = workdir / ".rsi"
        pi_dir = self._session_dir(workdir)
        if rsi_dir.is_symlink() or pi_dir.is_symlink():
            raise TraceEvidenceError("pi session directory cannot be a symlink")

        meta = verified.get("metadata") if isinstance(verified.get("metadata"), dict) else {}
        target_uuid = str(
            meta.get("session_uuid")
            or verified.get("native_session_id")
            or self._session_uuid_for_epoch(session_id, 0)
        ).strip()
        if not is_safe_session_uuid(target_uuid):
            raise TraceEvidenceError("invalid pi session_uuid identity")
        restored_paths: list[str] = []
        primary_restored_name: str | None = None
        total_read = 0

        with tarfile.open(archive_path, "r:gz") as archive:
            for item in verified["files"]:
                member_rel = PurePosixPath(item["path"])
                member = archive.getmember(member_rel.as_posix())
                raw = _safe_read_tar_member(archive, member, max_bytes - total_read)
                total_read += len(raw)
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise TraceEvidenceError("checkpoint changed after validation")
                fname = member_rel.name
                if item.get("role") == "primary":
                    if not fname.endswith(f"{target_uuid}.jsonl"):
                        fname = f"{target_uuid}.jsonl"
                    primary_restored_name = fname
                dest = _write_restored_file(pi_dir, PurePosixPath(fname), raw, overwrite=overwrite)
                restored_paths.append(str(dest))

        # Pin active epoch / UUID so ``pi -p --session-dir ... --session-id <uuid>``
        # natively resumes this exact session even across worker restart.
        restored_epoch = meta.get("epoch")
        if (
            type(restored_epoch) is int
            and restored_epoch >= 0
            and self._session_uuid_for_epoch(session_id, restored_epoch) == target_uuid
        ):
            key = session_id or "default"
            epochs_path = pi_dir / self._SESSION_EPOCHS_FILE
            epochs = _read_session_epochs_file(epochs_path, label="pi") if epochs_path.is_file() else {}
            epochs[key] = max(epochs.get(key, 0), restored_epoch)
            _write_session_epochs_file(epochs_path, epochs, label="pi")
            memory_epochs = getattr(self, "_session_epochs", None)
            if not isinstance(memory_epochs, dict):
                memory_epochs = {}
                self._session_epochs = memory_epochs
            memory_epochs[key] = epochs[key]

        self._pinned_session_uuid = target_uuid
        self._write_session_pin(target_uuid, session_id=session_id, workdir=workdir)

        binding = {
            "engine": "pi",
            "session_id": verified["session_id"],
            "native_session_id": target_uuid,
            "session_uuid": target_uuid,
            "session_relative_path": primary_restored_name or verified["session_relative_path"],
            "session_sha256": verified["session_sha256"],
        }
        self._native_restore = dict(binding)
        return {
            "ok": True,
            "engine": "pi",
            "schema_version": verified["schema_version"],
            "session_id": verified["session_id"],
            "native_session_id": target_uuid,
            "session_uuid": target_uuid,
            "restored_paths": restored_paths,
            "binding": binding,
            "archive_sha256": verified["archive_sha256"],
        }

    def live_trace_sources(self, session_id: str) -> tuple:
        """What runner.live_stream reads while a turn runs: Pi's session files, which it appends to as it goes
        by the comment on its session directory above -- not yet observed in the middle of a turn."""
        return self.trace_sources(session_id)

    def _session_uuid(self, session_id: str | None, turn: int | None = None, *, epoch: int | None = None) -> str:
        """Pi's session id for an Agent session; per turn when continuation is off."""
        if epoch is None and turn is None:
            pinned = getattr(self, "_pinned_session_uuid", None)
            if isinstance(pinned, str) and pinned.strip():
                return pinned.strip()
            if self._workdir is not None:
                file_pin = self._read_session_pin(session_id)
                if file_pin:
                    self._pinned_session_uuid = file_pin
                    return file_pin
        target_epoch = self._current_epoch(session_id) if epoch is None else epoch
        return self._session_uuid_for_epoch(session_id, target_epoch, turn=turn)

    def _engine_env(self) -> dict[str, str]:
        env = super()._engine_env()
        assert self._surface is not None
        env.setdefault("PI_SKILLS_DIR", str(self._surface.paths.skills))
        # The directory the profile and the gateway document were written to,
        # named rather than left to Pi's own HOME lookup.
        env["PI_CODING_AGENT_DIR"] = str(self._agent_dir())
        # libatomic for vendored Node/Pi when extracted to host cache.
        lib = os.environ.get("RSI_HARNESS_LIB") or "/tmp/rsi-harness-bin/lib"
        if Path(lib).is_dir():
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib}:{prev}" if prev else lib
        return env

    def _pi_base_url(self) -> str:
        return self.driver_setting("base_url")

    def _pi_model(self) -> str:
        return self.driver_setting("model")

    def _pi_provider(self) -> str:
        return self.driver_setting("provider")

    def gateway_config_path(self) -> Path:
        home = Path(os.environ.get("HOME") or str(self._workdir))
        return home / ".pi" / "agent" / "models.json"

    def gateway_document(self, **context: object):
        """``$HOME/.pi/agent/models.json`` for OpenAI-compatible gateways."""
        from multivac_rsi.runner.provider_config import Computed, CredentialRef, Setting, document

        settings = self.gateway()
        responses = settings["api_protocol"] == "responses"
        body = {
            "providers": {
                Setting("provider"): {
                    "baseUrl": Setting("base_url"),
                    "api": "openai-responses" if responses else "openai-completions",
                    "apiKey": CredentialRef("dollar"),
                    # Pi names the output-allowance field itself, and its default is
                    # ``max_completion_tokens``.  A metered driver admits exactly the
                    # field the run configured, so the default made every request a
                    # refusal: "an explicit unique output allowance is required",
                    # which the client saw only as driver_request_or_usage_invalid.
                    # The DSH provider patch already derives this key the same way.
                    "compat": {"supportsDeveloperRole": False,
                               **({"supportsMaxOutputTokens": True} if responses else
                                  {"maxTokensField": Setting("output_limit_parameter"),
                                   "supportsReasoningEffort": False})},
                    "models": [
                        {
                            "id": Setting("model"),
                            "name": Setting("model"),
                            "reasoning": False,
                            # Pi's ``read`` returns an image only to a model
                            # declared to take one; the driver declares it.
                            "input": ["text", "image"] if self.image_input_enabled() else ["text"],
                            "contextWindow": 1_000_000,
                            "maxTokens": Computed(
                                lambda values: resolve_max_tokens(model=values["model"],
                                                                  harness=self.engine_id)),
                            "cost": {
                                "input": 0,
                                "output": 0,
                                "cacheRead": 0,
                                "cacheWrite": 0,
                            },
                        }
                    ],
                }
            }
        }
        return document("json", body, settings,
                        credential_variable=self.driver_settings["api_key"][0])

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        assert self._workdir is not None
        self._install_profile()
        # One Pi session per Agent session, by default, as for Codex and Claude
        # Code: ``--session-id`` names it exactly and creates it when missing,
        # so the second turn -- and a restarted runner -- continues the first
        # turn's conversation instead of starting a model that never saw the
        # task. Measured on pi 0.85.1: the second turn's request carries the
        # first turn's messages. RSI_PI_RESUME=0 gives each turn its own.
        from multivac_rsi.runner.native_checkpoint import is_safe_session_uuid
        turns = int(getattr(self, "_pi_turn_count", 0) or 0)
        native = self._session_uuid(session_id, None if pi_resume_enabled() else turns)
        if not is_safe_session_uuid(native):
            return HarnessTurnResult(messages=(), status="error", error="invalid pi session_uuid")
        argv = [binary, "-p", "--no-approve", "--thinking", "off",
                "--session-dir", str(self._session_dir()), "--session-id", native]
        base_url = self._pi_base_url()
        provider = self._pi_provider()
        model = self._pi_model()
        if base_url:
            try:
                self.write_gateway_config()
            except ValueError as e:
                return HarnessTurnResult(messages=(), status="error", error=str(e))
            argv.extend(["--provider", provider])
            if model:
                argv.extend(["--model", model])
        if self.image_input_enabled():
            try:
                self._write_image_settings()
            except OSError as e:
                return HarnessTurnResult(messages=(), status="error", error=f"pi image settings: {e}")
        try:
            proc = self.invoke_with_prompt(argv, prompt, argv_tail=("--", prompt))
            self._pi_turn_count = turns + 1
            turn = self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files,
            )
            # Pi was recorded as already classifying these; it did not.  Same
            # class as OpenCode: a PTY engine that sees the proxy's typed
            # refusal as output text and nothing else.
            return self.classified_proxy_failure(
                turn, getattr(proc, "stdout", ""), getattr(proc, "stderr", ""), turn.error)
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))


# Marks a skill folder rendered from the harness profile.
_PROFILE_SKILL_MARK = ".rsi-harness-profile"


def _render_profile(profile: Path, config: Path, instructions: str) -> None:
    """Render a harness profile (``AGENTS.md``, ``skills/*.md``) where a CLI reads it.

    ``AGENTS.md`` becomes ``config/<instructions>`` and each skill a user skill
    ``config/skills/<name>/SKILL.md``. A layer above may replace the profile
    between turns, so every turn renders it again; skills it no longer has are removed.
    """
    import re
    import shutil
    if not (profile / "AGENTS.md").is_file():
        return
    skills = config / "skills"
    skills.mkdir(parents=True, exist_ok=True)
    (config / instructions).write_text((profile / "AGENTS.md").read_text(encoding="utf-8"), encoding="utf-8")
    rendered = set()
    for source in sorted((profile / "skills").glob("*.md")):
        name = re.sub(r"[^a-z0-9-]+", "-", source.stem.lower()).strip("-") or "skill"
        text = source.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            summary = next((line.strip("# ").strip() for line in text.splitlines() if line.strip()), name)
            text = f"---\nname: {name}\ndescription: {json.dumps(summary)}\n---\n\n" + text
        (skills / name).mkdir(exist_ok=True)
        (skills / name / "SKILL.md").write_text(text, encoding="utf-8")
        (skills / name / _PROFILE_SKILL_MARK).touch()
        rendered.add(name)
    for folder in skills.iterdir():
        if folder.name not in rendered and (folder / _PROFILE_SKILL_MARK).is_file():
            shutil.rmtree(folder)


class ClaudeCodeHarness(CliHarnessGlue):
    """Claude Code CLI in print mode against the configured Messages driver.

    Every model alias the CLI may pick (main, background, subagents) is the
    configured driver model, because the Host proxy accepts only that model.
    One deterministic native session per Agent session id carries context
    across turns; its transcript is the native trace.
    """

    engine_id = "claude-code"
    open_source = False
    # The CLI's Read always returns an image file as an image block; whether
    # it reaches the model is the driver's declaration and the bound's.
    image_file_tool = "Read"
    # What the CLI says when --print got neither stdin nor a prompt argument.
    STDIN_PROMPT_UNSUPPORTED = "input must be provided"
    license_note = "Claude Code CLI (@anthropic-ai/claude-code, vendored native build; Anthropic commercial terms)"
    binary_candidates = ("claude",)
    install_env = "RSI_CLAUDE_CODE_HOME"
    driver_settings = {"base_url": ("RSI_AGENT_BASE_URL",), "model": ("RSI_AGENT_MODEL",),
                       "api_key": ("OPENAI_API_KEY",), "api_protocol": ("RSI_AGENT_API_PROTOCOL",)}
    # The CLI speaks one protocol to one endpoint, where a gateway engine's
    # unset protocol is chat completions; declared, not a third `.get` default.
    driver_defaults = {"api_protocol": "messages"}
    driver_required = ("base_url", "model")
    #: Every model alias the CLI may pick -- main, background, subagents -- is
    #: the one configured driver model, because the Host proxy accepts only
    #: that model. A list, so a new alias is a name here and not a code path.
    model_aliases = ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL",
                     "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                     "ANTHROPIC_DEFAULT_OPUS_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL")
    prompt_delivery = "stdin"
    native_trace_export = True
    native_checkpoint_export = True
    #: How this engine's archived session trace is read as activity
    #: (:mod:`multivac_rsi.activity.native`). A reference, so the runner imports no reader.
    native_activity = "multivac_rsi.activity.native:claude_code"
    driver_proxy_routed = True
    harness_profile = True
    # The CLI reads a rendered profile and its own skills directory, not the
    # surface, so the packaged platform skills were never seeded for it.
    platform_skills = False

    _SESSION_EPOCHS_FILE = "multivac_session_epochs.json"

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        raw_restore = config.get("native_session_restore") if config else None
        if raw_restore is not None:
            if not isinstance(raw_restore, Mapping):
                raise ValueError("native session restoration must be a checkpoint binding")
            self._native_restore = dict(raw_restore)
            pinned = raw_restore.get("session_uuid") or raw_restore.get("native_session_id")
            self._pinned_session_uuid = str(pinned).strip() if isinstance(pinned, str) and pinned.strip() else None
        else:
            self._native_restore = None
            self._pinned_session_uuid = None
        super().start(workdir=workdir, config=config)
        assert self._surface is not None
        self._session_epochs: dict[str, int] = {}
        seed_platform_skills(self._surface)
        gate = config.get("agent_gate") if config else None
        if gate:
            os.environ.setdefault("RSI_AGENT_GATE", str(gate))
        self._write_settings()
        self._install_profile()

    def _install_profile(self) -> None:
        """Render the harness profile (``AGENTS.md``, ``skills/*.md``) where the CLI reads it.

        ``AGENTS.md`` becomes the user ``CLAUDE.md`` and each skill a user skill.
        A layer above may replace the profile between turns, so every turn
        renders it again; skills it no longer has are removed.
        """
        assert self._surface is not None
        _render_profile(self._surface.paths.profile, self._config_dir(), "CLAUDE.md")

    def _config_dir(self) -> Path:
        assert self._workdir is not None
        return self._workdir / ".home" / ".claude"

    def _write_settings(self) -> None:
        """This CLI's settings file, from ``RSI_HARNESS_SETTINGS``, when configured.

        The name is harness-generic on purpose. A run configuration should not
        have to name an engine in an environment key: it declares
        ``agent.harness`` once and the adapter for that engine is what knows
        where its settings live and in what format. An engine-specific key
        would be a second place the configuration has to agree with the engine,
        and the only thing it would buy is the ability to set settings for an
        engine the run is not using.
        """
        raw = os.environ.get("RSI_HARNESS_SETTINGS")
        if not raw:
            return
        try:
            settings = json.loads(raw)
        except ValueError as error:
            # A malformed value is a configuration mistake, and a bare
            # JSONDecodeError from here reads as an engine defect:
            # ac001-val-ai4ai-single-20261105b died this way and the
            # traceback named json/decoder.py, not the setting.
            raise ValueError("RSI_HARNESS_SETTINGS is not valid JSON: %s" % error) from error
        if not isinstance(settings, dict):
            raise ValueError("RSI_HARNESS_SETTINGS must be a JSON object")
        self._config_dir().mkdir(parents=True, exist_ok=True)
        (self._config_dir() / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    def _epochs_path(self) -> Path:
        cfg = self._config_dir()
        if cfg.parent.is_symlink() or cfg.is_symlink():
            raise ValueError("claude-code config directory must not be a symlink")
        path = cfg / self._SESSION_EPOCHS_FILE
        if path.is_symlink():
            raise ValueError("claude-code session epochs file must not be a symlink")
        return path

    def _read_session_epochs(self) -> dict[str, int]:
        if self._workdir is None:
            return {}
        return _read_session_epochs_file(self._epochs_path(), label="claude-code")

    def _write_session_epochs(self, epochs: Mapping[str, int]) -> None:
        _write_session_epochs_file(self._epochs_path(), epochs, label="claude-code")

    @staticmethod
    def _session_uuid_for_epoch(session_id: str | None, epoch: int) -> str:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("session epoch must be a non-negative integer")
        key = session_id or "default"
        name = f"multivac-rsi-claude-code:{key}" if epoch == 0 else f"multivac-rsi-claude-code:{key}:r{epoch}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, name))

    def _current_epoch(self, session_id: str | None) -> int:
        key = session_id or "default"
        memory_epochs = getattr(self, "_session_epochs", None)
        if not isinstance(memory_epochs, dict):
            memory_epochs = {}
            self._session_epochs = memory_epochs
        epoch = max(memory_epochs.get(key, 0), self._read_session_epochs().get(key, 0))
        if self._workdir is not None:
            while self._transcripts(self._session_uuid_for_epoch(session_id, epoch + 1)):
                epoch += 1
        memory_epochs[key] = epoch
        return epoch

    def _session_uuid(self, session_id: str | None, *, epoch: int | None = None) -> str:
        if epoch is None:
            pinned = getattr(self, "_pinned_session_uuid", None)
            if isinstance(pinned, str) and pinned.strip():
                return pinned.strip()
        target_epoch = self._current_epoch(session_id) if epoch is None else epoch
        return self._session_uuid_for_epoch(session_id, target_epoch)

    def reset_session_for_refusal(self, session_id: str | None = None) -> int:
        """Advance and persist the session epoch so the next turn starts a fresh native session."""
        self._pinned_session_uuid = None
        key = session_id or "default"
        new_epoch = self._current_epoch(session_id) + 1
        epochs = self._read_session_epochs()
        memory_epochs = getattr(self, "_session_epochs", None)
        if isinstance(memory_epochs, dict):
            for existing_key, existing_epoch in memory_epochs.items():
                epochs[existing_key] = max(epochs.get(existing_key, 0), existing_epoch)
        else:
            self._session_epochs = {}
        epochs[key] = new_epoch
        self._write_session_epochs(epochs)
        self._session_epochs[key] = new_epoch
        return new_epoch

    def prepare_fresh_session(self, session_id: str | None = None) -> None:
        """Advance to a fresh Claude session epoch while keeping prior transcripts."""
        self.reset_session_for_refusal(session_id)

    def _transcripts(self, session_uuid: str) -> list[Path]:
        return sorted((self._config_dir() / "projects").glob(f"*/{session_uuid}.jsonl"))

    def _records(self, session_uuid: str) -> list[str]:
        return [line for path in self._transcripts(session_uuid)
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]

    def _refused(self, session_uuid: str, seen: int) -> bool:
        """Whether any transcript record written this turn indicates a provider refusal or latch."""
        for line in self._records(session_uuid)[seen:]:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            if record.get("type") == "atis-latch":
                return True
            if record.get("type") == "assistant":
                message = record.get("message")
                if isinstance(message, dict) and message.get("stop_reason") == "refusal":
                    return True
        return False

    def trace_sources(self, session_id: str) -> tuple:
        from multivac_rsi.runner.trace_evidence import TraceSource
        if self._workdir is None:
            return ()
        root = self._config_dir()
        sources = []
        used_labels: set[str] = set()
        for epoch in range(self._current_epoch(session_id) + 1):
            for idx, path in enumerate(self._transcripts(self._session_uuid(session_id, epoch=epoch))):
                if epoch == 0:
                    label = "native/session.jsonl" if idx == 0 else f"native/session-p{idx}.jsonl"
                else:
                    label = f"native/session-r{epoch}.jsonl" if idx == 0 else f"native/session-r{epoch}-p{idx}.jsonl"
                label = _dedup_trace_label(label, used_labels)
                sources.append(TraceSource(root, path.relative_to(root).as_posix(), label))
        return tuple(sources)

    @staticmethod
    def _encode_project_dir(workdir: Path) -> str:
        resolved = str(Path(workdir).resolve())
        return re.sub(r"[^A-Za-z0-9-]", "-", resolved)

    def checkpoint_sources(self, session_id: str) -> tuple:
        from multivac_rsi.runner.trace_evidence import TraceSource
        if self._workdir is None:
            return ()
        root = self._config_dir()
        active_uuid = self._session_uuid(session_id)
        transcripts = self._transcripts(active_uuid)
        if not transcripts:
            return ()
        sources = []
        used_labels: set[str] = set()
        for idx, path in enumerate(transcripts):
            label = "native/session.jsonl" if idx == 0 else f"native/session-p{idx}.jsonl"
            label = _dedup_trace_label(label, used_labels)
            sources.append(TraceSource(root, path.relative_to(root).as_posix(), label, format="jsonl"))
        return tuple(sources)

    def restore_checkpoint(
        self,
        archive_path: Path,
        workdir: Path,
        session_id: str,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        secrets=(),
        env: Mapping[str, str] | None = None,
        overwrite: bool = False,
    ) -> dict:
        import hashlib
        from pathlib import PurePosixPath
        import tarfile
        from multivac_rsi.runner.native_checkpoint import (
            TraceEvidenceError,
            _write_restored_file,
            validate_native_checkpoint,
        )

        archive_path = Path(archive_path)
        workdir = Path(workdir)
        verified = validate_native_checkpoint(
            archive_path,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            engine="claude-code",
        )
        config_dir = (
            Path(str(env["CLAUDE_CONFIG_DIR"]))
            if (env and env.get("CLAUDE_CONFIG_DIR"))
            else (workdir / ".home" / ".claude")
        )
        meta = verified.get("metadata") if isinstance(verified.get("metadata"), dict) else {}
        target_uuid = str(
            meta.get("session_uuid")
            or verified.get("native_session_id")
            or self._session_uuid_for_epoch(session_id, 0)
        )
        project_slug = self._encode_project_dir(workdir)
        primary_rel = PurePosixPath("projects") / project_slug / f"{target_uuid}.jsonl"
        restored_paths: list[str] = []
        with tarfile.open(archive_path, "r:gz") as archive:
            for item in verified["files"]:
                member_rel = PurePosixPath(item["path"])
                raw = archive.extractfile(member_rel.as_posix()).read()
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise TraceEvidenceError("checkpoint changed after validation")
                dest_rel = primary_rel if item.get("role") == "primary" else member_rel
                dest = _write_restored_file(config_dir, dest_rel, raw, overwrite=overwrite)
                restored_paths.append(str(dest))
        binding = {
            "engine": "claude-code",
            "session_id": verified["session_id"],
            "native_session_id": target_uuid,
            "session_uuid": target_uuid,
            "session_relative_path": primary_rel.as_posix(),
            "session_sha256": verified["session_sha256"],
        }
        self._native_restore = dict(binding)
        self._pinned_session_uuid = target_uuid
        return {
            "ok": True,
            "engine": "claude-code",
            "schema_version": verified["schema_version"],
            "session_id": verified["session_id"],
            "native_session_id": target_uuid,
            "session_uuid": target_uuid,
            "restored_paths": restored_paths,
            "binding": binding,
            "archive_sha256": verified["archive_sha256"],
        }

    def _engine_env(self) -> dict[str, str]:
        env = super()._engine_env()
        # The gateway through the shared declaration: one missing model is one
        # error, with the same wording, whichever harness a run selected.
        settings = self.gateway()
        model = settings["model"]
        base = settings["base_url"].rstrip("/")
        if settings["api_protocol"] != "messages":
            raise ValueError("claude-code needs a driver with api_protocol=messages")
        home = self._config_dir().parent
        home.mkdir(parents=True, exist_ok=True)
        env.pop("ANTHROPIC_API_KEY", None)
        env.update({
            "HOME": str(home), "CLAUDE_CONFIG_DIR": str(self._config_dir()),
            "ANTHROPIC_BASE_URL": base[:-3] if base.endswith("/v1") else base,
            "ANTHROPIC_AUTH_TOKEN": settings["api_key"],
            **{alias: model for alias in self.model_aliases},
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(resolve_max_tokens(model=model,
                                                                    harness=self.engine_id)),
            "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            # The worker is the sandbox; print mode cannot answer permission prompts.
            "IS_SANDBOX": "1",
        })
        return env

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        import subprocess
        self._install_profile()
        session = self._session_uuid(session_id)
        resume = bool(self._transcripts(session))
        seen = len(self._records(session))
        argv = [binary, "-p", "--output-format", "json", "--dangerously-skip-permissions",
                "--resume" if resume else "--session-id", session]
        try:
            # A build that only takes the prompt as an argument still gets a turn
            # that runs; that beats keeping it out of the command line.
            proc = self.invoke_with_prompt(
                argv, prompt, argv_tail=("--", prompt),
                unsupported_marker=self.STDIN_PROMPT_UNSUPPORTED)
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))
        reply = None
        parsed_result = None
        try:
            result = json.loads((proc.stdout or "").strip().splitlines()[-1])
            if isinstance(result, dict):
                parsed_result = result
                reply = str(result.get("result") or "")
                if result.get("is_error") and proc.returncode == 0:
                    proc = subprocess.CompletedProcess(proc.args, 1, proc.stdout, proc.stderr or reply)
        except (ValueError, IndexError):
            pass
        turn = self._result_from_process(prompt, proc, binary=binary, surface_files=surface_files, reply=reply)
        if turn.status != "ok":
            from dataclasses import replace
            from multivac_rsi.runner.driver_errors import proxy_error_kind_from_text
            kind = proxy_error_kind_from_text(f"{reply or ''} {turn.error or ''}",
                                              self._engine_env().get("RSI_DRIVER_PROXY_SCOPE_ID"))
            # The CLI exits 1 on a refusal; its transcript or result JSON keeps the stop reason.
            from multivac_rsi.runner.driver_errors import is_session_latch_refusal_text
            if self._refused(session, seen) or (
                isinstance(parsed_result, dict) and parsed_result.get("stop_reason") == "refusal"
            ) or (
                kind is None and is_session_latch_refusal_text(parsed_result, reply, turn.error)
            ):
                kind = "provider_refusal"
            if kind is not None:
                turn = replace(turn, error_kind=kind)
        return turn


# The five classes above are named in ``multivac_rsi.harness_engine.BUILTIN_ENGINES``
# -- the platform's one declaration of which engines it ships, in code so that
# it travels inside ``src/multivac_rsi/`` and therefore reaches a source-tree
# controller and a protected-runtime worker alike -- and read back through
# :mod:`multivac_rsi.harness_engine`.  ``ENGINE_CLASSES`` and ``KNOWN_ENGINES``
# stay the names this module has always exported, but they are now views on
# that registry rather than a second and a third table that an added engine
# had to be written into by hand.  Resolved on use, so importing this module
# still reads no distribution metadata and imports no entry point.
def __getattr__(name):
    from multivac_rsi.harness_engine import harness_engine_classes, harness_engine_names

    if name == "ENGINE_CLASSES":
        return harness_engine_classes()
    if name == "KNOWN_ENGINES":
        return harness_engine_names()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def routes_driver_proxy(engine_id: str) -> bool:
    """Whether the named harness sends all model traffic through the configured driver."""
    from multivac_rsi.harness_engine import harness_engine_classes

    return bool(getattr(harness_engine_classes().get(engine_id), "driver_proxy_routed", False))


__all__ = [
    "DshHarness",
    "CodexHarness",
    "OpenCodeHarness",
    "PiHarness",
    "ClaudeCodeHarness",
    "KNOWN_ENGINES",
    "ENGINE_CLASSES",
]
