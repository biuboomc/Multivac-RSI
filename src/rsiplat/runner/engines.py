"""Open-source harness engines registered for RSI_HARNESS selection.

Each class is platform glue: map AgentHarness.run_turn onto that project's
documented non-interactive CLI / SDK. Agents iterate the workspace surface,
not these classes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Sequence

from rsiplat.runner.cli_glue import CliHarnessGlue
from rsiplat.runner.skills import seed_platform_skills
from rsiplat.runner.harness import HarnessCapabilities, HarnessMessage, HarnessTurnResult
from rsiplat.runner.stub import StubHarness


DEFAULT_MAX_TOKENS = 65_536
# Gemini generateContent: maxOutputTokens in [1, 65537).
_GEMINI_MAX_OUTPUT_TOKENS = 65_536


def resolve_max_tokens(*, model: str | None = None) -> int:
    """Unified reply max tokens: ``RSI_MAX_TOKENS`` (default 64k).

    Per-harness overrides: ``DSH_MAX_TOKENS``, ``RSI_PI_MAX_TOKENS``.
    Gemini models are clamped to 65536 (API exclusive upper bound 65537).
    """
    raw = (
        os.environ.get("DSH_MAX_TOKENS")
        or os.environ.get("RSI_PI_MAX_TOKENS")
        or os.environ.get("RSI_MAX_TOKENS")
        or ""
    ).strip()
    try:
        n = int(raw) if raw else DEFAULT_MAX_TOKENS
    except ValueError:
        n = DEFAULT_MAX_TOKENS
    if n < 1:
        n = DEFAULT_MAX_TOKENS
    mid = (
        model
        or os.environ.get("DSH_MODEL")
        or os.environ.get("RSI_PI_MODEL")
        or os.environ.get("RSI_CODEX_MODEL")
        or os.environ.get("RSI_OPENCODE_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or ""
    ).strip().lower()
    if "gemini" in mid and n >= 65_537:
        return _GEMINI_MAX_OUTPUT_TOKENS
    return n



def _dsh_sdk_available() -> bool:
    try:
        import deepseek_harness  # noqa: F401
        return True
    except ImportError:
        return False


def _toml_string(value: str) -> str:
    """Quote a value for Codex ``-c key=...`` TOML overrides."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class DshHarness(CliHarnessGlue):
    """DeepSeek Harness via Python SDK (preferred) or `dsh` on PATH."""

    engine_id = "dsh"
    license_note = "DeepSeek Harness — MIT (deepseek-harness-sdk / dsh)"
    binary_candidates = ("dsh",)
    install_env = "RSI_DSH_HOME"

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
        )

    def resolve_binary(self) -> str | None:
        if _dsh_sdk_available():
            return "deepseek_harness.sdk"
        return super().resolve_binary()

    def run_turn(self, prompt: str, *, session_id: str | None = None):
        # Validate provider even when the SDK/binary is absent (cli_glue would
        # otherwise return a surface-ready ok diagnostic and hide the misconfig).
        provider = (os.environ.get("DSH_PROVIDER") or "").strip()
        if provider.lower() == "openai":
            return HarnessTurnResult(
                messages=(),
                status="error",
                error=(
                    "DSH_PROVIDER=openai is not registered; use deepseek-official "
                    "(default) with DSH_BASE_URL/DEEPSEEK_BASE_URL or OPENAI_BASE_URL "
                    "pointing at an OpenAI-compatible gateway (e.g. NewAPI), plus "
                    "DSH_API_KEY/DEEPSEEK_API_KEY/OPENAI_API_KEY. Cap tokens with "
                    "DSH_MAX_TOKENS (Gemini max is <65537)."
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
        provider = (os.environ.get("DSH_PROVIDER") or "").strip()
        if provider.lower() == "openai":
            return HarnessTurnResult(
                messages=(),
                status="error",
                error=(
                    "DSH_PROVIDER=openai is not registered; use deepseek-official "
                    "(default) with DSH_BASE_URL/DEEPSEEK_BASE_URL or OPENAI_BASE_URL "
                    "pointing at an OpenAI-compatible gateway (e.g. NewAPI), plus "
                    "DSH_API_KEY/DEEPSEEK_API_KEY/OPENAI_API_KEY. Cap tokens with "
                    "DSH_MAX_TOKENS (Gemini max is <65537)."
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
            proc = self.invoke([binary, "--version"], timeout_s=30)
            return self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files,
            )

        kwargs: dict[str, object] = {
            "cwd": str(self._workdir),
            "dsh_home": str(self._surface.paths.profile),
        }
        if os.environ.get("DSH_MODEL"):
            kwargs["model"] = os.environ["DSH_MODEL"]
        if provider:
            kwargs["provider"] = provider
        base_url = (
            os.environ.get("DSH_BASE_URL")
            or os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()
        if base_url:
            kwargs["base_url"] = base_url
        api_key = (
            os.environ.get("DSH_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if api_key:
            kwargs["api_key"] = api_key
        # Unified reply budget (default RSI_MAX_TOKENS=64k; Gemini clamped).
        kwargs["max_tokens"] = resolve_max_tokens(
            model=str(kwargs.get("model") or "") or None,
        )
        try:
            with DeepSeekHarness(**kwargs) as harness:  # type: ignore[arg-type]
                result = harness.run(prompt, session_id=session_id)
            text = getattr(result, "final_response", None) or ""
            finish = getattr(result, "finish_reason", None)
            if not text:
                text = f"[dsh] finish_reason={finish!r} (empty final_response)"
            status = "ok"
            err = None
            if finish and str(finish).lower() in {"error", "failed", "aborted"}:
                status = "error"
                err = text
            return HarnessTurnResult(
                messages=(
                    HarnessMessage(role="user", content=prompt),
                    HarnessMessage(
                        role="assistant",
                        content=text,
                        meta={
                            "surface_files": list(surface_files),
                            "binary": "sdk",
                            "finish_reason": finish,
                        },
                    ),
                ),
                status=status,
                error=err,
            )
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))


class CodexHarness(CliHarnessGlue):
    engine_id = "codex"
    license_note = "OpenAI Codex CLI — Apache-2.0 (@openai/codex)"
    binary_candidates = ("codex",)
    install_env = "RSI_CODEX_HOME"

    def _codex_model(self) -> str:
        return (
            os.environ.get("RSI_CODEX_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        ).strip()

    def _codex_base_url(self) -> str:
        return (
            os.environ.get("RSI_CODEX_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()

    def _codex_provider(self) -> str:
        return (os.environ.get("RSI_CODEX_PROVIDER") or "newapi").strip() or "newapi"

    def _codex_home(self) -> Path:
        assert self._workdir is not None
        return Path(self._workdir) / ".codex"

    def _write_codex_provider_config(self, *, base_url: str) -> Path:
        """Write CODEX_HOME/config.toml with a custom model_providers entry.

        Proven on control-host: NewAPI works with model_providers + env_key + wire_api
        responses. Built-in openai_base_url + ChatGPT login path returns 401.
        """
        home = self._codex_home()
        home.mkdir(parents=True, exist_ok=True)
        model = self._codex_model()
        provider = self._codex_provider()
        display = "NewAPI" if provider.lower() == "newapi" else provider
        lines: list[str] = []
        if model:
            lines.append(f"model = {_toml_string(model)}")
        lines.append(f"model_provider = {_toml_string(provider)}")
        lines.append("")
        lines.append(f"[model_providers.{provider}]")
        lines.append(f"name = {_toml_string(display)}")
        lines.append(f"base_url = {_toml_string(base_url)}")
        lines.append('env_key = "OPENAI_API_KEY"')
        lines.append('wire_api = "responses"')
        lines.append("")
        cfg = home / "config.toml"
        cfg.write_text("\n".join(lines), encoding="utf-8")
        return home

    def _engine_env(self) -> dict[str, str]:
        env = super()._engine_env()
        if self._codex_base_url() and self._workdir is not None:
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
        out = Path(self._workdir) / ".rsi-last-message.txt"
        base_url = self._codex_base_url()
        model = self._codex_model()
        argv = [
            binary, "-a", "never", "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox", "workspace-write",
        ]
        if base_url:
            # Custom provider config must be loaded — never --ignore-user-config.
            self._write_codex_provider_config(base_url=base_url)
        else:
            # No proxy URL: keep prior isolation from the host user config.
            argv.append("--ignore-user-config")
        argv.extend([
            "-C", str(self._workdir),
            "-o", str(out),
        ])
        if not base_url and model:
            argv.extend(["-c", f"model={_toml_string(model)}"])
        argv.append(prompt)
        try:
            proc = self.invoke(argv)
            reply = out.read_text(encoding="utf-8").strip() if out.exists() else None
            return self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files, reply=reply or None,
            )
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))


class OpenCodeHarness(CliHarnessGlue):
    engine_id = "opencode"
    license_note = "OpenCode — MIT (opencode-ai / anomalyco/opencode)"
    binary_candidates = ("opencode", "opencode-ai")
    install_env = "RSI_OPENCODE_HOME"

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        super().start(workdir=workdir, config=config)
        assert self._surface is not None
        seed_platform_skills(self._surface)
        gate = config.get("agent_gate") if config else None
        if gate:
            os.environ.setdefault("RSI_AGENT_GATE", str(gate))

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        assert self._workdir is not None
        # Only resume when RSI_OPENCODE_RESUME=1; a fresh smoke/session id
        # is not an OpenCode session and would fail with "Session not found".
        argv = [binary, "run", "--auto", "--dir", str(self._workdir)]
        model = (os.environ.get("RSI_OPENCODE_MODEL") or os.environ.get("OPENAI_MODEL") or "").strip()
        if model:
            # OpenCode wants provider/model; allow bare ids via RSI_OPENCODE_PROVIDER.
            if "/" not in model:
                provider = (os.environ.get("RSI_OPENCODE_PROVIDER") or "newapi").strip()
                model = f"{provider}/{model}"
            argv.extend(["-m", model])
        if session_id and os.environ.get("RSI_OPENCODE_RESUME") == "1":
            argv.extend(["--session", session_id])
        argv.append(prompt)
        try:
            proc = self.invoke(argv)
            return self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files,
            )
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))


class PiHarness(CliHarnessGlue):
    engine_id = "pi"
    license_note = "Pi agent harness — MIT (@earendil-works/pi-coding-agent)"
    binary_candidates = ("pi",)
    install_env = "RSI_PI_HOME"

    def _engine_env(self) -> dict[str, str]:
        env = super()._engine_env()
        assert self._surface is not None
        env.setdefault("PI_SKILLS_DIR", str(self._surface.paths.skills))
        return env

    def _pi_base_url(self) -> str:
        return (
            os.environ.get("RSI_PI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()

    def _pi_model(self) -> str:
        return (
            os.environ.get("RSI_PI_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        ).strip()

    def _pi_provider(self) -> str:
        return (os.environ.get("RSI_PI_PROVIDER") or "openai").strip() or "openai"

    def _write_pi_models_json(self, *, base_url: str, provider: str, model: str) -> None:
        """Write ``$HOME/.pi/agent/models.json`` for OpenAI-compatible gateways."""
        import json

        home = Path(os.environ.get("HOME") or str(self._workdir))
        agent = home / ".pi" / "agent"
        agent.mkdir(parents=True, exist_ok=True)
        mid = model or "gemini-3.8-flash"
        cfg = {
            "providers": {
                provider: {
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": "$OPENAI_API_KEY",
                    "compat": {
                        "supportsDeveloperRole": False,
                        "supportsReasoningEffort": False,
                    },
                    "models": [
                        {
                            "id": mid,
                            "name": mid,
                            "reasoning": False,
                            "input": ["text"],
                            "contextWindow": 1_000_000,
                            "maxTokens": resolve_max_tokens(model=mid),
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
        (agent / "models.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        assert self._workdir is not None
        argv = [binary, "-p", "--no-approve", "--thinking", "off"]
        base_url = self._pi_base_url()
        provider = self._pi_provider()
        model = self._pi_model()
        if base_url:
            self._write_pi_models_json(base_url=base_url, provider=provider, model=model)
            argv.extend(["--provider", provider])
            if model:
                argv.extend(["--model", model])
        argv.extend(["--", prompt])
        try:
            proc = self.invoke(argv)
            return self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files,
            )
        except Exception as e:  # noqa: BLE001
            return HarnessTurnResult(messages=(), status="error", error=str(e))


KNOWN_ENGINES = ("stub", "dsh", "codex", "opencode", "pi")

ENGINE_CLASSES = {
    "stub": StubHarness,
    "dsh": DshHarness,
    "codex": CodexHarness,
    "opencode": OpenCodeHarness,
    "pi": PiHarness,
}

__all__ = [
    "DshHarness",
    "CodexHarness",
    "OpenCodeHarness",
    "PiHarness",
    "KNOWN_ENGINES",
    "ENGINE_CLASSES",
]
