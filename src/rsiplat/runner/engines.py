"""Open-source harness engines registered for RSI_HARNESS selection.

Each class is platform glue: map AgentHarness.run_turn onto that project's
documented non-interactive CLI / SDK. Agents iterate the workspace surface,
not these classes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from rsiplat.runner.cli_glue import CliHarnessGlue
from rsiplat.runner.harness import HarnessCapabilities, HarnessMessage, HarnessTurnResult
from rsiplat.runner.stub import StubHarness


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

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        assert self._workdir is not None and self._surface is not None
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
        if os.environ.get("DSH_PROVIDER"):
            kwargs["provider"] = os.environ["DSH_PROVIDER"]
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
        argv = [
            binary, "-a", "never", "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox", "workspace-write",
            "--ignore-user-config",
            "-C", str(self._workdir),
            "-o", str(out),
        ]
        # Mirror OpenCodeHarness: env-driven model / base URL for NewAPI-style proxies.
        model = (
            os.environ.get("RSI_CODEX_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        ).strip()
        if model:
            argv.extend(["-c", f"model={_toml_string(model)}"])
        base_url = (
            os.environ.get("RSI_CODEX_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()
        if base_url:
            # Top-level openai_base_url overrides the built-in openai provider endpoint.
            argv.extend(["-c", f"openai_base_url={_toml_string(base_url)}"])
        provider = (os.environ.get("RSI_CODEX_PROVIDER") or "").strip()
        if provider:
            argv.extend(["-c", f"model_provider={_toml_string(provider)}"])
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

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        argv = [binary, "-p", "--no-approve", "--", prompt]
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
