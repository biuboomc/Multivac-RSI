"""Open-source harness engines registered for RSI_HARNESS selection."""

from __future__ import annotations

from rsiplat.runner.cli_glue import CliHarnessGlue
from rsiplat.runner.stub import StubHarness


class DshHarness(CliHarnessGlue):
    engine_id = "dsh"
    license_note = "DeepSeek Harness — MIT (deepseek-harness-sdk / dsh)"
    binary_candidates = ("dsh",)
    install_env = "RSI_DSH_HOME"


class CodexHarness(CliHarnessGlue):
    engine_id = "codex"
    license_note = "OpenAI Codex CLI — Apache-2.0 (@openai/codex)"
    binary_candidates = ("codex",)
    install_env = "RSI_CODEX_HOME"


class OpenCodeHarness(CliHarnessGlue):
    engine_id = "opencode"
    license_note = "OpenCode — MIT (opencode-ai / anomalyco/opencode)"
    binary_candidates = ("opencode", "opencode-ai")
    install_env = "RSI_OPENCODE_HOME"


class PiHarness(CliHarnessGlue):
    engine_id = "pi"
    license_note = "Pi agent harness — MIT (@earendil-works/pi-coding-agent)"
    binary_candidates = ("pi",)
    install_env = "RSI_PI_HOME"


# Engine ids that get a harness/ surface tree even before binaries exist.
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
