"""Agent runner: pluggable open-source harness adapters."""

from rsiplat.runner.harness import (
    AgentHarness,
    HarnessCapabilities,
    HarnessMessage,
    HarnessTurnResult,
    require_open_source,
)
from rsiplat.runner.stub import StubHarness

HARNESS_REGISTRY = {
    "stub": StubHarness,
}


def load_harness(name: str):
    key = (name or "stub").strip().lower()
    try:
        cls = HARNESS_REGISTRY[key]
    except KeyError as e:
        known = ", ".join(sorted(HARNESS_REGISTRY))
        raise ValueError(f"unknown harness {name!r}; known open-source adapters: {known}") from e
    return cls()


__all__ = [
    "AgentHarness",
    "HarnessCapabilities",
    "HarnessMessage",
    "HarnessTurnResult",
    "StubHarness",
    "HARNESS_REGISTRY",
    "load_harness",
    "require_open_source",
]
