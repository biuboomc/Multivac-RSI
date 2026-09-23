"""OpenCompass plugin slot — stub only (does not invoke OpenCompass)."""

from __future__ import annotations

from pathlib import Path

from rsiplat.eval_contract import EvalProfile


class OpenCompassStubBackend:
    """Named slot ``opencompass``. Returns empty until a Host wires a real runner."""

    name = "opencompass"

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        # Explicit empty: do not fake-green. Callers must supply a registered runner.
        _ = (workroot, profile)
        return {}


__all__ = ["OpenCompassStubBackend"]
