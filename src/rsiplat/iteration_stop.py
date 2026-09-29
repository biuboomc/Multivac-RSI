"""Task-configured stopping policy for a worker-resident evaluation loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class IterationStop:
    mode: str = "agent_decides"
    max_attempts: int | None = None
    wall_s: int | None = None
    min_attempts: int = 1

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "IterationStop":
        if not raw:
            return cls()
        mode = str(raw.get("mode") or "").strip()
        if mode not in {"attempts", "wall_time", "agent_decides"}:
            raise ValueError("iteration_stop.mode must be attempts, wall_time, or agent_decides")
        minimum = int(raw.get("min_attempts", 1))
        if minimum < 1:
            raise ValueError("iteration_stop.min_attempts must be positive")
        if mode == "attempts":
            maximum = int(raw.get("max_attempts", 0))
            if maximum < minimum:
                raise ValueError("iteration_stop.max_attempts must be >= min_attempts")
            return cls(mode=mode, max_attempts=maximum, min_attempts=minimum)
        if mode == "wall_time":
            seconds = int(raw.get("wall_s", 0))
            if seconds < 1:
                raise ValueError("iteration_stop.wall_s must be positive")
            return cls(mode=mode, wall_s=seconds, min_attempts=minimum)
        return cls(mode=mode, min_attempts=minimum)

    def to_dict(self) -> dict[str, int | str | None]:
        return {
            "mode": self.mode,
            "max_attempts": self.max_attempts,
            "wall_s": self.wall_s,
            "min_attempts": self.min_attempts,
        }

    def reject_submit(self, *, completed_attempts: int, elapsed_s: float) -> str | None:
        """Return a reason only when another attempt exceeds the configured cap."""
        if self.mode == "attempts" and completed_attempts >= int(self.max_attempts or 0):
            return f"evaluation attempt limit reached ({self.max_attempts})"
        if self.mode == "wall_time" and elapsed_s >= float(self.wall_s or 0):
            return f"iteration wall-time limit reached ({self.wall_s}s)"
        return None
