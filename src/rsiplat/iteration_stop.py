"""Task-configured stopping policy for a worker-resident evaluation loop."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

STOP_MODES = frozenset({"attempts", "wall_time", "score", "agent_decides"})


@dataclass(frozen=True)
class IterationStop:
    mode: str = "agent_decides"
    max_attempts: int | None = None
    wall_s: int | None = None
    min_attempts: int = 1
    # ``score``: research ends once one candidate's primary metric reaches this
    # value (at or below it for a minimized metric); max_attempts and wall_s,
    # when set, still cap the run.
    threshold: float | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "IterationStop":
        if not raw:
            return cls()
        mode = str(raw.get("mode") or "").strip()
        if mode not in STOP_MODES:
            raise ValueError("iteration_stop.mode must be attempts, wall_time, score, or agent_decides")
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
        if mode == "score":
            threshold = raw.get("threshold")
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
                raise ValueError("iteration_stop.threshold must be a finite number")
            maximum, seconds = raw.get("max_attempts"), raw.get("wall_s")
            if maximum is not None and int(maximum) < minimum:
                raise ValueError("iteration_stop.max_attempts must be >= min_attempts")
            if seconds is not None and int(seconds) < 1:
                raise ValueError("iteration_stop.wall_s must be positive")
            return cls(mode=mode, threshold=float(threshold), min_attempts=minimum,
                       max_attempts=None if maximum is None else int(maximum),
                       wall_s=None if seconds is None else int(seconds))
        return cls(mode=mode, min_attempts=minimum)

    def to_dict(self) -> dict[str, int | float | str | None]:
        out: dict[str, int | float | str | None] = {
            "mode": self.mode,
            "max_attempts": self.max_attempts,
            "wall_s": self.wall_s,
            "min_attempts": self.min_attempts,
        }
        if self.threshold is not None:
            out["threshold"] = self.threshold
        return out

    def reached(self, score: Any, *, minimize: bool = False) -> bool:
        """Whether one candidate's primary score meets the ``score`` target."""
        if self.mode != "score" or isinstance(score, bool) or not isinstance(score, (int, float)):
            return False
        return score <= self.threshold if minimize else score >= self.threshold

    def reject_submit(self, *, completed_attempts: int, elapsed_s: float, target_reached: bool = False) -> str | None:
        """Return a reason only when another attempt exceeds the configured cap.

        ``target_reached`` says a completed candidate met the ``score`` target;
        it ends research once ``min_attempts`` evaluations exist.
        """
        if self.mode == "score" and target_reached and completed_attempts >= self.min_attempts:
            return f"score target reached ({self.threshold:g})"
        if self.mode in {"attempts", "score"} and self.max_attempts is not None and completed_attempts >= self.max_attempts:
            return f"evaluation attempt limit reached ({self.max_attempts})"
        if self.mode in {"wall_time", "score"} and self.wall_s is not None and elapsed_s >= self.wall_s:
            return f"iteration wall-time limit reached ({self.wall_s}s)"
        return None
