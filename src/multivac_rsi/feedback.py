"""Downward feedback channel from the sealed outer loop ([16]).

The outer loop (hidden eval + judge) calls ``publish`` with full per-item
results. The agent calls ``last()`` / ``history()`` and receives exactly what
the Task Spec granularity allows:

    PER_ITEM   -> per_item + aggregate + improved
    AGGREGATE  -> aggregate + improved
    BIT        -> improved only
    NONE       -> nothing (``last()`` is always None)

``improved`` is defined against the best aggregate *previously published*, so
it is a genuine 1-bit signal and not a re-encoding of the scalar.
"""

from __future__ import annotations

import statistics
import threading
from dataclasses import dataclass
from typing import Mapping

from multivac_rsi.spec import FeedbackGranularity


@dataclass(frozen=True)
class Feedback:
    seq: int
    candidate_id: str
    granularity: FeedbackGranularity
    per_item: Mapping[str, float] | None
    aggregate: float | None
    improved: bool | None


@dataclass(frozen=True)
class _Full:
    seq: int
    candidate_id: str
    per_item: dict[str, float] | None
    aggregate: float | None
    improved: bool


class FeedbackChannel:
    def __init__(self, granularity: FeedbackGranularity):
        self.granularity = granularity
        self._full: list[_Full] = []
        self._best: float | None = None
        self._lock = threading.Lock()

    # ---- host side ------------------------------------------------------
    def publish(self, candidate_id: str, per_item: Mapping[str, float] | None = None,
                aggregate: float | None = None) -> None:
        if aggregate is None and per_item:
            aggregate = statistics.fmean(per_item.values())
        with self._lock:
            improved = aggregate is not None and (self._best is None or aggregate > self._best)
            if aggregate is not None and (self._best is None or aggregate > self._best):
                self._best = aggregate
            self._full.append(_Full(seq=len(self._full), candidate_id=candidate_id,
                                    per_item=dict(per_item) if per_item else None, aggregate=aggregate,
                                    improved=improved))

    def full_history(self) -> list[_Full]:
        """Host only."""
        with self._lock:
            return list(self._full)

    # ---- projection -------------------------------------------------------
    def _project(self, f: _Full) -> Feedback:
        g = self.granularity
        return Feedback(
            seq=f.seq, candidate_id=f.candidate_id, granularity=g,
            per_item=f.per_item if g == FeedbackGranularity.PER_ITEM else None,
            aggregate=f.aggregate if g in (FeedbackGranularity.PER_ITEM, FeedbackGranularity.AGGREGATE) else None,
            improved=f.improved if g != FeedbackGranularity.NONE else None,
        )

    def view(self) -> "FeedbackView":
        return FeedbackView(self)


class FeedbackView:
    """Agent-visible."""

    def __init__(self, ch: FeedbackChannel):
        self._ch = ch

    @property
    def granularity(self) -> FeedbackGranularity:
        return self._ch.granularity

    def last(self) -> Feedback | None:
        if self._ch.granularity == FeedbackGranularity.NONE:
            return None
        with self._ch._lock:
            if not self._ch._full:
                return None
            return self._ch._project(self._ch._full[-1])

    def history(self) -> tuple[Feedback, ...]:
        if self._ch.granularity == FeedbackGranularity.NONE:
            return ()
        with self._ch._lock:
            return tuple(self._ch._project(f) for f in self._ch._full)
