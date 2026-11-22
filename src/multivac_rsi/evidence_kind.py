"""Which kind of claim a number is, recorded on the result that carries it.

Three kinds of evidence reach the improvement loop, and they are not the same
claim:

* ``sealed`` -- the platform measured it, on material the candidate could not
  read, with a measure the agent cannot change.
* ``agent_set`` -- the agent defined the measure. The number says what the
  agent's own criterion reports, and nothing about any other criterion.
* ``real_deployment`` -- it was observed outside the platform and handed back.
  The platform controls neither when it returns nor whether what it says is
  true, and its cost is real-world rather than GPU-seconds.

A mean over two of these kinds is a number with no referent, and a comparison
across two of them is not a comparison. The guard against that is not a
convention someone has to remember: the kind is recorded **on the result**, and
:func:`one_kind` refuses a mixed collection, so the averaging call site fails
instead of returning a plausible number.

An unmarked result is refused too. It does not quietly default to ``sealed``,
because "nobody said where this came from" and "the platform measured it" are
the two things that must never be confused.

The kind travels in the ``detail`` mapping of
``multivac_rsi.improvement_object.VersionResult`` under :data:`DETAIL_KEY`, so the
result record did not have to change shape to carry it.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "multivac_rsi.evidence_kind.v1"

#: Where the kind sits inside a result's ``detail`` mapping.
DETAIL_KEY = "evidence_kind"


class EvidenceKindError(ValueError):
    """An unmarked result, an unknown kind, or two kinds in one comparison."""


class EvidenceKind(str, enum.Enum):
    """Where a number came from. Three values, and no fourth is needed.

    The distinction is not about quality. It is about what the number is
    evidence *for*: a sealed measure speaks about the task, an agent-set
    measure speaks about the agent's own criterion, and a real-deployment
    observation speaks about one deployment that the platform did not run.
    """

    SEALED = "sealed"
    AGENT_SET = "agent_set"
    REAL_DEPLOYMENT = "real_deployment"

    @property
    def measured_by_platform(self) -> bool:
        """True only for ``sealed``: the one kind the platform itself produced."""
        return self is EvidenceKind.SEALED

    @property
    def returns_on_platform_clock(self) -> bool:
        """False for ``real_deployment``: the platform does not decide when it
        comes back, or whether it comes back at all."""
        return self is not EvidenceKind.REAL_DEPLOYMENT


def coerce(value: Any) -> EvidenceKind:
    """One of the three kinds, or a refusal naming them."""
    if isinstance(value, EvidenceKind):
        return value
    try:
        return EvidenceKind(str(value))
    except ValueError as exc:
        raise EvidenceKindError(
            f"{value!r} is not a kind of evidence; the three are "
            + ", ".join(k.value for k in EvidenceKind)) from exc


def mark(kind: EvidenceKind | str, detail: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return *detail* with the kind of evidence recorded on it.

    Re-marking with the same kind is allowed, so a detail can pass through
    several hands; re-marking with a *different* kind is refused, because that
    is a result whose provenance two parties disagree about.
    """
    out = dict(detail or {})
    wanted = coerce(kind)
    present = out.get(DETAIL_KEY)
    if present is not None and coerce(present) is not wanted:
        raise EvidenceKindError(
            f"result is already marked {coerce(present).value!r} and cannot be "
            f"re-marked {wanted.value!r}")
    out[DETAIL_KEY] = wanted.value
    return out


def _detail_of(result: Any) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        if DETAIL_KEY in result:
            return result
        inner = result.get("detail")
        if isinstance(inner, Mapping):
            return inner
        return result
    inner = getattr(result, "detail", None)
    if isinstance(inner, Mapping):
        return inner
    raise EvidenceKindError("a result carries its kind of evidence in a detail mapping")


def kind_of(result: Any) -> EvidenceKind:
    """The kind recorded on a result, a serialised result, or a detail mapping.

    Absence raises. A result nobody marked is not a sealed result.
    """
    detail = _detail_of(result)
    if DETAIL_KEY not in detail:
        raise EvidenceKindError(
            f"result records no {DETAIL_KEY}; an unmarked result is not a sealed "
            "one, so mark it where it is produced rather than assuming here")
    return coerce(detail[DETAIL_KEY])


def is_marked(result: Any) -> bool:
    """Whether a kind can be read off *result* at all. Never a default."""
    try:
        kind_of(result)
    except EvidenceKindError:
        return False
    return True


def one_kind(results: Iterable[Any]) -> EvidenceKind:
    """The single kind every result shares, or a refusal.

    This is the guard. Anything that pools, averages, ranks or compares results
    calls it first, and a mixed collection stops there.
    """
    kinds: list[EvidenceKind] = [kind_of(r) for r in results]
    if not kinds:
        raise EvidenceKindError("no results, so no kind of evidence to report")
    distinct = sorted({k.value for k in kinds})
    if len(distinct) > 1:
        raise EvidenceKindError(
            f"these results are {len(distinct)} different kinds of claim ("
            + ", ".join(distinct) + ") and must not be combined; a sealed measure, "
            "a measure the agent set itself and an observation from a real "
            "deployment are evidence for different things")
    return kinds[0]


def comparable(left: Any, right: Any) -> bool:
    """Whether two results are the same kind of claim, with no exception raised."""
    try:
        one_kind((left, right))
    except EvidenceKindError:
        return False
    return True


@dataclass(frozen=True)
class Pooled:
    """What pooling a set of same-kind results produced."""

    kind: EvidenceKind
    metric: str
    count: int
    mean: float
    values: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "evidence_kind": self.kind.value,
                "metric": self.metric, "count": int(self.count),
                "mean": float(self.mean), "values": [float(v) for v in self.values]}


def pooled_mean(results: Iterable[Any]) -> Pooled:
    """Mean of results that are one kind of claim about one metric.

    Two refusals, not one: a mean across kinds has no referent, and a mean
    across metrics has no unit. Both are mistakes that produce a number which
    looks usable, which is why they are refused here rather than documented.
    """
    rows = list(results)
    kind = one_kind(rows)
    metrics = sorted({str(_field(r, "metric", "")) for r in rows})
    if len(metrics) > 1:
        raise EvidenceKindError(
            "these results measure different things (" + ", ".join(metrics)
            + ") and have no common mean")
    values = tuple(float(_field(r, "value", 0.0)) for r in rows)
    return Pooled(kind=kind, metric=metrics[0] if metrics else "", count=len(values),
                  mean=sum(values) / len(values), values=values)


def _field(result: Any, name: str, default: Any) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


__all__ = [
    "DETAIL_KEY",
    "EvidenceKind",
    "EvidenceKindError",
    "Pooled",
    "SCHEMA_VERSION",
    "coerce",
    "comparable",
    "is_marked",
    "kind_of",
    "mark",
    "one_kind",
    "pooled_mean",
]
