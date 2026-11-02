"""Executing the one position whose performer is not the platform.

``loop_structure.Performer.HUMAN`` has been declarable for as long as the
structure has existed, and nothing ever ran it: ``human_operation()`` is
defined and exported and had no caller outside its own module. So ``HUMAN`` was
sayable and unexecutable. This is that execution path.

A step performed by a person is not a slow plugin. The platform does not decide
when it returns, whether it returns at all, or whether what comes back is true,
and it is paid for in the world rather than in GPU-seconds. Given that,
executing one can only mean three things:

1. **open** it -- write down what is being asked, against which metric, and by
   when, at a path a person or an external system can reach;
2. **wait** -- until a result is deposited or the waiting deadline passes;
3. **record** the outcome -- ``returned``, ``declined`` or ``unreturned``.

``unreturned`` is an outcome and not an error. An external experiment that
never comes back is the ordinary case the platform has to survive, and the lap
has to end anyway; the deadline is what makes that survivable, which is why
there is no way to open a request without one.

Two performers, one desk
------------------------

Evaluation reaches the loop from outside in two shapes, and both arrive here.
A candidate **deployed for real** is ``HUMAN``: a person or a system beyond the
platform reports what happened. A measure **the agent set for itself** is
``AGENT``: the number is computed, but not by a platform measure, so the
platform is likewise only receiving it. Both deposit a number the platform did
not produce, so both use one desk and differ in what the result is marked --
``real_deployment`` and ``agent_set``. ``PLUGIN`` is refused here: a plugin runs
on the platform's clock and has no business on a desk with a deadline.

What this never does is produce ``sealed`` evidence. A sealed measure is the
platform's own, and a request that claimed its answer would be sealed is
refused when it is built, not when it is read back.

The deadline is a deployer's question
-------------------------------------

How long a lap should be held open for a real experiment depends on the
experiment, so :data:`DEFAULT_DEADLINE_S` is a default and not a decision. One
day: long enough for a person in another timezone to see the request and answer
the next working morning, short enough that a request nobody noticed does not
hold a lap -- and the lease under it -- open for a week. An operation overrides
it in ``options["deadline_s"]`` and a caller overrides it per call.
"""

from __future__ import annotations

import enum
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from rsiplat.evidence_kind import EvidenceKind, coerce as coerce_evidence, mark
from rsiplat.loop_structure import Operation, Performer, Step

SCHEMA_VERSION = "rsiplat.human_step.v1"

#: How long a request waits before the operation counts as unreturned. One day.
DEFAULT_DEADLINE_S = 86400.0

#: How often the desk looks for a deposited result while waiting.
DEFAULT_POLL_S = 5.0

REQUEST_FILE = "request.json"
RESULT_FILE = "result.json"
OUTCOME_FILE = "outcome.json"

#: The option keys an outside operation may carry. An option nothing reads is
#: refused, because a misspelled ``deadline_s`` silently means "wait a day".
OPTION_KEYS: tuple[str, ...] = ("asks", "metric", "objective", "evidence_kind",
                                "deadline_s", "note")

#: What a performer's result is marked when the operation does not say.
DEFAULT_EVIDENCE: Mapping[Performer, EvidenceKind] = {
    Performer.HUMAN: EvidenceKind.REAL_DEPLOYMENT,
    Performer.AGENT: EvidenceKind.AGENT_SET,
}

OBJECTIVES: tuple[str, ...] = ("", "minimize", "maximize")


class HumanStepError(ValueError):
    """A request that cannot be asked, or a result that cannot be an answer."""


class Outcome(str, enum.Enum):
    """How an outside operation ended.

    ``DECLINED`` is kept apart from ``UNRETURNED`` because they are different
    facts: somebody read the request and said no, versus nobody answered. A
    loop that cannot tell them apart cannot decide whether asking again is
    worth anything.
    """

    RETURNED = "returned"
    DECLINED = "declined"
    UNRETURNED = "unreturned"

    @property
    def carries_a_value(self) -> bool:
        return self is Outcome.RETURNED


def _slug(step_id: str) -> str:
    """A directory name for a step id. ``->`` and ``/`` are not path material."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", str(step_id)).strip("-")
    return cleaned or "step"


def _finite(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise HumanStepError(f"{label} must be a number, not {value!r}") from exc
    if not math.isfinite(number):
        raise HumanStepError(f"{label} must be finite, not {number!r}")
    return number


@dataclass(frozen=True)
class OutsideRequest:
    """What is being asked, of whom, against what, and by when."""

    step: str
    operation: str
    performer: Performer
    asks: str
    metric: str = ""
    objective: str = ""
    evidence: EvidenceKind = EvidenceKind.REAL_DEPLOYMENT
    inputs: tuple[str, ...] = ()
    deadline_s: float = DEFAULT_DEADLINE_S
    opened_at: float = 0.0
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "performer", Performer(self.performer))
        object.__setattr__(self, "evidence", coerce_evidence(self.evidence))
        object.__setattr__(self, "inputs", tuple(str(x) for x in self.inputs))
        object.__setattr__(self, "deadline_s", _finite(self.deadline_s, "deadline_s"))
        object.__setattr__(self, "opened_at", _finite(self.opened_at or 0.0, "opened_at"))
        if not str(self.step).strip():
            raise HumanStepError("a request names the step it is")
        if self.performer is Performer.PLUGIN:
            raise HumanStepError(
                f"step {self.step!r} is performed by a plugin, which runs on the "
                "platform's clock and does not belong on a desk with a deadline")
        if not str(self.asks).strip():
            raise HumanStepError(
                f"step {self.step!r} asks nothing; a request nobody can read is not "
                "a request, so say what is to be done")
        if self.evidence is EvidenceKind.SEALED:
            raise HumanStepError(
                f"step {self.step!r} would report sealed evidence, but a sealed "
                "measure is the platform's own; evidence reported from outside is "
                "agent_set or real_deployment")
        if str(self.objective) not in OBJECTIVES:
            raise HumanStepError(
                f"objective must be one of {OBJECTIVES!r}, not {self.objective!r}")
        if self.deadline_s <= 0:
            raise HumanStepError(
                f"step {self.step!r} has a deadline of {self.deadline_s}s; a request "
                "with no deadline holds the lap, and the lease under it, forever")

    @property
    def expires_at(self) -> float:
        return self.opened_at + self.deadline_s

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "step": self.step,
                "operation": self.operation, "performer": self.performer.value,
                "asks": self.asks, "metric": self.metric, "objective": self.objective,
                "evidence_kind": self.evidence.value, "inputs": list(self.inputs),
                "deadline_s": float(self.deadline_s), "opened_at": float(self.opened_at),
                "expires_at": float(self.expires_at), "note": self.note}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OutsideRequest":
        known = {"schema_version", "step", "operation", "performer", "asks", "metric",
                 "objective", "evidence_kind", "inputs", "deadline_s", "opened_at",
                 "expires_at", "note"}
        unknown = set(raw) - known
        if unknown:
            raise HumanStepError("request states what nothing reads: "
                                 + ", ".join(sorted(unknown)))
        version = raw.get("schema_version")
        if version is not None and str(version) != SCHEMA_VERSION:
            raise HumanStepError(f"unsupported human-step schema_version: {version!r}")
        return cls(step=str(raw.get("step") or ""), operation=str(raw.get("operation") or ""),
                   performer=Performer(str(raw.get("performer") or "human")),
                   asks=str(raw.get("asks") or ""), metric=str(raw.get("metric") or ""),
                   objective=str(raw.get("objective") or ""),
                   evidence=coerce_evidence(raw.get("evidence_kind") or "real_deployment"),
                   inputs=tuple(raw.get("inputs") or ()),
                   deadline_s=(raw["deadline_s"] if "deadline_s" in raw
                               else DEFAULT_DEADLINE_S),
                   opened_at=float(raw.get("opened_at") or 0.0),
                   note=str(raw.get("note") or ""))


@dataclass(frozen=True)
class OutsideResult:
    """How one outside operation ended, and what it is evidence of."""

    outcome: Outcome
    request: OutsideRequest
    value: float | None = None
    waited_s: float = 0.0
    reported_by: str = ""
    reported_at: float = 0.0
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome", Outcome(self.outcome))
        if self.value is not None:
            object.__setattr__(self, "value", _finite(self.value, "value"))
        if self.outcome.carries_a_value and self.value is None:
            raise HumanStepError(
                f"step {self.request.step!r} returned without a value; a returned "
                "result is a number somebody reported")
        if not self.outcome.carries_a_value and self.value is not None:
            raise HumanStepError(
                f"step {self.request.step!r} is {self.outcome.value} and carries a "
                "value anyway; only a returned result has one")

    @property
    def evidence(self) -> EvidenceKind:
        return self.request.evidence

    @property
    def costs_gpu_seconds(self) -> bool:
        """False, always. This is why a result from here is not billed.

        The work happened outside the platform's compute, so charging it to the
        compute budget would bill the run for something it did not buy.
        """
        return False

    def detail(self) -> dict[str, Any]:
        """The ``detail`` mapping to record, with the kind of evidence on it."""
        return mark(self.evidence, {
            "outcome": self.outcome.value, "step": self.request.step,
            "operation": self.request.operation,
            "performer": self.request.performer.value,
            "waited_s": float(self.waited_s), "reported_by": self.reported_by,
            "note": self.note})

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "outcome": self.outcome.value,
                "request": self.request.to_dict(),
                "value": (None if self.value is None else float(self.value)),
                "waited_s": float(self.waited_s), "reported_by": self.reported_by,
                "reported_at": float(self.reported_at), "note": self.note,
                "evidence_kind": self.evidence.value}

    def record(self, ledger: Any, version_id: str) -> Any:
        """Bind this result to a version in a ``VersionLedger``.

        Refuses anything but ``returned``: there is no number to record for an
        operation that nobody answered, and writing a zero would turn silence
        into a measurement.
        """
        if not self.outcome.carries_a_value:
            raise HumanStepError(
                f"step {self.request.step!r} is {self.outcome.value}, so there is "
                "no result to record; recording a placeholder would turn silence "
                "into a measurement")
        if not str(self.request.metric).strip():
            raise HumanStepError(
                f"step {self.request.step!r} reported a number without naming the "
                "metric, so nothing can be said about what it measures")
        return ledger.record_result(
            version_id, metric=self.request.metric, value=float(self.value),
            step=self.request.step, billed=self.costs_gpu_seconds, detail=self.detail())


class OutsideDesk:
    """Where an outside operation is left for whoever performs it.

    One directory per step under *root*: the request, then the result somebody
    deposits, then the outcome the platform recorded. Three files rather than
    one, because the request has to be readable while it is still unanswered --
    that is the whole period in which a person can act on it.

    A directory is deliberately dull. Whatever can write a JSON file can answer
    a request: a person with an editor, a cron job on another host, a webhook
    receiver. The platform never has to hold a connection open to something it
    does not control.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # ---- locations
    def folder(self, request: "OutsideRequest | str") -> Path:
        step = request.step if isinstance(request, OutsideRequest) else str(request)
        return self.root / _slug(step)

    # ---- opening
    def open(self, request: OutsideRequest, *, now: Callable[[], float] = time.time) -> Path:
        """Write the request down. Returns the path a person is pointed at.

        A step id is not path material -- it holds ``/`` and ``->`` -- so the
        folder is a slug of it, and two different ids could in principle slug
        the same. That is refused rather than overwritten: a request silently
        replaced by another step's is a person answering a question nobody
        asked, and the answer would be recorded against the wrong step.
        """
        if not request.opened_at:
            request = OutsideRequest(**{**_fields(request), "opened_at": float(now())})
        folder = self.folder(request)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / REQUEST_FILE
        if path.is_file():
            try:
                standing = OutsideRequest.from_dict(
                    json.loads(path.read_text(encoding="utf-8"))).step
            except (OSError, ValueError):
                standing = request.step
            if standing != request.step:
                raise HumanStepError(
                    f"step {request.step!r} and step {standing!r} would share the "
                    f"desk folder {folder.name!r}; one request would replace the "
                    "other and the answer would be recorded against the wrong step")
        path.write_text(json.dumps(request.to_dict(), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        return path

    def opened(self, step: str) -> OutsideRequest:
        path = self.folder(step) / REQUEST_FILE
        if not path.is_file():
            raise HumanStepError(f"no request is open for step {step!r} at {path}")
        return OutsideRequest.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def pending(self) -> tuple[OutsideRequest, ...]:
        """Every open request that has no result yet, oldest first."""
        if not self.root.is_dir():
            return ()
        out: list[OutsideRequest] = []
        for folder in sorted(p for p in self.root.iterdir() if p.is_dir()):
            request_path = folder / REQUEST_FILE
            if not request_path.is_file() or (folder / RESULT_FILE).is_file():
                continue
            try:
                out.append(OutsideRequest.from_dict(
                    json.loads(request_path.read_text(encoding="utf-8"))))
            except (OSError, ValueError):
                continue
        return tuple(sorted(out, key=lambda r: r.opened_at))

    # ---- collecting
    def collect(self, request: OutsideRequest, *,
                now: Callable[[], float] = time.time) -> OutsideResult | None:
        """The deposited result, or None while nobody has answered.

        What is read back is **data from outside the platform**. It is parsed
        and bounds-checked and nothing more: this module cannot tell whether a
        reported number is true, and it does not pretend to by validating it
        against anything.
        """
        path = self.folder(request) / RESULT_FILE
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HumanStepError(f"the result deposited for {request.step!r} is not "
                                 f"readable JSON: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise HumanStepError(f"the result deposited for {request.step!r} is not an object")
        reported_at = _finite(raw.get("reported_at") or now(), "reported_at")
        if bool(raw.get("declined")):
            return OutsideResult(outcome=Outcome.DECLINED, request=request,
                                 waited_s=max(0.0, reported_at - request.opened_at),
                                 reported_by=str(raw.get("reported_by") or ""),
                                 reported_at=reported_at,
                                 note=str(raw.get("note") or ""))
        if "value" not in raw:
            raise HumanStepError(
                f"the result deposited for {request.step!r} reports neither a value "
                "nor declined=true, so it answers nothing")
        return OutsideResult(outcome=Outcome.RETURNED, request=request,
                             value=_finite(raw.get("value"), "value"),
                             waited_s=max(0.0, reported_at - request.opened_at),
                             reported_by=str(raw.get("reported_by") or ""),
                             reported_at=reported_at,
                             note=str(raw.get("note") or ""))

    def wait(self, request: OutsideRequest, *,
             now: Callable[[], float] = time.time,
             sleep: Callable[[float], None] = time.sleep,
             poll_s: float = DEFAULT_POLL_S) -> OutsideResult:
        """Wait for an answer until the deadline, then report ``unreturned``.

        *now* and *sleep* are injected so the deadline can be reached in a test
        without a test that takes a day.
        """
        if float(poll_s) <= 0:
            raise HumanStepError(
                f"a poll interval of {poll_s} spins until the deadline instead of "
                "waiting; a step performed outside the platform is answered in "
                "minutes at best, so there is nothing to gain by not sleeping")
        while True:
            found = self.collect(request, now=now)
            if found is not None:
                return found
            moment = _finite(now(), "clock")
            if moment >= request.expires_at:
                return OutsideResult(
                    outcome=Outcome.UNRETURNED, request=request,
                    waited_s=max(0.0, moment - request.opened_at), reported_at=moment,
                    note=f"no result was deposited within {request.deadline_s:g}s")
            sleep(max(0.0, min(float(poll_s), request.expires_at - moment)))

    # ---- closing
    def close(self, result: OutsideResult) -> Path:
        """Record the outcome beside the request. The desk keeps its own record."""
        folder = self.folder(result.request)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / OUTCOME_FILE
        path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        return path


def _fields(request: OutsideRequest) -> dict[str, Any]:
    return {"step": request.step, "operation": request.operation,
            "performer": request.performer, "asks": request.asks,
            "metric": request.metric, "objective": request.objective,
            "evidence": request.evidence, "inputs": request.inputs,
            "deadline_s": request.deadline_s, "opened_at": request.opened_at,
            "note": request.note}


def request_from_operation(operation: Operation, step: Step, *,
                           default_deadline_s: float = DEFAULT_DEADLINE_S,
                           opened_at: float = 0.0) -> OutsideRequest:
    """Read a request off a configured operation.

    Everything a request needs is already expressible on an ``Operation``: what
    is asked and against what metric are ``options``, and what is handed over
    are the declared ``inputs``. So an outside step is configuration, not a
    second kind of thing to declare.
    """
    options = dict(operation.options or {})
    unknown = set(options) - set(OPTION_KEYS)
    if unknown:
        raise HumanStepError(
            f"operation {operation.name!r} states options nothing reads: "
            + ", ".join(sorted(unknown)) + "; the ones read here are "
            + ", ".join(OPTION_KEYS))
    default_kind = DEFAULT_EVIDENCE.get(operation.performer, EvidenceKind.REAL_DEPLOYMENT)
    return OutsideRequest(
        step=step.id, operation=operation.name, performer=operation.performer,
        asks=str(options.get("asks") or ""), metric=str(options.get("metric") or ""),
        objective=str(options.get("objective") or ""),
        evidence=coerce_evidence(options.get("evidence_kind") or default_kind),
        inputs=operation.inputs,
        # Not ``or default``: a configured zero is a mistake to report, not a
        # falsy value to replace with a day of waiting.
        deadline_s=(options["deadline_s"] if "deadline_s" in options
                    else default_deadline_s),
        opened_at=opened_at, note=str(options.get("note") or ""))


def execute_outside_step(operation: Operation, step: Step, *, desk: OutsideDesk,
                         default_deadline_s: float = DEFAULT_DEADLINE_S,
                         now: Callable[[], float] = time.time,
                         sleep: Callable[[float], None] = time.sleep,
                         poll_s: float = DEFAULT_POLL_S) -> OutsideResult:
    """Open an outside operation, wait for it, and record how it ended.

    The whole execution path, in the only three moves available to it. A
    ``PLUGIN`` operation is refused by the request it would build.
    """
    request = request_from_operation(operation, step,
                                     default_deadline_s=default_deadline_s,
                                     opened_at=_finite(now(), "clock"))
    desk.open(request, now=now)
    result = desk.wait(request, now=now, sleep=sleep, poll_s=poll_s)
    desk.close(result)
    return result


def execute_human_step(operation: Operation, step: Step, **kwargs: Any) -> OutsideResult:
    """Execute a position whose performer is a person.

    The named entry point for the case that had none. It refuses anything but
    ``HUMAN`` so that a caller walking ``steps()`` cannot send an agent or a
    plugin step down a path that waits on a deadline by mistake.
    """
    if operation.performer is not Performer.HUMAN:
        raise HumanStepError(
            f"operation {operation.name!r} is performed by the "
            f"{operation.performer.value}, not by a person; "
            "execute_outside_step also takes the agent case")
    return execute_outside_step(operation, step, **kwargs)


def report(root: str | Path, step: str, *, value: Any = None, declined: bool = False,
           reported_by: str = "", note: str = "",
           now: Callable[[], float] = time.time) -> Path:
    """Deposit an answer. This is the side of the desk the platform is not on.

    Refuses to answer a step nothing asked about, and refuses to be both a
    number and a refusal.
    """
    desk = OutsideDesk(root)
    request = desk.opened(step)
    if declined and value is not None:
        raise HumanStepError("a result is a value or a refusal, not both")
    if not declined and value is None:
        raise HumanStepError("a result reports a value, or declined=True")
    payload: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "step": request.step,
                               "reported_by": str(reported_by), "note": str(note),
                               "reported_at": _finite(now(), "clock")}
    if declined:
        payload["declined"] = True
    else:
        payload["value"] = _finite(value, "value")
    path = desk.folder(request) / RESULT_FILE
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def main(argv: Any = None) -> int:
    """``python -m rsiplat.human_step`` -- list open requests, or answer one."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m rsiplat.human_step",
        description="Answer an improvement-loop step that the platform cannot perform.")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="open requests with their deadlines")
    listing.add_argument("root")
    answer = sub.add_parser("report", help="deposit a result for one step")
    answer.add_argument("root")
    answer.add_argument("step", help="the step id, as request.json records it")
    answer.add_argument("--value", default=None, help="the number being reported")
    answer.add_argument("--declined", action="store_true", help="refuse the request")
    answer.add_argument("--by", default="", help="who is reporting")
    answer.add_argument("--note", default="")
    args = parser.parse_args(argv)
    if args.command == "list":
        for request in OutsideDesk(args.root).pending():
            print(json.dumps(request.to_dict(), ensure_ascii=False))
        return 0
    path = report(args.root, args.step, value=args.value, declined=args.declined,
                  reported_by=args.by, note=args.note)
    print(str(path))
    return 0


__all__ = [
    "DEFAULT_DEADLINE_S",
    "DEFAULT_EVIDENCE",
    "DEFAULT_POLL_S",
    "OPTION_KEYS",
    "OUTCOME_FILE",
    "Outcome",
    "OutsideDesk",
    "OutsideRequest",
    "OutsideResult",
    "REQUEST_FILE",
    "RESULT_FILE",
    "SCHEMA_VERSION",
    "HumanStepError",
    "execute_human_step",
    "execute_outside_step",
    "main",
    "report",
    "request_from_operation",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
