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
it in ``options["deadline_s"]``, a caller overrides it per call, and -- as of
this change -- a run overrides it in configuration, at
``task_setup.options.overrides.outside_step.deadline_s``, which
:meth:`OutsidePolicy.from_task` reads back off the frozen ``TaskSpec``. Until
that last one existed the deadline was settable from code and from a task
package and from nowhere a run configuration could reach, so the one place a
deployer actually writes could not state it.

And so is what to do about silence
----------------------------------

A deadline makes an unanswered request survivable. What happens *next* was not
a policy anywhere: the lap ended ``unreturned``, :meth:`OutsideResult.record`
refused to write a number nobody reported, and the run went on. That is a
defensible thing to do, but it was never a decision -- there was nothing to
decide it with. :class:`Unreturned` is the decision, with all three answers
sayable:

* ``re_ask`` -- open the request again, for another deadline's worth of
  waiting, up to ``re_asks`` times. Worth something when nobody saw the
  request; worth nothing when somebody saw it and will not answer, which is
  what ``declined`` already distinguishes.
* ``carry_forward`` -- end the lap with the candidate unmeasured and go on.
* ``stop`` -- end the run, by raising :class:`OutsideStepStopped` after the
  outcome has been recorded. A loop whose only measure comes from outside
  cannot choose a next candidate without it, and continuing anyway would be
  pretending to improve.

``carry_forward`` is the default because it is exactly what already happened,
so naming the policy changes no existing run's behaviour.
"""

from __future__ import annotations

import enum
import json
import math
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping

from multivac_rsi.evidence_kind import EvidenceKind, coerce as coerce_evidence, mark
from multivac_rsi.loop_structure import Operation, Performer, Step

SCHEMA_VERSION = "multivac_rsi.human_step.v1"

#: How long a request waits before the operation counts as unreturned. One day.
DEFAULT_DEADLINE_S = 86400.0

#: How often the desk looks for a deposited result while waiting.
DEFAULT_POLL_S = 5.0


class Unreturned(str, enum.Enum):
    """What a loop does with a lap whose outside step nobody answered."""

    RE_ASK = "re_ask"
    CARRY_FORWARD = "carry_forward"
    STOP = "stop"


#: What silence means when nothing says. Carrying forward is what the platform
#: already did, so this default changes nothing and the other two become
#: sayable; see the module docstring for why each is worth having.
DEFAULT_UNRETURNED = Unreturned.CARRY_FORWARD

#: How many *extra* deadlines ``RE_ASK`` is worth. One: the second ask is the
#: cheap test of "nobody saw it", and the third waits twice as long for the
#: same silence.
DEFAULT_RE_ASKS = 1

REQUEST_FILE = "request.json"
RESULT_FILE = "result.json"
OUTCOME_FILE = "outcome.json"

#: The option keys an outside operation may carry. An option nothing reads is
#: refused, because a misspelled ``deadline_s`` silently means "wait a day" --
#: and a misspelled ``unreturned`` silently means "carry on unmeasured".
OPTION_KEYS: tuple[str, ...] = ("asks", "metric", "objective", "evidence_kind",
                                "deadline_s", "unreturned", "re_asks", "note")

#: The keys a run's outside-step policy may state. Same reason as above, and
#: the same three values a single operation can override.
POLICY_KEYS: tuple[str, ...] = ("deadline_s", "unreturned", "re_asks")

#: What a performer's result is marked when the operation does not say.
DEFAULT_EVIDENCE: Mapping[Performer, EvidenceKind] = {
    Performer.HUMAN: EvidenceKind.REAL_DEPLOYMENT,
    Performer.AGENT: EvidenceKind.AGENT_SET,
}

OBJECTIVES: tuple[str, ...] = ("", "minimize", "maximize")


class HumanStepError(ValueError):
    """A request that cannot be asked, or a result that cannot be an answer."""


class OutsideStepStopped(Exception):
    """The run stops here: nobody answered, and this run's policy is ``stop``.

    Not a :class:`HumanStepError` -- nothing was asked wrongly and nothing
    invalid came back. The outcome is recorded on the desk before this is
    raised, so a caller that catches it can still say what was asked and for
    how long; ``result`` carries it.
    """

    def __init__(self, result: "OutsideResult") -> None:
        self.result = result
        super().__init__(
            "step " + repr(result.request.step) + " went unreturned after "
            + ("%g" % result.waited_s) + "s and this run's unreturned policy is "
            + Unreturned.STOP.value)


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


def _unreturned(value: Any) -> Unreturned:
    try:
        return Unreturned(value)
    except ValueError as exc:
        raise HumanStepError(
            "unreturned must be one of "
            + ", ".join(member.value for member in Unreturned)
            + f", not {value!r}") from exc


def _re_asks(value: Any, label: str = "re_asks") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HumanStepError(f"{label} must be a whole number of extra asks, not {value!r}")
    if value < 0:
        raise HumanStepError(f"{label} must not be negative, and {value} is")
    return value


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
    #: What the run does if this one goes unanswered. On the request rather
    #: than only in the run's configuration, because it is the one thing the
    #: person reading the desk cannot work out for themselves and most needs
    #: to know: whether nobody answering stops the run or merely costs a lap.
    unreturned: Unreturned = DEFAULT_UNRETURNED
    re_asks: int = DEFAULT_RE_ASKS
    opened_at: float = 0.0
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "performer", Performer(self.performer))
        object.__setattr__(self, "evidence", coerce_evidence(self.evidence))
        object.__setattr__(self, "inputs", tuple(str(x) for x in self.inputs))
        object.__setattr__(self, "deadline_s", _finite(self.deadline_s, "deadline_s"))
        object.__setattr__(self, "unreturned", _unreturned(self.unreturned))
        object.__setattr__(self, "re_asks", _re_asks(self.re_asks))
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
                "deadline_s": float(self.deadline_s), "unreturned": self.unreturned.value,
                "re_asks": int(self.re_asks), "opened_at": float(self.opened_at),
                "expires_at": float(self.expires_at), "note": self.note}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OutsideRequest":
        known = {"schema_version", "step", "operation", "performer", "asks", "metric",
                 "objective", "evidence_kind", "inputs", "deadline_s", "unreturned",
                 "re_asks", "opened_at", "expires_at", "note"}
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
                   unreturned=(raw["unreturned"] if "unreturned" in raw
                               else DEFAULT_UNRETURNED),
                   re_asks=(raw["re_asks"] if "re_asks" in raw else DEFAULT_RE_ASKS),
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
            "deadline_s": request.deadline_s, "unreturned": request.unreturned,
            "re_asks": request.re_asks, "opened_at": request.opened_at,
            "note": request.note}


@dataclass(frozen=True)
class OutsidePolicy:
    """One run's defaults for the positions it does not perform itself.

    Three settings that used to be reachable only from code: how long to wait,
    what to do if nobody answers, and -- for ``re_ask`` -- how many more times
    to ask. A run configuration states them under its configured task setup, at
    ``overrides.outside_step``, and :meth:`from_task` reads them back out of the
    frozen ``TaskSpec`` so that what is honoured is what the run authority holds
    rather than what a caller happened to pass.
    """

    deadline_s: float = DEFAULT_DEADLINE_S
    unreturned: Unreturned = DEFAULT_UNRETURNED
    re_asks: int = DEFAULT_RE_ASKS

    def __post_init__(self) -> None:
        object.__setattr__(self, "deadline_s", _finite(self.deadline_s, "deadline_s"))
        object.__setattr__(self, "unreturned", _unreturned(self.unreturned))
        object.__setattr__(self, "re_asks", _re_asks(self.re_asks))
        if self.deadline_s <= 0:
            raise HumanStepError(
                f"a deadline of {self.deadline_s}s holds every lap, and the lease "
                "under it, forever")
        if self.unreturned is Unreturned.RE_ASK and self.re_asks < 1:
            raise HumanStepError(
                "re_ask with re_asks=0 asks exactly once and then carries forward, "
                "which is carry_forward spelled misleadingly; say which is meant")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "OutsidePolicy":
        if not isinstance(raw, Mapping):
            raise HumanStepError("an outside-step policy is an object")
        unknown = set(raw) - set(POLICY_KEYS)
        if unknown:
            raise HumanStepError("outside_step states what nothing reads: "
                                 + ", ".join(sorted(unknown)) + "; the ones read here "
                                 "are " + ", ".join(POLICY_KEYS))
        return cls(
            deadline_s=(raw["deadline_s"] if "deadline_s" in raw else DEFAULT_DEADLINE_S),
            unreturned=(raw["unreturned"] if "unreturned" in raw else DEFAULT_UNRETURNED),
            re_asks=(raw["re_asks"] if "re_asks" in raw else DEFAULT_RE_ASKS))

    @classmethod
    def from_task(cls, task: Any) -> "OutsidePolicy":
        """The policy this run's frozen authority states, or the defaults.

        *task* is a ``TaskSpec`` or its ``extra`` mapping -- both, because the
        gateway-side convention for a per-run setting of this kind is already
        ``task.extra``, and a caller holding only the mapping should not have to
        build a spec to ask.
        """
        extra = getattr(task, "extra", task)
        if not isinstance(extra, Mapping):
            raise HumanStepError(
                "an outside-step policy is read off a task spec or its extra mapping")
        raw = extra.get("outside_step")
        return cls() if raw is None else cls.from_mapping(raw)

    def to_dict(self) -> dict[str, Any]:
        return {"deadline_s": float(self.deadline_s),
                "unreturned": self.unreturned.value, "re_asks": int(self.re_asks)}


def request_from_operation(operation: Operation, step: Step, *,
                           policy: "OutsidePolicy | None" = None,
                           default_deadline_s: float | None = None,
                           opened_at: float = 0.0) -> OutsideRequest:
    """Read a request off a configured operation.

    Everything a request needs is already expressible on an ``Operation``: what
    is asked and against what metric are ``options``, and what is handed over
    are the declared ``inputs``. So an outside step is configuration, not a
    second kind of thing to declare.

    Three settings resolve in the same order, narrowest first: the operation's
    own ``options``, then an explicit argument, then *policy* -- which is the
    run's -- then the module default.
    """
    options = dict(operation.options or {})
    unknown = set(options) - set(OPTION_KEYS)
    if unknown:
        raise HumanStepError(
            f"operation {operation.name!r} states options nothing reads: "
            + ", ".join(sorted(unknown)) + "; the ones read here are "
            + ", ".join(OPTION_KEYS))
    resolved = policy or OutsidePolicy()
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
                    else (resolved.deadline_s if default_deadline_s is None
                          else default_deadline_s)),
        unreturned=(options["unreturned"] if "unreturned" in options
                    else resolved.unreturned),
        re_asks=(options["re_asks"] if "re_asks" in options else resolved.re_asks),
        opened_at=opened_at, note=str(options.get("note") or ""))


def execute_outside_step(operation: Operation, step: Step, *, desk: OutsideDesk,
                         policy: "OutsidePolicy | None" = None,
                         default_deadline_s: float | None = None,
                         now: Callable[[], float] = time.time,
                         sleep: Callable[[float], None] = time.sleep,
                         poll_s: float = DEFAULT_POLL_S,
                         answer: Callable[[OutsideRequest, OutsideDesk], None] | None = None,
                         ) -> OutsideResult:
    """Open an outside operation, wait for it, and act on how it ended.

    Open, wait, record -- and then the fourth move, which is what this run's
    :class:`Unreturned` policy says to do about silence. ``re_ask`` reopens the
    request for another deadline; ``stop`` raises
    :class:`OutsideStepStopped` *after* the outcome is on the desk;
    ``carry_forward`` returns it, which is what this function always did. A
    ``PLUGIN`` operation is refused by the request it would build.

    ``answer`` is one more writer at the desk, called once the request is on
    disk and readable. It deposits a result the way :func:`report` does, or
    leaves it for somebody else. It is not a second kind of answering: the same
    ``wait`` collects from the same file, so the deadline, the ``Unreturned``
    policy and the record are exactly as they are for a person. It sees the
    request and nothing more, which is what a person at the desk sees too.
    """
    request = request_from_operation(operation, step, policy=policy,
                                     default_deadline_s=default_deadline_s,
                                     opened_at=_finite(now(), "clock"))
    asked = 0
    while True:
        desk.open(request, now=now)
        if answer is not None:
            answer(request, desk)
        result = desk.wait(request, now=now, sleep=sleep, poll_s=poll_s)
        if (result.outcome is not Outcome.UNRETURNED
                or request.unreturned is not Unreturned.RE_ASK
                or asked >= request.re_asks):
            break
        asked += 1
        # A fresh window on the same request: the desk folder is the step's, so
        # reopening it replaces the deadline rather than asking a second
        # question, and the asking is counted in the note below rather than
        # left for a reader to infer from two identical files.
        request = OutsideRequest(**{**_fields(request), "opened_at": _finite(now(), "clock")})
    if asked:
        asks = f"asked {asked + 1} times under the {request.unreturned.value} policy"
        result = replace(result, note=f"{result.note}; {asks}" if result.note else asks)
    desk.close(result)
    if result.outcome is Outcome.UNRETURNED and request.unreturned is Unreturned.STOP:
        raise OutsideStepStopped(result)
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


#: Where a configured run keeps its desk, relative to the run directory.
#: ``loop_host`` opens requests here and the two consoles read them here, so
#: the path is written once: a console looking in the wrong place would show
#: an operator an empty desk while a run waited on it.
RUN_DESK = ("loop", "desk")


def desk_for_run(run_dir: str | Path) -> "OutsideDesk":
    """The desk a configured run posts its outside steps on."""
    return OutsideDesk(Path(run_dir).joinpath(*RUN_DESK))


def pending_for_run(run_dir: str | Path) -> tuple:
    """Open requests on that run's desk; empty for a run that has none."""
    return desk_for_run(run_dir).pending()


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
    """``python -m multivac_rsi.human_step`` -- list open requests, or answer one."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m multivac_rsi.human_step",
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
    "DEFAULT_RE_ASKS",
    "DEFAULT_UNRETURNED",
    "OPTION_KEYS",
    "OUTCOME_FILE",
    "POLICY_KEYS",
    "Outcome",
    "OutsideDesk",
    "RUN_DESK",
    "OutsidePolicy",
    "OutsideRequest",
    "OutsideResult",
    "OutsideStepStopped",
    "REQUEST_FILE",
    "RESULT_FILE",
    "SCHEMA_VERSION",
    "Unreturned",
    "HumanStepError",
    "desk_for_run",
    "execute_human_step",
    "execute_outside_step",
    "main",
    "pending_for_run",
    "report",
    "request_from_operation",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
