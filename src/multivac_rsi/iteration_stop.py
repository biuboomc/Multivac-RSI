"""The Agent's own iteration budget: how much research one run may do.

One run carries this policy in several records, and until this module named it
they were all spelled ``stop``:

* ``task_spec.extra.iteration_stop`` -- what the task package declares, and
  what :class:`multivac_rsi.eval_broker.EvalBroker` is actually held to;
* ``run_intent.iteration_stop`` -- the effective budget in the frozen run
  authority, written ``stop`` by a configuration that uses the older spelling;
* ``run_intent.evaluation.stop`` and ``evaluation_goals.targets[].stop`` -- the
  evaluation target's copy of the same policy, which is why
  :func:`multivac_rsi.eval_config.UnifiedEvaluationConfig.execution_target` calls it
  "one common iteration stop configuration" and refuses a group of targets that
  disagree.

Every example task package writes the target copy and ``extra.iteration_stop``
with identical values, so these are one policy recorded four times rather than
four policies. ``BUDGET_MEANS`` is the sentence a record carries so a reader of
``authority.json`` does not have to know that.

What this is *not* is the evaluation's own acceptance policy -- how many
evaluations a target will accept, or on what split it scores. Nothing in the
platform spells that ``stop``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

STOP_MODES = frozenset({"attempts", "wall_time", "score", "agent_decides"})
#: The two keys every mode reads.
UNIVERSAL_KEYS = ("mode", "min_attempts", "allow_agent_select")
#: The caps each mode reads, beyond the two above. One entry per member of
#: :data:`STOP_MODES`, which a test holds this to: a mode with no entry would
#: otherwise silently read nothing but the universal two.
#:
#: ``from_mapping`` used to take whatever it was given and keep only what its
#: mode looks at, so ``{"mode": "attempts", "max_attempts": 30, "wall_s": 3600}``
#: ran with no wall clock at all, ``{"mode": "wall_time", "max_attempts": 30}``
#: with no attempt limit, and a misspelling such as ``max_attemps`` left the
#: budget at its default of "until the Agent decides" -- in every case with
#: nothing said anywhere.
MODE_KEYS: dict[str, tuple[str, ...]] = {
    "attempts": ("max_attempts", "idle"),
    "wall_time": ("wall_s", "idle"),
    # ``score`` ends research on a metric, and its two caps still bound the run.
    "score": ("threshold", "max_attempts", "wall_s", "idle"),
    # The Agent may stop when it likes; an idle bound has nothing to end.
    "agent_decides": (),
}


def recognised_keys(mode: str) -> tuple[str, ...]:
    """The keys this mode reads: the universal two, then its own caps."""
    return UNIVERSAL_KEYS + MODE_KEYS.get(mode, ())
#: The unambiguous name of this policy, and the older spelling still accepted
#: wherever a configuration or a frozen record may use it.
BUDGET_KEY = "iteration_stop"
BUDGET_KEY_LEGACY = "stop"
#: What a record of the budget says it is, for a reader who has only the file.
BUDGET_MEANS = ("the Agent's own iteration budget: how many candidate attempts it may "
                "complete and must complete before it may select a final candidate")
#: The ``score`` threshold that names no target. A string, not null: a null
#: inside a ``base_patch`` (JSON merge patch) deletes the key it sits on.
NO_TARGET = "none"
#: The fields that make two budgets the same budget. ``to_dict`` adds keys that
#: are None for a mode that does not use them, so a comparison reads these.
BUDGET_FIELDS = ("mode", "min_attempts", "max_attempts", "wall_s", "threshold")


def budget_mapping(raw: Mapping[str, Any] | None, *, label: str = "iteration budget") -> dict[str, Any]:
    """One budget out of a record that may use either spelling.

    ``iteration_stop`` wins over ``stop``; both present and *different* is a
    configuration that cannot be read two ways, so it is refused rather than
    resolved. Both present and equal is what every record this platform writes
    looks like once it has been through :meth:`RunIntent.to_dict`.
    """
    if not isinstance(raw, Mapping):
        return {}
    preferred, legacy = raw.get(BUDGET_KEY), raw.get(BUDGET_KEY_LEGACY)
    if isinstance(preferred, Mapping) and isinstance(legacy, Mapping) and not same_budget(preferred, legacy):
        raise ValueError(
            f"{label} is given twice and differently: {BUDGET_KEY}={dict(preferred)!r} and the older "
            f"spelling {BUDGET_KEY_LEGACY}={dict(legacy)!r}; set one. Both name {BUDGET_MEANS}")
    chosen = preferred if isinstance(preferred, Mapping) else legacy
    return dict(chosen) if isinstance(chosen, Mapping) else {}


def budget_record(effective: Mapping[str, Any] | None,
                  declared: Mapping[str, Any] | None,
                  *, configured_as: str) -> dict[str, Any]:
    """What this run gives the Agent, what its task package asked for, and who won.

    A run configuration may narrow a package's declared budget and has every
    right to -- a smoke run of one attempt is a legitimate thing to ask for.
    What it may not do is leave no trace: the launch config of
    aisle-color4targets-smoke-20261118a cut a declared 5-15 attempts to 1-1,
    and the only record of that anywhere was the composed ``authority.json``,
    where the narrowed value sat beside an un-narrowed copy of the same policy.
    Nothing in the journal, the run summary or the console said that the
    package asked for more.

    ``narrowed`` is the case worth seeing: fewer attempts than the package
    declared means less research than its author thought the task needs.
    """
    out: dict[str, Any] = {"effective": dict(effective or {}),
                           "configured_as": configured_as,
                           "means": BUDGET_MEANS}
    if declared:
        out["package_declared"] = dict(declared)
        out["differs_from_package"] = not same_budget(effective, declared)
        out["narrowed"] = _narrower(effective, declared)
        if out["differs_from_package"]:
            out["note"] = _difference_note(effective, declared, narrowed=out["narrowed"])
    return out


def _bound(raw: Mapping[str, Any] | None, name: str) -> int | float | None:
    value = (raw or {}).get(name)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _allow_select(raw: Mapping[str, Any] | None) -> bool:
    value = (raw or {}).get("allow_agent_select", True)
    return True if value is None else bool(value)


def _narrower(effective: Mapping[str, Any] | None, declared: Mapping[str, Any] | None) -> bool:
    """Whether the effective budget allows strictly less research than the declared one.

    An absent cap in the declaration is no cap, so a run that introduces one
    has narrowed: a package declaring ``agent_decides`` lets the Agent iterate
    until it is done, and ``{attempts, 1, 1}`` over it is the sharpest
    narrowing there is even though no declared number got smaller. An absent
    ``min_attempts`` is the module default of one, because that is what every
    reader of it uses. Disabling ``allow_agent_select`` when the declaration
    allowed it is widening, not narrowing.
    """
    for name in ("max_attempts", "wall_s"):
        mine, theirs = _bound(effective, name), _bound(declared, name)
        if mine is not None and (theirs is None or mine < theirs):
            return True
    mine_select, theirs_select = _allow_select(effective), _allow_select(declared)
    if not theirs_select and mine_select:
        return True
    if theirs_select and not mine_select:
        return False
    mine = _bound(effective, "min_attempts")
    theirs = _bound(declared, "min_attempts")
    return mine is not None and mine < (1 if theirs is None else theirs)


def _difference_note(effective, declared, *, narrowed: bool) -> str:
    def window(raw):
        low, high = _bound(raw, "min_attempts"), _bound(raw, "max_attempts")
        seconds = _bound(raw, "wall_s")
        mode = str((raw or {}).get("mode") or "unset")
        if low is None and high is None:
            return f"{mode} within {seconds:g} s" if seconds is not None else mode
        window = f"{1 if low is None else low}-{'uncapped' if high is None else high} attempts"
        return window if seconds is None else f"{window} within {seconds:g} s"
    verb = "narrows" if narrowed else "changes"
    return (f"this run {verb} the Agent's iteration budget to {window(effective)}; "
            f"its task package declares {window(declared)}. The run configuration won.")


def same_budget(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> bool:
    """Whether two records describe the same budget, ignoring unset fields."""
    def normal(raw):
        if not isinstance(raw, Mapping):
            return None
        values = {name: raw.get(name) for name in BUDGET_FIELDS}
        # A score policy's "no target" has two spellings -- "none", and the
        # null older records and unpatched configurations carry -- and they are
        # one budget: otherwise a package or record in one spelling and a run in
        # the other reads as a changed budget, or is refused as given twice.
        if values["mode"] == "score" and values["threshold"] is None:
            values["threshold"] = NO_TARGET
        return tuple(values[name] for name in BUDGET_FIELDS) + (_allow_select(raw),)
    return normal(left) == normal(right)


#: What a spent idle bound does, tightest first: ``end`` stops sooner.
ON_EXHAUSTED = ("end", "escalate")


@dataclass(frozen=True)
class IdleBound:
    """When a session that has stopped making progress is reported, and when it ends.

    tasr26-layer3-formal-20261128b's base Agent stopped submitting at 21:43Z and
    took at least 1432 more turns over 9.7 h waiting for an operator's finish,
    while both layers above it waited for a round that never came. Under this
    bound, ``turns`` Agent turns *and* ``seconds`` of wall time with no progress
    -- no accepted submit, no evaluation or Agent job finishing, no hand-down --
    and nothing running make the session *idle*: in a layer stack the layer
    above is woken with that fact (``multivac_rsi.idle_boundary``). After
    ``boundaries`` such reports with no submit or finished evaluation following
    them, what happens is ``on_exhausted``:

    * ``escalate`` (the default): the run never ends from idleness. The user's
      decision of 2026-11-29 was that a plateau must not end a run -- someone
      has to make the Agent keep trying, or try another way. Every report wakes
      the layer above, which must hand down a change or a ``continue`` message;
      a layer that does neither passes the report up, and at the top the
      platform sends its own message. Each report without progress doubles the
      ``seconds`` the next one needs, up to four hours.
    * ``end``: the session ends with stop ``plateau`` and goes through the normal
      finalization: the gate's best scored attempt, the final protocol,
      held-out. Opt-in, and tighter than ``escalate``.

    ``turns`` counts *observations* -- the Agent's gate calls and its turn ends
    -- because one DSH turn can hold a whole session (smoke
    tasr26idlesmoke-20261129n-handdown polled 150 times inside one turn). At
    the gate's long poll an idle Agent makes about one a minute and a half, so
    ``seconds`` is what binds. Nothing is idle before the first accepted submit.
    """

    turns: int = 5
    seconds: int = 1800
    boundaries: int = 2
    on_exhausted: str = "escalate"

    @classmethod
    def from_mapping(cls, raw: Any) -> "IdleBound":
        if not isinstance(raw, Mapping):
            raise ValueError("iteration_stop.idle must be an object with turns, seconds and boundaries")
        unknown = sorted(set(raw) - {"turns", "seconds", "boundaries", "on_exhausted"})
        if unknown:
            raise ValueError("iteration_stop.idle reads turns, seconds, boundaries and on_exhausted, not "
                             + ", ".join(unknown))
        values: dict[str, Any] = {}
        for name in ("turns", "seconds", "boundaries"):
            value = raw.get(name, getattr(cls, name))
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"iteration_stop.idle.{name} must be a positive integer")
            values[name] = value
        exhausted = raw.get("on_exhausted", cls.on_exhausted)
        if exhausted not in ON_EXHAUSTED:
            raise ValueError('iteration_stop.idle.on_exhausted must be "escalate" or "end"')
        values["on_exhausted"] = exhausted
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {"turns": self.turns, "seconds": self.seconds, "boundaries": self.boundaries,
                "on_exhausted": self.on_exhausted}

    @property
    def ends(self) -> bool:
        """Whether a spent bound ends the session (``plateau``) rather than escalating."""
        return self.on_exhausted == "end"


#: The idle bound a ``score`` policy with no target gets when it names none.
#: Only that policy: every other one can end by itself, and gets the rule only
#: by naming it, so no configured run changes how it ends.
DEFAULT_IDLE = IdleBound()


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
    #: The idle bound this policy names (:class:`IdleBound`); see
    #: :meth:`idle_bound` for the one it gets when it names none.
    idle: IdleBound | None = None
    #: Whether the Agent may end research via ``eval.request_final``.
    allow_agent_select: bool = True

    def __post_init__(self) -> None:
        if type(self.allow_agent_select) is not bool:
            raise ValueError("iteration_stop.allow_agent_select must be a boolean")
        if self.mode == "agent_decides" and not self.allow_agent_select:
            raise ValueError("iteration_stop.allow_agent_select cannot be false when mode is 'agent_decides'")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "IterationStop":
        if not raw:
            return cls()
        mode = str(raw.get("mode") or "").strip()
        if mode not in STOP_MODES:
            raise ValueError("iteration_stop.mode must be attempts, wall_time, score, or agent_decides")
        reads = recognised_keys(mode)
        # A key this mode does not read is refused -- but only when it carries a
        # value. ``to_dict`` writes every cap, as None for the ones the mode
        # does not use, so a record of a budget read back through here would
        # otherwise refuse itself; and a None cap instructs nothing either way.
        unread = sorted(key for key in raw if key not in reads and raw[key] is not None)
        if unread:
            raise ValueError(
                f"iteration_stop in mode {mode!r} does not read " + ", ".join(unread)
                + "; it reads " + ", ".join(reads) + ". Such a key was accepted and dropped "
                "before, so a budget could carry a cap that never applied, or a misspelled one "
                "that left the budget at its default. Set the cap this mode reads, or change mode")
        allow_agent_select = raw.get("allow_agent_select", True)
        if type(allow_agent_select) is not bool:
            raise ValueError("iteration_stop.allow_agent_select must be a boolean")
        if mode == "agent_decides" and not allow_agent_select:
            raise ValueError("iteration_stop.allow_agent_select cannot be false when mode is 'agent_decides'")
        minimum = int(raw.get("min_attempts", 1))
        if minimum < 1:
            raise ValueError("iteration_stop.min_attempts must be positive")
        idle = None if raw.get("idle") is None else IdleBound.from_mapping(raw["idle"])
        if mode == "attempts":
            maximum = int(raw.get("max_attempts", 0))
            if maximum < minimum:
                raise ValueError("iteration_stop.max_attempts must be >= min_attempts")
            return cls(mode=mode, max_attempts=maximum, min_attempts=minimum, idle=idle,
                       allow_agent_select=allow_agent_select)
        if mode == "wall_time":
            seconds = int(raw.get("wall_s", 0))
            if seconds < 1:
                raise ValueError("iteration_stop.wall_s must be positive")
            return cls(mode=mode, wall_s=seconds, min_attempts=minimum, idle=idle,
                       allow_agent_select=allow_agent_select)
        if mode == "score":
            threshold = raw.get("threshold")
            # ``"threshold": "none"`` is a score policy with no target: research
            # stays open until the operator finishes the run or a cap given here
            # is met. An explicit null means the same in a configuration read as
            # it is -- but not inside a ``base_patch``, which is a JSON merge patch
            # whose null *removes* the key: the formal TASR26 run's null vanished
            # that way and its bound lower run refused itself at --check-only. So
            # "none" is the spelling that survives every path, and the one this
            # writes back. A missing key is still refused, so a misspelt one
            # cannot turn a stop off.
            if threshold == NO_TARGET or ("threshold" in raw and threshold is None):
                threshold = None
            elif isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
                raise ValueError('iteration_stop.threshold must be a finite number, or "none" for no target')
            maximum, seconds = raw.get("max_attempts"), raw.get("wall_s")
            if maximum is not None and int(maximum) < minimum:
                raise ValueError("iteration_stop.max_attempts must be >= min_attempts")
            if seconds is not None and int(seconds) < 1:
                raise ValueError("iteration_stop.wall_s must be positive")
            return cls(mode=mode, threshold=None if threshold is None else float(threshold), min_attempts=minimum,
                       max_attempts=None if maximum is None else int(maximum),
                       wall_s=None if seconds is None else int(seconds), idle=idle,
                       allow_agent_select=allow_agent_select)
        return cls(mode=mode, min_attempts=minimum, allow_agent_select=allow_agent_select)

    def to_dict(self) -> dict[str, int | float | str | bool | None]:
        out: dict[str, int | float | str | bool | None] = {
            "mode": self.mode,
            "max_attempts": self.max_attempts,
            "wall_s": self.wall_s,
            "min_attempts": self.min_attempts,
        }
        if self.threshold is not None or self.mode == "score":
            # A score policy always says its target, "none" included, so that
            # what it writes reads back as the same policy (``from_mapping``)
            # even after a merge patch, which would drop a null.
            out["threshold"] = NO_TARGET if self.threshold is None else self.threshold
        if self.idle is not None:
            # Only a bound the policy names: the default one is a property of
            # the policy (``idle_bound``), and writing it here would change the
            # record of every no-target run made before it existed.
            out["idle"] = self.idle.to_dict()
        if not self.allow_agent_select:
            out["allow_agent_select"] = False
        return out

    def idle_bound(self) -> IdleBound | None:
        """The idle bound in force: the one named, or :data:`DEFAULT_IDLE` for a no-target ``score`` policy."""
        if self.idle is not None:
            return self.idle
        if self.mode == "score" and self.threshold is None:
            return DEFAULT_IDLE
        return None

    def target_text(self) -> str:
        """What keeps research open under a ``score`` policy, in words.

        With no target the old words were "the operator finishes this run",
        and an Agent at a plateau read them as its instructions: the base
        Agent of tasr26-layer3-formal-20261128b waited 9.7 h for that finish.
        Waiting is not an ending under this policy, and the text says what is.
        """
        if self.threshold is None:
            bound = self.idle_bound() or DEFAULT_IDLE
            start = ("there is no target: research continues while you submit improving candidates, and "
                     "waiting for an operator is not an end state. A session that submits nothing for "
                     f"{bound.seconds // 60} minutes, with no evaluation or job of yours running, is reported "
                     "to the layer above")
            if bound.ends:
                return (start + f"; after {bound.boundaries} such reports with no new submission it ends as "
                        "'plateau', and your best-scored candidate is measured")
            return (start + ", which will send you a message: a change of approach or a direction to continue. "
                    "The run does not end because you stopped; after such a message make a new attempt")
        return f"a candidate's primary metric reaches {self.threshold:g}"

    def reached(self, score: Any, *, minimize: bool = False) -> bool:
        """Whether one candidate's primary score meets the ``score`` target."""
        if (self.mode != "score" or self.threshold is None
                or isinstance(score, bool) or not isinstance(score, (int, float))):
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
