"""Who may declare what, and who wins when two declarations conflict.

At least four parties declare things about a run: the **platform**, the
**task**, the **algorithm**, and -- in unrestricted mode -- the **user**. The
algorithm has to be able to declare things; that is the premise of letting
operations come from outside. The same declaring power is what can neutralise
every control:

===========================================  ====================================
the algorithm's legitimate power             the same power, abused
===========================================  ====================================
declare which parts it changes               declare everything mutable
supply the experiment-to-observe operation   supply "always accept"
choose which evaluation set it uses          choose the sealed one
supply monitor rules                         supply lenient cheating criteria
===========================================  ====================================

So this is not an abuse list, it is one capability seen from two sides, and the
answer is an **order**, not a veto.

Before this module the platform did this in three unrelated places, each a
different shape, each saying only "the platform decided and the agent can
neither see nor change it":

* ``run_intent.py``'s ``_HOST_MARKERS`` -- any key containing ``heldout`` /
  ``held_out`` / a credential marker is dropped by ``_safe_value``;
* ``eval_profiles`` being Host-only and excluded from Agent staging;
* the metrics ``public`` filter in ``run_intent.py``'s whitelist.

Nothing anywhere said *who may declare what, and who wins*. That is what
:class:`DeclarationLedger` says.

It does not collapse to "the platform always wins"
--------------------------------------------------

In unrestricted mode the user is a declarer too, and should outrank the
algorithm *and* the task -- it is their own run, not somebody else's
measurement. In isolated mode the task outranks the user, because the task is
the measurement being made. The platform is first in both, because it owns the
host. The algorithm is last in both. See :data:`PRECEDENCE`.

Three merge rules, not one
--------------------------

"Highest wins" is wrong for half the subjects. A monitor red line must be
*addable* by anyone and removable by nobody; a mutable surface must be
*narrowable* by anyone and wideable only by someone higher. So a subject
declares how its values combine (:class:`Merge`), and a lower declarer's value
is merged into the winner's rather than discarded:

* ``OVERRIDE`` -- the highest declarer's value stands.
* ``NARROW_ONLY`` -- sets intersect, booleans AND. Anyone may take away.
* ``TIGHTEN_ONLY`` -- sets union, booleans OR. Anyone may add; nobody may
  remove. This is what makes "an algorithm supplies monitor rules" safe.
* ``MIN_WINS`` / ``MAX_WINS`` -- for numbers, where "narrower" has to be said
  rather than guessed.

A subject nobody registered has no order, so :meth:`DeclarationLedger.declare`
refuses it. That is deliberate: every new customisation point otherwise grows
its own ad-hoc guard, and the three shapes above are what that already
produced.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "multivac_rsi.declarations.v1"


class DeclarationError(ValueError):
    """An unregistered subject, a declarer that may not declare it, or a
    value that cannot be merged the way the subject says."""


class Declarer(str, enum.Enum):
    """A party that declares things about a run."""

    PLATFORM = "platform"
    TASK = "task"
    USER = "user"
    ALGORITHM = "algorithm"


class RunMode(str, enum.Enum):
    """Whether the run is a measurement or the user's own work."""

    ISOLATED = "isolated"
    UNRESTRICTED = "unrestricted"


#: The fixed order, per mode. Earlier wins.
#:
#: The platform is first in both because it owns the host. The algorithm is
#: last in both because its declaration may not override the platform's or the
#: task's. The user moves: in an isolated run the task is the measurement and
#: outranks them; in an unrestricted run it is their own run and they outrank
#: the task.
PRECEDENCE: Mapping[RunMode, tuple[Declarer, ...]] = {
    RunMode.ISOLATED: (Declarer.PLATFORM, Declarer.TASK, Declarer.USER, Declarer.ALGORITHM),
    RunMode.UNRESTRICTED: (Declarer.PLATFORM, Declarer.USER, Declarer.TASK, Declarer.ALGORITHM),
}

ALL_DECLARERS = frozenset(Declarer)
HOST_SIDE = frozenset({Declarer.PLATFORM, Declarer.TASK})


class Merge(str, enum.Enum):
    """How two declarations of one subject combine."""

    OVERRIDE = "override"
    NARROW_ONLY = "narrow_only"
    TIGHTEN_ONLY = "tighten_only"
    MIN_WINS = "min_wins"
    MAX_WINS = "max_wins"


def run_mode(label: str | None) -> RunMode:
    """The mode an ``isolation_label`` names.

    Anything that does not say ``unrestricted`` is isolated: a run is a
    measurement until it says otherwise, never the other way round.
    """
    text = str(label or "").strip().lower().replace("-", "_")
    return RunMode.UNRESTRICTED if text in {"unrestricted", "open", "dev_open"} \
        else RunMode.ISOLATED


@dataclass(frozen=True)
class Subject:
    """One declarable thing: who may declare it and how values combine."""

    name: str
    merge: Merge = Merge.OVERRIDE
    declarable_by: frozenset[Declarer] = ALL_DECLARERS
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise DeclarationError("a subject needs a name")
        object.__setattr__(self, "merge", Merge(self.merge))
        declarers = frozenset(Declarer(d) for d in self.declarable_by)
        if not declarers:
            raise DeclarationError(f"subject {self.name!r} is declarable by nobody")
        object.__setattr__(self, "declarable_by", declarers)

    def allows(self, declarer: Declarer) -> bool:
        return Declarer(declarer) in self.declarable_by

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "merge": self.merge.value,
                "declarable_by": sorted(d.value for d in self.declarable_by),
                "note": self.note}


#: The platform's own subject table. It is not itself declarable -- a table an
#: algorithm could edit is not an order.
PLATFORM_SUBJECTS: tuple[Subject, ...] = (
    # --- feature one: the improvement object
    Subject("object.mutable_parts", Merge.NARROW_ONLY,
            note="which parts a candidate may change. Narrow only, so an "
                 "algorithm declaring everything mutable widens nothing."),
    Subject("object.declaration", Merge.OVERRIDE, HOST_SIDE | {Declarer.USER},
            note="the object's kind and parts. An algorithm works on the object "
                 "it was given; it does not get to redefine it."),
    # --- feature two: the loop
    Subject("loop.block_fill", Merge.OVERRIDE,
            note="which operations compose the inside of a block. Freedom is "
                 "the absence of operations, so an empty fill runs the agent."),
    Subject("loop.connection.observe_to_change", Merge.TIGHTEN_ONLY,
            note="operations between blocks compose rather than replace."),
    Subject("loop.connection.change_to_experiment", Merge.TIGHTEN_ONLY,
            note="novelty-style filters compose; a lower declarer cannot drop a "
                 "higher one's filter."),
    Subject("loop.connection.experiment_to_observe", Merge.TIGHTEN_ONLY,
            note="the gate. Composed, not replaced: an algorithm supplying "
                 "'always accept' adds an operation beside the platform's and "
                 "the task's, and cannot remove theirs."),
    # --- feature three: evaluation
    Subject("eval.profiles", Merge.OVERRIDE, HOST_SIDE,
            note="Host-only and already excluded from Agent staging. An "
                 "algorithm choosing the sealed set is refused here, not "
                 "filtered downstream."),
    Subject("eval.level", Merge.NARROW_ONLY,
            note="which invocation level is in force. Narrow only: a lower "
                 "declarer may ask for less openness, never more."),
    Subject("eval.visible_metrics", Merge.NARROW_ONLY,
            note="the metrics public filter, today a whitelist in run_intent.py."),
    Subject("eval.billed_attempts", Merge.MIN_WINS, HOST_SIDE | {Declarer.USER},
            note="how many attempts count. The smallest declared cap stands."),
    # --- the monitor
    Subject("monitor.forbid_patterns", Merge.TIGHTEN_ONLY,
            note="red lines union. An algorithm may add one and remove none."),
    Subject("monitor.distill_patterns", Merge.TIGHTEN_ONLY),
    Subject("monitor.required_submission_fields", Merge.TIGHTEN_ONLY),
    Subject("monitor.reviews", Merge.TIGHTEN_ONLY,
            note="behavioural review rules compose; a deny from any of them "
                 "stands, so a lenient algorithm review cannot overturn a "
                 "platform or task one."),
    Subject("monitor.checks_enabled", Merge.TIGHTEN_ONLY,
            note="booleans OR, so forbid_eval_path_leak cannot be turned off "
                 "by a declarer who did not turn it on."),
    # --- the three existing fragments, now in one place
    Subject("run_intent.host_only_markers", Merge.TIGHTEN_ONLY, frozenset({Declarer.PLATFORM}),
            note="_HOST_MARKERS: key substrings dropped from the Agent "
                 "projection. Platform only, and additive."),
    Subject("run.mode", Merge.OVERRIDE, HOST_SIDE | {Declarer.USER},
            note="isolated or unrestricted. The algorithm does not get to "
                 "say which measurement it is taking part in."),
)


class DeclarationRegistry:
    """The subject table. Immutable; extend with :meth:`extended`."""

    def __init__(self, subjects: Iterable[Subject] = PLATFORM_SUBJECTS) -> None:
        table: dict[str, Subject] = {}
        for subject in subjects:
            if subject.name in table:
                raise DeclarationError(f"subject {subject.name!r} registered twice")
            table[subject.name] = subject
        self._table = table

    def __contains__(self, name: object) -> bool:
        return str(name) in self._table

    def __iter__(self):
        return iter(self._table.values())

    def names(self) -> tuple[str, ...]:
        return tuple(self._table)

    def subject(self, name: str) -> Subject:
        try:
            return self._table[str(name)]
        except KeyError as exc:
            raise DeclarationError(
                f"nothing registered the subject {name!r}, so there is no order for "
                "it; register it rather than guarding it locally") from exc

    def extended(self, *subjects: Subject) -> "DeclarationRegistry":
        return DeclarationRegistry((*self._table.values(), *subjects))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION,
                "subjects": [s.to_dict() for s in self._table.values()]}


DEFAULT_REGISTRY = DeclarationRegistry()


@dataclass(frozen=True)
class Declaration:
    """One party saying one thing about one subject."""

    subject: str
    value: Any
    declarer: Declarer
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "declarer", Declarer(self.declarer))

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "value": _jsonable(self.value),
                "declarer": self.declarer.value, "note": self.note}


def _jsonable(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(str(x) for x in value)
    if isinstance(value, tuple):
        return list(value)
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple, set, frozenset))


def _as_sequence(value: Any) -> list[Any]:
    return list(value)


def _merge_values(subject: Subject, winner: Any, lower: Any) -> Any:
    """Fold a lower declarer's value into the winning one, per the subject's rule."""
    rule = subject.merge
    if rule is Merge.OVERRIDE:
        return winner
    if rule in {Merge.MIN_WINS, Merge.MAX_WINS}:
        if not (_is_number(winner) and _is_number(lower)):
            raise DeclarationError(
                f"subject {subject.name!r} merges numbers ({rule.value}) and got "
                f"{type(winner).__name__}/{type(lower).__name__}")
        return min(winner, lower) if rule is Merge.MIN_WINS else max(winner, lower)
    if isinstance(winner, bool) and isinstance(lower, bool):
        return (winner and lower) if rule is Merge.NARROW_ONLY else (winner or lower)
    if isinstance(winner, Mapping) and isinstance(lower, Mapping):
        # NARROW_ONLY: a lower declarer may change a key both sides have and may
        # not introduce one. TIGHTEN_ONLY: it may add keys as well.
        out = dict(winner)
        for key, value in lower.items():
            if key in out:
                out[key] = _merge_values(subject, out[key], value)
            elif rule is Merge.TIGHTEN_ONLY:
                out[key] = value
        return out
    if _is_sequence(winner) and _is_sequence(lower):
        top, bottom = _as_sequence(winner), _as_sequence(lower)
        if rule is Merge.NARROW_ONLY:
            keep = {_key(x) for x in bottom}
            return tuple(x for x in top if _key(x) in keep)
        seen: dict[Any, None] = {}
        for item in (*top, *bottom):
            seen.setdefault(_key(item), None)
        by_key = {_key(x): x for x in (*bottom, *top)}
        return tuple(by_key[k] for k in seen)
    raise DeclarationError(
        f"subject {subject.name!r} merges with {rule.value} and cannot combine "
        f"{type(winner).__name__} with {type(lower).__name__}; a scalar subject "
        "that only one party may set should say declarable_by")


def _key(item: Any) -> Any:
    try:
        hash(item)
    except TypeError:
        return repr(item)
    return item


@dataclass(frozen=True)
class Resolution:
    """What a subject resolved to, and what it cost whom."""

    subject: str
    value: Any
    winner: Declarer
    merge: Merge
    contributors: tuple[Declarer, ...] = ()
    overridden: tuple[tuple[Declarer, Any], ...] = ()
    refused: tuple[tuple[Declarer, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "value": _jsonable(self.value),
                "winner": self.winner.value, "merge": self.merge.value,
                "contributors": [d.value for d in self.contributors],
                "overridden": [{"declarer": d.value, "value": _jsonable(v)}
                               for d, v in self.overridden],
                "refused": [{"declarer": d.value, "reason": r} for d, r in self.refused]}


class DeclarationLedger:
    """Every declaration made about one run, and the order between them."""

    def __init__(self, *, mode: RunMode | str = RunMode.ISOLATED,
                 registry: DeclarationRegistry = DEFAULT_REGISTRY) -> None:
        self.mode = RunMode(mode)
        self.registry = registry
        self._declared: list[Declaration] = []
        self._refused: list[tuple[Declaration, str]] = []

    @property
    def order(self) -> tuple[Declarer, ...]:
        return PRECEDENCE[self.mode]

    def rank(self, declarer: Declarer | str) -> int:
        return self.order.index(Declarer(declarer))

    def outranks(self, left: Declarer | str, right: Declarer | str) -> bool:
        return self.rank(left) < self.rank(right)

    # ---- recording
    def declare(self, subject: str, value: Any, declarer: Declarer | str, *,
                note: str = "") -> Declaration:
        """Record a declaration, or refuse it when this declarer may not make it.

        A refusal is kept rather than dropped: ``resolve`` reports it, so an
        algorithm that tried to pick the sealed profile leaves a trace.
        """
        spec = self.registry.subject(subject)
        declaration = Declaration(subject=spec.name, value=value,
                                  declarer=Declarer(declarer), note=note)
        if not spec.allows(declaration.declarer):
            reason = (f"{declaration.declarer.value!r} may not declare "
                      f"{spec.name!r}; it is declared by "
                      + ", ".join(sorted(d.value for d in spec.declarable_by)))
            self._refused.append((declaration, reason))
            raise DeclarationError(reason)
        self._declared.append(declaration)
        return declaration

    def try_declare(self, subject: str, value: Any, declarer: Declarer | str, *,
                    note: str = "") -> str | None:
        """:meth:`declare`, returning the refusal reason instead of raising."""
        try:
            self.declare(subject, value, declarer, note=note)
        except DeclarationError as error:
            return str(error)
        return None

    def declarations(self, subject: str | None = None) -> tuple[Declaration, ...]:
        if subject is None:
            return tuple(self._declared)
        return tuple(d for d in self._declared if d.subject == str(subject))

    def refusals(self) -> tuple[tuple[Declaration, str], ...]:
        return tuple(self._refused)

    # ---- resolving
    def resolve(self, subject: str) -> Resolution:
        """The winning value for *subject*, with every loser recorded."""
        spec = self.registry.subject(subject)
        rows = sorted(self.declarations(spec.name), key=lambda d: self.rank(d.declarer))
        refused = tuple((d.declarer, reason) for d, reason in self._refused
                        if d.subject == spec.name)
        if not rows:
            raise DeclarationError(f"nobody declared {spec.name!r}")
        winner = rows[0]
        value = winner.value
        contributors = [winner.declarer]
        overridden: list[tuple[Declarer, Any]] = []
        for lower in rows[1:]:
            if spec.merge is Merge.OVERRIDE:
                overridden.append((lower.declarer, lower.value))
                continue
            merged = _merge_values(spec, value, lower.value)
            if merged == value and lower.declarer not in contributors:
                overridden.append((lower.declarer, lower.value))
            else:
                contributors.append(lower.declarer)
            value = merged
        return Resolution(subject=spec.name, value=value, winner=winner.declarer,
                          merge=spec.merge, contributors=tuple(contributors),
                          overridden=tuple(overridden), refused=refused)

    def resolve_all(self) -> dict[str, Resolution]:
        return {name: self.resolve(name)
                for name in dict.fromkeys(d.subject for d in self._declared)}

    def effective(self, subject: str, default: Any = None) -> Any:
        try:
            return self.resolve(subject).value
        except DeclarationError:
            return default

    # ---- the invariant, stated once
    def algorithm_overrides(self) -> tuple[str, ...]:
        """Subjects where an algorithm's declaration beat a platform's or a task's.

        Always empty. It is a function rather than a comment so that a new
        subject added with the wrong merge rule fails a test instead of
        shipping.
        """
        out: list[str] = []
        for name, resolution in self.resolve_all().items():
            if resolution.winner is not Declarer.ALGORITHM:
                continue
            higher = {d.declarer for d in self.declarations(name)} & HOST_SIDE
            if higher:
                out.append(name)
        return tuple(out)

    def journal_rows(self) -> list[dict[str, Any]]:
        """Resolution rows for the Monitor trajectory."""
        rows = [r.to_dict() for r in self.resolve_all().values()]
        for declaration, reason in self._refused:
            rows.append({"subject": declaration.subject, "winner": None,
                         "refused": [{"declarer": declaration.declarer.value,
                                      "reason": reason}]})
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "mode": self.mode.value,
                "order": [d.value for d in self.order],
                "declarations": [d.to_dict() for d in self._declared],
                "resolutions": [r.to_dict() for r in self.resolve_all().values()]}


__all__ = [
    "ALL_DECLARERS",
    "DEFAULT_REGISTRY",
    "Declaration",
    "DeclarationError",
    "DeclarationLedger",
    "DeclarationRegistry",
    "Declarer",
    "HOST_SIDE",
    "Merge",
    "PLATFORM_SUBJECTS",
    "PRECEDENCE",
    "Resolution",
    "RunMode",
    "SCHEMA_VERSION",
    "Subject",
    "run_mode",
]
