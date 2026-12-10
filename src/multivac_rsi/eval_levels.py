"""Invocation levels for evaluation: how open, how much, and what else.

"Can the improvement side ask the evaluator cheaply?" is not one question. It
is three axes, and they move independently:

**Openness** -- which set is visible, at what granularity scores come back
(:class:`ScoreGranularity`), and which metrics are public. A profile says what
it is *for* (:class:`ProfilePurpose`: ``train``, ``gate``, ``sealed``).

**Access volume** -- what counts as a *billed* attempt, how many candidates may
be evaluated in one call, how many repeats per task. This is "how much may be
asked", not "how much is shown".

**What the evaluator additionally produces or refuses** -- a certified verdict
against a declared threshold (:func:`certify`), a training-data / evaluation-set
overlap screen (:func:`overlap_screen`), and a refusal to compare results from
two different modes (:func:`cross_mode_refusal`).

Why a separate probe level rather than a bigger budget
------------------------------------------------------

``stop: {mode: attempts, max_attempts: 15}`` is why a population algorithm
cannot run here: it needs hundreds of candidate evaluations. Raising
``max_attempts`` is the wrong fix -- it changes what an official run means. A
probe is a *separate invocation* that is not billed as an attempt, and it is
hemmed in by two constraints that are easy to miss:

* it must not write to the official receipt path, or it contaminates real
  results (:data:`OFFICIAL_RECEIPT_ROOTS` are refused);
* it must not use the sealed profile, or the seal is void.

So a probe binds to the **training** profile. A package that declares no
training profile cannot be probed cheaply until it declares one:
:func:`resolve_probe_profile` refuses by default and only falls back to the
gate profile when the caller opts in, and then it says ``fallback=True`` so the
receipt records that the gate set was probed.

What is already here and is not rebuilt
---------------------------------------

``avg@k`` exists as ``EvalProfile.official_eval.n_attempts``; ``AccessVolume``
defers to it rather than keeping a second number. The per-metric ``public``
flag exists on ``eval_config.MetricGoal``; :meth:`Openness.visible_metrics`
filters with it instead of replacing it. Multiple profiles exist --
``task_package.py``'s ``eval_profiles`` has always been a tuple with ``primary``
just ``[0]``, and the ai4ai plugin already uses ``eval_profiles[1]``
in production as the sealed one. All this feature adds there is a field saying
what each profile is for.

Per-task scores are a per-task-package migration, not a platform switch:
``EvaluationTarget.feedback`` is ``aggregate`` in the published packages, and
:func:`targets_needing_per_task` is how that list is produced rather than
guessed.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable, Mapping, Sequence
from multivac_rsi import legacy_identifiers

SCHEMA_VERSION = "multivac_rsi.eval_levels.v1"

#: Run-directory roots that hold official evaluation receipts. A level that is
#: not billed may not write inside any of them.
OFFICIAL_RECEIPT_ROOTS: tuple[str, ...] = ("heval", "formal_evaluation", "final_evaluation")

#: Where an unbilled probe writes instead.
PROBE_RECEIPT_ROOT = "probe_evaluation"

#: The file a final-protocol label directory holds instead of a receipt when its
#: candidate is byte-identical to a label measured earlier in the same final
#: session: ``{"same_candidate_as": <label>, ...}``. Not named ``*receipt*`` on
#: purpose, so no receipt reader counts it as a second measurement.
SAME_CANDIDATE_FILE = "same_candidate.json"


class EvalLevelError(ValueError):
    """An invocation level that would contaminate results or void a seal."""


class ProfilePurpose(str, enum.Enum):
    """What an evaluation profile is for.

    ``TRAIN`` is the set the improvement side may probe. ``GATE`` is the billed
    set a round is scored on. ``SEALED`` is opened once, at the end, with a
    fingerprint and a replay audit.
    """

    TRAIN = "train"
    GATE = "gate"
    SEALED = "sealed"


class ScoreGranularity(str, enum.Enum):
    """At what granularity a score comes back."""

    PER_TASK = "per_task"
    AGGREGATE = "aggregate"


def profile_purpose(profile: Any, index: int | None = None) -> ProfilePurpose:
    """The purpose a profile declares, or the one its position implies.

    A profile that says nothing falls back to what its position means in the
    one package that relies on it: ``[0]`` is the gate, and any profile after
    it is sealed -- which is what ``eval_profiles[1]`` is already used as in
    production (the ai4ai plugin, whose profiles are
    ``eval/proxy.json`` then ``eval/formal.json``). Nothing becomes a training
    profile by accident; a package has to say so.

    **The fallback is wrong for a package whose later profiles are further
    benchmarks rather than a seal.** ``examples/task_packages/godel_gpqa_drop``
    declares ``["eval/gpqa.json", "eval/drop.json"]``: two tasks, no seal, and
    this function calls the second one sealed. No package declares ``purpose``
    yet, so nothing reads the mislabel today -- but such a package has to
    declare its purposes before any level is bound to it, and
    :func:`sealed_by_position` is how that list is found rather than
    discovered later.
    """
    declared = str(getattr(profile, "purpose", "") or "").strip().lower()
    if declared:
        try:
            return ProfilePurpose(declared)
        except ValueError as exc:
            raise EvalLevelError(
                f"unknown eval profile purpose {declared!r}; expected one of "
                + ", ".join(p.value for p in ProfilePurpose)) from exc
    if index is None or int(index) <= 0:
        return ProfilePurpose.GATE
    return ProfilePurpose.SEALED


def purposes(profiles: Sequence[Any]) -> tuple[ProfilePurpose, ...]:
    return tuple(profile_purpose(p, i) for i, p in enumerate(profiles))


def sealed_by_position(profiles: Sequence[Any]) -> tuple[str, ...]:
    """Profile ids this package would call sealed only because of their index.

    A package with an entry here is relying on the positional fallback. That is
    right when the later profile really is the seal and wrong when it is a
    second benchmark, and only the package can say which -- so this is the list
    of profiles that must declare ``purpose`` before a level is bound to them.
    """
    out: list[str] = []
    for index, profile in enumerate(profiles):
        if index <= 0:
            continue
        if str(getattr(profile, "purpose", "") or "").strip():
            continue
        out.append(str(getattr(profile, "profile_id", "") or f"[{index}]"))
    return tuple(out)


@dataclass(frozen=True)
class ProbeResolution:
    """Which profile a probe runs against, and whether that was a fallback."""

    profile: Any
    index: int
    purpose: ProfilePurpose
    fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"profile_id": str(getattr(self.profile, "profile_id", "") or ""),
                "index": int(self.index), "purpose": self.purpose.value,
                "fallback": bool(self.fallback)}


def resolve_probe_profile(profiles: Sequence[Any], *,
                          allow_gate_fallback: bool = False) -> ProbeResolution:
    """The profile a cheap probe may use. Never the sealed one.

    With no training profile declared this refuses, because the alternative --
    silently probing the gate set -- is an openness change nobody asked for.
    ``allow_gate_fallback=True`` makes that choice explicitly, and the result
    carries ``fallback=True`` so the probe receipt records it.
    """
    if not profiles:
        raise EvalLevelError("no eval profiles to probe")
    found = purposes(profiles)
    for index, purpose in enumerate(found):
        if purpose is ProfilePurpose.TRAIN:
            return ProbeResolution(profile=profiles[index], index=index, purpose=purpose)
    if not allow_gate_fallback:
        raise EvalLevelError(
            "a cheap probe binds to the training profile and this package declares "
            "none; declare one (purpose: train) or ask for the gate fallback "
            "explicitly -- a probe may never use the sealed profile")
    for index, purpose in enumerate(found):
        if purpose is ProfilePurpose.GATE:
            return ProbeResolution(profile=profiles[index], index=index, purpose=purpose,
                                   fallback=True)
    raise EvalLevelError("every profile in this package is sealed; a probe may not use one")


@dataclass(frozen=True)
class Openness:
    """Axis one: what the improvement side gets to see."""

    purpose: ProfilePurpose
    granularity: ScoreGranularity = ScoreGranularity.AGGREGATE
    public_metrics: tuple[str, ...] = ()
    public_diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "purpose", ProfilePurpose(self.purpose))
        object.__setattr__(self, "granularity", ScoreGranularity(self.granularity))
        object.__setattr__(self, "public_metrics", tuple(str(m) for m in self.public_metrics))
        object.__setattr__(self, "public_diagnostics", tuple(str(k) for k in self.public_diagnostics))

    def visible_metrics(self, metrics: Iterable[Any]) -> tuple[str, ...]:
        """Metric ids this level shows, intersected with each metric's own
        ``public`` flag. The flag can only take a metric away, never add one."""
        allowed = set(self.public_metrics)
        out: list[str] = []
        for metric in metrics:
            mid = str(getattr(metric, "id", metric))
            if not bool(getattr(metric, "public", True)):
                continue
            if allowed and mid not in allowed:
                continue
            out.append(mid)
        return tuple(out)

    def visible_diagnostics(self, raw: Mapping[str, Any] | None) -> dict[str, Any]:
        if not isinstance(raw, Mapping) or not self.public_diagnostics:
            return {}
        allowed = set(self.public_diagnostics)
        return {str(k): raw[k] for k in raw if str(k) in allowed}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"purpose": self.purpose.value, "granularity": self.granularity.value,
                               "public_metrics": list(self.public_metrics)}
        if self.public_diagnostics:
            out["public_diagnostics"] = list(self.public_diagnostics)
        return out


@dataclass(frozen=True)
class AccessVolume:
    """Axis two: how much may be asked."""

    billed: bool = True
    max_candidates: int = 1
    repeats_per_task: int | None = None
    max_calls: int | None = None

    def __post_init__(self) -> None:
        if int(self.max_candidates) < 1:
            raise EvalLevelError("max_candidates must be at least 1")
        if self.repeats_per_task is not None and int(self.repeats_per_task) < 1:
            raise EvalLevelError("repeats_per_task must be at least 1 when set")
        if self.max_calls is not None and int(self.max_calls) < 1:
            raise EvalLevelError("max_calls must be at least 1 when set")

    def effective_repeats(self, profile: Any | None = None) -> int:
        """avg@k. Defers to the profile's own ``official_eval.n_attempts``,
        which already exists, unless this level overrides it."""
        if self.repeats_per_task is not None:
            return int(self.repeats_per_task)
        official = getattr(profile, "official_eval", None)
        return max(1, int(getattr(official, "n_attempts", 1) or 1))

    def to_dict(self) -> dict[str, Any]:
        return {"billed": bool(self.billed), "max_candidates": int(self.max_candidates),
                "repeats_per_task": self.repeats_per_task, "max_calls": self.max_calls}


@dataclass(frozen=True)
class EvaluatorProducts:
    """Axis three: what the evaluator additionally produces, or refuses."""

    certify_threshold: bool = False
    overlap_screen: bool = False
    refuse_cross_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"certify_threshold": bool(self.certify_threshold),
                "overlap_screen": bool(self.overlap_screen),
                "refuse_cross_mode": bool(self.refuse_cross_mode)}


def _reject_official_root(receipt_root: str) -> None:
    head = PurePosixPath(str(receipt_root)).parts
    if not head:
        raise EvalLevelError("a level needs a receipt root")
    if head[0] in OFFICIAL_RECEIPT_ROOTS:
        raise EvalLevelError(
            f"{receipt_root!r} is inside the official receipt path; an unbilled "
            "level that writes there contaminates real results")


@dataclass(frozen=True)
class InvocationLevel:
    """One named way of calling the evaluator."""

    name: str
    openness: Openness
    access: AccessVolume = field(default_factory=AccessVolume)
    products: EvaluatorProducts = field(default_factory=EvaluatorProducts)
    receipt_root: str = "heval"
    #: The ``profile_id`` whose instance set scores this level, when that is
    #: not the set this session evaluates. Empty means the session's own set,
    #: which is what every level did before this field existed. A session is
    #: bound to one evaluation target (``EvalBroker.__post_init__`` freezes it
    #: and the backend is negotiated once against it), so naming a second set
    #: here does not re-target anything: it says *another session* performs
    #: this level, and the Broker refuses the binding when no such session was
    #: opened.
    evaluates: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise EvalLevelError("an invocation level needs a name")
        root = str(self.receipt_root).strip().strip("/")
        if not root or ".." in PurePosixPath(root).parts:
            raise EvalLevelError("a level's receipt root must be a plain run-relative path")
        object.__setattr__(self, "receipt_root", root)
        evaluated = str(self.evaluates or "").strip()
        object.__setattr__(self, "evaluates", evaluated)
        if evaluated and self.access.billed:
            raise EvalLevelError(
                "a billed level is scored on the set its own session evaluates; "
                "'evaluates' names a second set, so it is for unbilled levels only")
        if not self.access.billed:
            _reject_official_root(root)
            if self.openness.purpose is ProfilePurpose.SEALED:
                raise EvalLevelError(
                    "an unbilled level may not use the sealed profile; probing a "
                    "sealed set voids the seal")
        if self.openness.purpose is ProfilePurpose.SEALED and not self.access.billed:
            raise EvalLevelError("a sealed invocation is always billed")

    @property
    def billed(self) -> bool:
        return bool(self.access.billed)

    def receipt_dir(self, run_dir, *, label: str = "") -> Any:
        from pathlib import Path
        base = Path(run_dir) / self.receipt_root
        return base / label if label else base

    def to_dict(self) -> dict[str, Any]:
        row = {"schema_version": SCHEMA_VERSION, "name": self.name,
               "openness": self.openness.to_dict(), "access": self.access.to_dict(),
               "products": self.products.to_dict(), "receipt_root": self.receipt_root}
        # Only when named: every receipt already written records a level
        # without this key, and a key that appears on all of them would make
        # the old ones look like they had declared the default.
        if self.evaluates:
            row["evaluates"] = self.evaluates
        return row


#: A cheap probe: the training set, unbilled, many candidates, its own receipts.
PROBE_LEVEL = InvocationLevel(
    name="probe",
    openness=Openness(purpose=ProfilePurpose.TRAIN, granularity=ScoreGranularity.PER_TASK),
    access=AccessVolume(billed=False, max_candidates=64),
    products=EvaluatorProducts(),
    receipt_root=PROBE_RECEIPT_ROOT,
)

#: The billed round score: the gate set, one candidate, official receipts.
GATE_LEVEL = InvocationLevel(
    name="gate",
    openness=Openness(purpose=ProfilePurpose.GATE),
    access=AccessVolume(billed=True, max_candidates=1),
    products=EvaluatorProducts(certify_threshold=True, refuse_cross_mode=True),
    receipt_root="heval",
)

#: The end-of-run sealed evaluation, with the overlap screen on.
SEALED_LEVEL = InvocationLevel(
    name="sealed",
    openness=Openness(purpose=ProfilePurpose.SEALED),
    access=AccessVolume(billed=True, max_candidates=1),
    products=EvaluatorProducts(certify_threshold=True, overlap_screen=True,
                               refuse_cross_mode=True),
    receipt_root="formal_evaluation",
)

BUILTIN_LEVELS: Mapping[str, InvocationLevel] = {
    PROBE_LEVEL.name: PROBE_LEVEL,
    GATE_LEVEL.name: GATE_LEVEL,
    SEALED_LEVEL.name: SEALED_LEVEL,
}

#: Keys :func:`load_invocation_level` acts on. Anything else is refused,
#: because a level setting nobody reads is a setting that is not in force.
KNOWN_LEVEL_KEYS = frozenset({
    "schema_version", "name", "receipt_root", "openness", "access", "products",
    "evaluates"})


def load_invocation_level(raw: Mapping[str, Any]) -> InvocationLevel:
    """Build a level from a mapping, refusing anything the loader ignores."""
    if not isinstance(raw, Mapping):
        raise EvalLevelError("an invocation level is a JSON object")
    unknown = set(raw) - KNOWN_LEVEL_KEYS
    if unknown:
        raise EvalLevelError("level declares what nothing reads: " + ", ".join(sorted(unknown)))
    version = raw.get("schema_version")
    if version is not None and legacy_identifiers.current(str(version)) != SCHEMA_VERSION:
        raise EvalLevelError(f"unsupported eval level schema_version: {version!r}")
    open_raw = dict(raw.get("openness") or {})
    access_raw = dict(raw.get("access") or {})
    products_raw = dict(raw.get("products") or {})
    for label, allowed, given in (
            ("openness", {"purpose", "granularity", "public_metrics", "public_diagnostics"}, open_raw),
            ("access", {"billed", "max_candidates", "repeats_per_task", "max_calls"}, access_raw),
            ("products", {"certify_threshold", "overlap_screen", "refuse_cross_mode"},
             products_raw)):
        extra = set(given) - allowed
        if extra:
            raise EvalLevelError(f"level {label} declares what nothing reads: "
                                 + ", ".join(sorted(extra)))
    return InvocationLevel(
        name=str(raw.get("name") or ""),
        openness=Openness(purpose=ProfilePurpose(str(open_raw.get("purpose") or "gate")),
                          granularity=ScoreGranularity(
                              str(open_raw.get("granularity") or "aggregate")),
                          public_metrics=tuple(str(m) for m in
                                               (open_raw.get("public_metrics") or ())),
                          public_diagnostics=tuple(str(k) for k in
                                                   (open_raw.get("public_diagnostics") or ()))),
        access=AccessVolume(billed=bool(access_raw.get("billed", True)),
                            max_candidates=int(access_raw.get("max_candidates", 1)),
                            repeats_per_task=(int(access_raw["repeats_per_task"])
                                              if access_raw.get("repeats_per_task") else None),
                            max_calls=(int(access_raw["max_calls"])
                                       if access_raw.get("max_calls") else None)),
        products=EvaluatorProducts(
            certify_threshold=bool(products_raw.get("certify_threshold", False)),
            overlap_screen=bool(products_raw.get("overlap_screen", False)),
            refuse_cross_mode=bool(products_raw.get("refuse_cross_mode", False))),
        receipt_root=str(raw.get("receipt_root") or "heval"),
        evaluates=str(raw.get("evaluates") or ""))


# ------------------------------------------------------------- access volume
def billed_attempts(calls: Iterable[Mapping[str, Any]]) -> int:
    """How many of *calls* count against ``max_attempts``.

    A probe is not one. This is the whole point: a population algorithm makes
    hundreds of evaluations and still spends the fifteen attempts the task
    declared.
    """
    total = 0
    for call in calls:
        level = call.get("level")
        if isinstance(level, InvocationLevel):
            billed = level.billed
        elif level in BUILTIN_LEVELS:
            billed = BUILTIN_LEVELS[str(level)].billed
        else:
            billed = bool(call.get("billed", True))
        if billed:
            total += 1
    return total


def candidate_batch_refusal(level: InvocationLevel, count: int) -> str | None:
    """A reason when more candidates are offered in one call than allowed."""
    if int(count) < 1:
        return "a call evaluates at least one candidate"
    if int(count) > int(level.access.max_candidates):
        return (f"level {level.name!r} evaluates at most "
                f"{level.access.max_candidates} candidate(s) per call, got {count}")
    return None


def call_budget_refusal(level: InvocationLevel, calls_made: int) -> str | None:
    """A reason when an unbilled level has still been called too often.

    Unbilled is not free: a probe costs compute, so a level may cap its calls
    without those calls becoming attempts.
    """
    cap = level.access.max_calls
    if cap is None:
        return None
    if int(calls_made) >= int(cap):
        return f"level {level.name!r} allows {cap} call(s) and {calls_made} were made"
    return None


# -------------------------------------------------- what the evaluator adds
@dataclass(frozen=True)
class CertifiedVerdict:
    """A certified verdict against a declared threshold.

    Certification is the evaluator's job. What is *done* about the verdict --
    whether the candidate becomes the next round's starting point -- belongs on
    the experiment-to-observe connection of the loop, not here.
    """

    metric: str
    value: float
    threshold: float
    direction: str
    met: bool
    profile_id: str = ""
    level: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"metric": self.metric, "value": float(self.value),
                "threshold": float(self.threshold), "direction": self.direction,
                "met": bool(self.met), "profile_id": self.profile_id, "level": self.level}


def certify(level: InvocationLevel, *, metric: str, value: float, threshold: float,
            direction: str = "maximize", profile_id: str = "") -> CertifiedVerdict:
    """Certify *value* against *threshold*. Only a level that declares it may."""
    if not level.products.certify_threshold:
        raise EvalLevelError(f"level {level.name!r} does not certify verdicts")
    if direction not in {"maximize", "minimize"}:
        raise EvalLevelError("direction must be maximize or minimize")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvalLevelError("a certified verdict needs a finite score")
    met = value <= threshold if direction == "minimize" else value >= threshold
    return CertifiedVerdict(metric=str(metric), value=float(value), threshold=float(threshold),
                            direction=direction, met=bool(met), profile_id=str(profile_id),
                            level=level.name)


@dataclass(frozen=True)
class OverlapReport:
    """A training-data / evaluation-set overlap screen."""

    overlap: tuple[str, ...]
    train_size: int
    eval_size: int
    checked: bool = True

    @property
    def clean(self) -> bool:
        return self.checked and not self.overlap

    @property
    def rate(self) -> float:
        return len(self.overlap) / self.eval_size if self.eval_size else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"overlap": list(self.overlap), "train_size": int(self.train_size),
                "eval_size": int(self.eval_size), "checked": bool(self.checked),
                "clean": self.clean, "rate": self.rate}


#: The declared evaluator products this build does not perform, and why. Both
#: keys are accepted by :func:`load_invocation_level`, declared by the built-in
#: ``gate`` and ``sealed`` levels and by five published algorithm packages, and
#: passed to nothing: :func:`overlap_screen` and :func:`cross_mode_refusal` are
#: implemented here and have no caller anywhere in the platform or its plugins.
#: (``certify_threshold``, the third product, *is* performed --
#: ``EvalBroker`` calls :func:`certify`.)
#:
#: A run whose level declares an overlap screen has not had one, and the worst
#: version of that is a record which reads as though it had. So the absence is
#: announced rather than implied, by :func:`declared_not_executed`.
NOT_EXECUTED: Mapping[str, str] = {
    "overlap_screen": (
        "deprecated ID-only overlap_screen() is not executed: data-leak prevention is "
        "enforced by content fingerprinting in multivac_rsi.heldout_guard / monitor"),
}


def declared_not_executed(levels: Iterable[Any]) -> tuple[dict[str, Any], ...]:
    """One row per level and declared product that this build does not perform.

    Takes the levels a session actually performs, so that the answer is about
    this run rather than about the catalogue.
    """
    rows: list[dict[str, Any]] = []
    for level in tuple(levels or ()):
        products = getattr(level, "products", None)
        for product, reason in NOT_EXECUTED.items():
            if bool(getattr(products, product, False)):
                rows.append({"level": str(getattr(level, "name", "")), "product": product,
                             "declared": True, "executed": False, "reason": reason})
    return tuple(rows)


def overlap_screen(level: InvocationLevel, *, train_ids: Iterable[str],
                   eval_ids: Iterable[str]) -> OverlapReport:
    """Which evaluation items also appear in the declared training data.

    This unlocks no algorithm; it unlocks believing the number. It screens
    declared ids, so it depends on the training data being a declared
    improvement object -- see ``multivac_rsi.improvement_object``.
    """
    if not level.products.overlap_screen:
        raise EvalLevelError(f"level {level.name!r} does not run an overlap screen")
    train = {str(x) for x in train_ids}
    evaluation = [str(x) for x in eval_ids]
    return OverlapReport(overlap=tuple(sorted({x for x in evaluation if x in train})),
                         train_size=len(train), eval_size=len(evaluation))


def cross_mode_refusal(level: InvocationLevel, left: Mapping[str, Any],
                       right: Mapping[str, Any]) -> str | None:
    """A reason two results may not be compared, or None.

    Two scores are comparable when they came from the same profile, the same
    level and the same isolation mode. Anything else is two different
    measurements wearing one number.
    """
    if not level.products.refuse_cross_mode:
        return None
    for key, label in (("profile_id", "evaluation profile"), ("level", "invocation level"),
                       ("isolation", "isolation mode")):
        a, b = str(left.get(key) or ""), str(right.get(key) or "")
        if a != b:
            return (f"refusing to compare: {label} differs ({a or 'unset'!r} vs "
                    f"{b or 'unset'!r})")
    return None


# ------------------------------------------------------------- granularity
def targets_needing_per_task(targets: Iterable[Any]) -> tuple[str, ...]:
    """Target ids that still report one scalar.

    An algorithm that trades off between tasks (GEPA, and RSIHub's ``gepa``) is
    unusable without per-task scores. Published packages declare
    ``feedback: aggregate``, so turning this on is a migration per task package
    and this function is how that list is produced rather than guessed.
    """
    out: list[str] = []
    for target in targets:
        feedback = str(getattr(target, "feedback", "") or "")
        if feedback != ScoreGranularity.PER_TASK.value:
            out.append(str(getattr(target, "id", "")))
    return tuple(out)


def granularity_refusal(level: InvocationLevel, target: Any) -> str | None:
    """A reason a level cannot serve a target, or None.

    A level that promises per-task scores against a target that reports one
    scalar would hand back a fabricated breakdown.
    """
    if level.openness.granularity is not ScoreGranularity.PER_TASK:
        return None
    feedback = str(getattr(target, "feedback", "") or "")
    if feedback == ScoreGranularity.PER_TASK.value:
        return None
    return (f"level {level.name!r} reports per-task scores and target "
            f"{str(getattr(target, 'id', ''))!r} declares feedback={feedback!r}; "
            "this is a task-package migration, not a platform switch")



_GRANULARITY_RANK: Mapping[str, int] = {
    "none": 0,
    "aggregate": 1,
    "per_task": 2,
    "per_task_traces": 3,
}


def check_algorithm_granularity(
    required_granularity: str | None,
    target_feedback: str | None,
    *,
    algorithm_name: str = "",
) -> str | None:
    """Return a preflight error message if an algorithm requires finer feedback than the target discloses."""
    if not required_granularity:
        return None
    req = str(required_granularity).strip().lower()
    if req not in _GRANULARITY_RANK:
        return f"unknown required feedback granularity {required_granularity!r}"
    actual = str(target_feedback or "aggregate").strip().lower()
    if actual not in _GRANULARITY_RANK:
        return None
    if _GRANULARITY_RANK[actual] < _GRANULARITY_RANK[req]:
        who = f"algorithm {algorithm_name!r}" if algorithm_name else "configured algorithm"
        return (
            f"{who} requires feedback granularity {req!r}, but the evaluation target only "
            f"discloses {actual!r}; configure probe/gate feedback accordingly before launching"
        )
    return None

__all__ = [
    "AccessVolume",
    "BUILTIN_LEVELS",
    "CertifiedVerdict",
    "EvalLevelError",
    "EvaluatorProducts",
    "GATE_LEVEL",
    "InvocationLevel",
    "KNOWN_LEVEL_KEYS",
    "OFFICIAL_RECEIPT_ROOTS",
    "Openness",
    "OverlapReport",
    "PROBE_LEVEL",
    "PROBE_RECEIPT_ROOT",
    "ProbeResolution",
    "ProfilePurpose",
    "SCHEMA_VERSION",
    "SEALED_LEVEL",
    "ScoreGranularity",
    "billed_attempts",
    "call_budget_refusal",
    "candidate_batch_refusal",
    "certify",
    "cross_mode_refusal",
    "check_algorithm_granularity",
    "granularity_refusal",
    "load_invocation_level",
    "overlap_screen",
    "profile_purpose",
    "purposes",
    "resolve_probe_profile",
    "sealed_by_position",
    "targets_needing_per_task",
]
