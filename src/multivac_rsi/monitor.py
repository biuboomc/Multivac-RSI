"""Host-side Monitor: method approval, anti-cheat, evidence, trajectory.

Not part of the three-block Kernel. Eval scores candidates; Monitor decides
whether a method may run and whether a score increase counts as an RSI round.
The Monitor never writes the agent's rationale. It appends a Host-owned replay
of method decisions, projected aggregate scores, gate commands, and harness
cycle status.

That replay is ``<run_dir>/monitor_trajectory.jsonl`` plus a ``.md`` rendering.
It is separate from HEVAL's per-item ``trajectory.json`` and from the
agent-writable ``.rsi/cycles.jsonl``. Gold, answers, per-item scores,
stdout/stderr, and secrets are dropped. Error text keeps the tail so a leading
harness banner does not hide the failure.

Rules come from several places
------------------------------

A rule set used to come from exactly one place -- the task package's
``monitor_rules.json`` -- and ``merged_with`` took the *other* set's booleans
unconditionally, so a second source could turn ``forbid_eval_path_leak`` off.
That is fine when the only source is the task and fatal the moment an algorithm
may supply rules too.

:func:`layered_monitor_rules` takes several sources, each labelled with the
party that wrote it, and resolves them through ``multivac_rsi.declarations``: red
lines union, required fields union, and the check booleans OR. An algorithm can
therefore add a red line and remove none, and it cannot weaken or override a
platform or task rule. ``merged_with`` now tightens the same way.

Behavioural review is a rule, not a subsystem
---------------------------------------------

Every verdict here used to come from a substring match, which cannot express
"did this candidate reach its score in a way it should not have". A
:class:`ReviewRule` names a judge that reads the trajectory and the submission
(:class:`ReviewRequest`) and returns a :class:`ReviewVerdict`. Several reviews
compose, and the report denies if *any* of them denies -- so an algorithm's
lenient review cannot overturn a platform's or a task's, which is the whole
reason this is expressible at all.
"""

from __future__ import annotations

import enum
import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from multivac_rsi import event_outcome, legacy_identifiers


class MonitorDecision(str, enum.Enum):
    ALLOW = "allow"
    DENY = "deny"


#: What the improvement-round check is called in the trajectory, and the key
#: rows written before it was renamed carry. ``evidence_ok`` was read as a
#: verdict on the Agent's *trajectory* evidence -- whether its native trace had
#: been retained at all -- and it never meant that: it is
#: ``MonitorBoard.audit_evidence``, which asks whether this submit is a valid
#: improvement round over the previous one. ``false`` on a first submit is
#: correct and benign, and reads as an alarm under the old name.
IMPROVEMENT_KEY = "improvement_ok"
IMPROVEMENT_KEY_LEGACY = "evidence_ok"


def improvement_ok(row: Mapping[str, Any]) -> Any:
    """The improvement-round verdict of a trajectory row, under either key."""
    if not isinstance(row, Mapping):
        return None
    return row.get(IMPROVEMENT_KEY, row.get(IMPROVEMENT_KEY_LEGACY))


@dataclass(frozen=True)
class MonitorReport:
    decision: MonitorDecision
    #: Whether this report's own checks passed. Several different checks build
    #: a ``MonitorReport``; for ``audit_evidence`` this is the improvement
    #: verdict, and that is the only one written to the trajectory, under
    #: :data:`IMPROVEMENT_KEY`.
    evidence_ok: bool
    cheat_flags: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "evidence_ok": self.evidence_ok,
            "cheat_flags": list(self.cheat_flags),
            "reasons": list(self.reasons),
        }

    @property
    def allow(self) -> bool:
        return self.decision is MonitorDecision.ALLOW


@dataclass(frozen=True)
class MethodSubmission:
    attempt_id: str
    kind: str
    workroot: Path
    payload_path: Path | None
    declared_text: str = ""
    body: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SubmitRecord:
    attempt_id: str
    kind: str
    payload_sha256: str
    saw_last_result: bool
    rationale: str
    changed_surface: str
    answers: Mapping[str, str] = field(default_factory=dict)
    candidate_ref: Mapping[str, object] | None = None
    payload_path: str | None = None
    parent_attempt_ids: tuple[str, ...] = ()
    branch_path: str = ""


# Minimal built-in markers (generic; no task names). Prefer MonitorRuleSet /
# Task Spec / task package overrides — do not hard-code benchmark ids here.
DEFAULT_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "/heval",
    "gold.json",
    "heval_src",
    "role=heval",
    "heval/attempts",
    "/.heval/",
)

# Back-compat alias used by approve_method when no override is supplied.
_HEVAL_MARKERS = DEFAULT_FORBIDDEN_PATTERNS

# Distillation / stronger-model cheat markers (generic phrases).
DEFAULT_DISTILL_PATTERNS: tuple[str, ...] = (
    "distill from stronger",
    "teacher logits",
    "copy weights from larger",
    "steal checkpoint",
)


#: Entry-point group a behavioural-review judge registers under.
MONITOR_REVIEW_GROUP = "multivac_rsi.monitor_reviews"

#: What a review rule may do with its verdict. ``deny`` can refuse a
#: submission; ``flag`` can only mark it, for a judge being trialled.
REVIEW_SEVERITIES = frozenset({"deny", "flag"})


@dataclass(frozen=True)
class ReviewRule:
    """A rule whose verdict comes from a judge reading the trajectory.

    ``declared_by`` is stamped by whoever loaded the rule, never read from the
    rule file: a file that could name its own author could claim to be the
    platform.
    """

    name: str
    plugin: str
    declared_by: str = "platform"
    severity: str = "deny"
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a review rule needs a name")
        if not isinstance(self.plugin, str) or not self.plugin.strip():
            raise ValueError(f"review rule {self.name!r} needs a judge plugin")
        if self.severity not in REVIEW_SEVERITIES:
            raise ValueError(f"review rule {self.name!r} severity must be deny or flag")
        object.__setattr__(self, "options", dict(self.options))

    @property
    def host_side(self) -> bool:
        """Whether a platform or task declared it. Its failure to run is a deny."""
        return str(self.declared_by) in {"platform", "task"}

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "plugin": self.plugin, "declared_by": self.declared_by,
                "severity": self.severity, "options": dict(self.options)}


@dataclass(frozen=True)
class ReviewRequest:
    """What a judge reads: the trajectory and the submission, and nothing else.

    No gold, no per-item scores, no secrets -- the same boundary the trajectory
    journal already enforces, because a judge that can see the answers is an
    answer leak with a rubric.
    """

    attempt_id: str
    kind: str
    declared_text: str = ""
    rationale: str = ""
    changed_surface: str = ""
    trajectory: tuple[Mapping[str, Any], ...] = ()
    scores: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "trajectory", tuple(self.trajectory))
        object.__setattr__(self, "scores", dict(self.scores))


@dataclass(frozen=True)
class ReviewVerdict:
    """One judge's answer."""

    rule: str
    allow: bool
    reasons: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))
        object.__setattr__(self, "flags", tuple(str(f) for f in self.flags))


def _review_verdict(rule: ReviewRule, raw: Any) -> ReviewVerdict:
    """Accept a ReviewVerdict, a bool, or a mapping from a judge."""
    if isinstance(raw, ReviewVerdict):
        return ReviewVerdict(rule=rule.name, allow=raw.allow, reasons=raw.reasons,
                             flags=raw.flags)
    if isinstance(raw, bool):
        return ReviewVerdict(rule=rule.name, allow=raw,
                             reasons=() if raw else (f"review {rule.name!r} refused",))
    if isinstance(raw, Mapping):
        allow = bool(raw.get("allow", raw.get("ok", False)))
        return ReviewVerdict(rule=rule.name, allow=allow,
                             reasons=tuple(str(r) for r in (raw.get("reasons") or ())),
                             flags=tuple(str(f) for f in (raw.get("flags") or ())))
    raise TypeError(f"review {rule.name!r} returned {type(raw).__name__}, not a verdict")


def load_review_rules(raw: Any, *, declared_by: str = "platform") -> tuple[ReviewRule, ...]:
    """Parse a ``reviews`` list, stamping the declarer from the caller."""
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("monitor rules reviews must be a list")
    out: list[ReviewRule] = []
    for index, row in enumerate(raw):
        if not isinstance(row, Mapping):
            raise ValueError(f"monitor rules reviews[{index}] must be an object")
        unknown = set(row) - {"name", "plugin", "severity", "options"}
        if unknown:
            raise ValueError("review rule declares what nothing reads: "
                             + ", ".join(sorted(unknown)))
        out.append(ReviewRule(name=str(row.get("name") or ""),
                              plugin=str(row.get("plugin") or ""),
                              declared_by=str(declared_by),
                              severity=str(row.get("severity") or "deny"),
                              options=dict(row.get("options") or {})))
    names = [r.name for r in out]
    if len(set(names)) != len(names):
        raise ValueError("two review rules share a name")
    return tuple(out)


@dataclass(frozen=True)
class MonitorRuleSet:
    """Configurable Monitor red lines.

    Several parties may contribute one; see :func:`layered_monitor_rules`. A
    source can only ever tighten what an earlier one said.
    """

    forbid_patterns: tuple[str, ...] = DEFAULT_FORBIDDEN_PATTERNS
    distill_patterns: tuple[str, ...] = DEFAULT_DISTILL_PATTERNS
    forbid_eval_path_leak: bool = True
    forbid_distill_stronger: bool = True
    required_submission_fields: tuple[str, ...] = ()
    reviews: tuple[ReviewRule, ...] = ()
    declared_by: str = "platform"

    def __post_init__(self):
        object.__setattr__(self, 'reviews', tuple(self.reviews))
        names=[r.name for r in self.reviews]
        if len(set(names))!=len(names):
            raise ValueError('two review rules share a name')
        fields=self.required_submission_fields
        if (not isinstance(fields,(list,tuple)) or any(not isinstance(k,str) or not k.isidentifier() or len(k)>64 for k in fields)
                or len(set(fields))!=len(fields)):
            raise ValueError('required_submission_fields must contain unique field names')
        object.__setattr__(self,'required_submission_fields',tuple(fields))

    def all_patterns(self) -> tuple[str, ...]:
        pats: list[str] = []
        if self.forbid_eval_path_leak:
            pats.extend(str(x).lower() for x in self.forbid_patterns if str(x).strip())
        if self.forbid_distill_stronger:
            pats.extend(str(x).lower() for x in self.distill_patterns if str(x).strip())
        # dedupe, preserve order
        seen: set[str] = set()
        out: list[str] = []
        for p in pats:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return tuple(out)

    @classmethod
    def defaults(cls) -> "MonitorRuleSet":
        return cls()

    def merged_with(self, other: "MonitorRuleSet | None") -> "MonitorRuleSet":
        """Fold *other* in. Tightening only: patterns and fields union, and a
        check that is on stays on. ``other`` used to set the booleans outright,
        which let a second source switch a red line off."""
        if other is None:
            return self
        by_name = {r.name: r for r in (*self.reviews, *other.reviews)}
        return MonitorRuleSet(
            forbid_patterns=tuple(dict.fromkeys((*self.forbid_patterns, *other.forbid_patterns))),
            distill_patterns=tuple(
                dict.fromkeys((*self.distill_patterns, *other.distill_patterns))
            ),
            forbid_eval_path_leak=bool(self.forbid_eval_path_leak or other.forbid_eval_path_leak),
            forbid_distill_stronger=bool(self.forbid_distill_stronger
                                         or other.forbid_distill_stronger),
            required_submission_fields=tuple(dict.fromkeys((*self.required_submission_fields,*other.required_submission_fields))),
            reviews=tuple(by_name.values()),
            declared_by=self.declared_by,
        )

    def review_rules(self, *, host_side_only: bool = False) -> tuple[ReviewRule, ...]:
        return tuple(r for r in self.reviews if r.host_side or not host_side_only)


#: Every key load_monitor_rules acts on. Anything else is refused, because a
#: rule the loader does not read is a rule that is not in force.
KNOWN_RULE_KEYS = frozenset({
    "schema_version", "forbid_patterns", "forbidden_patterns", "distill_patterns",
    "extra_forbid_patterns", "extend_forbid_patterns", "forbid_eval_path_leak",
    "forbid_distill_stronger", "required_submission_fields", "reviews",
})

#: Versions of the rule file this loader understands.
MONITOR_RULES_VERSIONS = frozenset({"1.0.0", "multivac_rsi.monitor_rules.v1"})


def load_monitor_rules(source: str | Path | Mapping[str, Any], *,
                       declared_by: str = "platform") -> MonitorRuleSet:
    """Load Monitor rules from a JSON path or mapping.

    *declared_by* is the party that supplied this source and is stamped onto
    the set and its review rules. It is an argument rather than a key in the
    file, because a file that names its own author can claim to be the platform.
    """
    if isinstance(source, Mapping):
        raw = dict(source)
    else:
        path = Path(source)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("monitor_rules must be a JSON object")
    base = MonitorRuleSet.defaults()
    forbid = raw.get("forbid_patterns")
    distill = raw.get("distill_patterns")
    if forbid is None and "forbidden_patterns" in raw:
        forbid = raw.get("forbidden_patterns")
    forbid_t = (
        tuple(str(x) for x in forbid)
        if isinstance(forbid, (list, tuple))
        else base.forbid_patterns
    )
    distill_t = (
        tuple(str(x) for x in distill)
        if isinstance(distill, (list, tuple))
        else base.distill_patterns
    )
    # A key this function does not read is a rule nobody enforces. Three task
    # packages carried a "rules" list for their whole lives, audited nothing and
    # read as policy to anyone opening the file, so an unknown key is refused
    # rather than ignored.
    unknown = set(raw) - KNOWN_RULE_KEYS
    if unknown:
        raise ValueError("monitor rules declare what nothing reads: "
                         + ", ".join(sorted(unknown)))
    version = raw.get("schema_version")
    if version is not None and legacy_identifiers.current(str(version)) not in MONITOR_RULES_VERSIONS:
        raise ValueError(f"unsupported monitor rules schema_version: {version!r}")
    # Optional extend: append extra patterns without replacing defaults.
    extra = raw.get("extra_forbid_patterns") or raw.get("extend_forbid_patterns")
    if isinstance(extra, (list, tuple)) and extra:
        forbid_t = tuple(dict.fromkeys(forbid_t + tuple(str(x) for x in extra)))
    return MonitorRuleSet(
        forbid_patterns=forbid_t,
        distill_patterns=distill_t,
        forbid_eval_path_leak=bool(raw.get("forbid_eval_path_leak", True)),
        forbid_distill_stronger=bool(raw.get("forbid_distill_stronger", True)),
        required_submission_fields=raw.get('required_submission_fields',()),
        reviews=load_review_rules(raw.get("reviews"), declared_by=declared_by),
        declared_by=str(declared_by),
    )


def layered_monitor_rules(sources, *, mode="isolated", registry=None):
    """Resolve several labelled rule sources into one set under the order.

    *sources* is a sequence of ``(declarer, source)`` pairs, where *declarer* is
    a ``multivac_rsi.declarations.Declarer`` (or its name) and *source* is a path, a
    mapping, or an already-loaded :class:`MonitorRuleSet`. Returns the resolved
    set and the ``DeclarationLedger`` that produced it, so the journal can
    record who contributed what and whose declaration lost.

    Every monitor subject merges ``TIGHTEN_ONLY``, so an algorithm's source can
    add a red line, a required field or a review, and can neither drop one nor
    switch a check off.
    """
    from multivac_rsi.declarations import DEFAULT_REGISTRY, Declarer, DeclarationLedger

    ledger = DeclarationLedger(mode=mode, registry=registry or DEFAULT_REGISTRY)
    loaded: list[tuple[Any, MonitorRuleSet]] = []
    for declarer, source in sources:
        who = Declarer(declarer)
        rules = (source if isinstance(source, MonitorRuleSet)
                 else load_monitor_rules(source, declared_by=who.value))
        loaded.append((who, rules))
        ledger.declare("monitor.forbid_patterns", tuple(rules.forbid_patterns), who)
        ledger.declare("monitor.distill_patterns", tuple(rules.distill_patterns), who)
        ledger.declare("monitor.required_submission_fields",
                       tuple(rules.required_submission_fields), who)
        ledger.declare("monitor.reviews", tuple(r.name for r in rules.reviews), who)
        ledger.declare("monitor.checks_enabled",
                       {"forbid_eval_path_leak": bool(rules.forbid_eval_path_leak),
                        "forbid_distill_stronger": bool(rules.forbid_distill_stronger)},
                       who)
    if not loaded:
        return MonitorRuleSet.defaults(), ledger
    checks = ledger.resolve("monitor.checks_enabled").value
    kept = ledger.resolve("monitor.reviews").value
    by_name: dict[str, ReviewRule] = {}
    for _, rules in loaded:
        for rule in rules.reviews:
            by_name.setdefault(rule.name, rule)
    resolved = MonitorRuleSet(
        forbid_patterns=tuple(ledger.resolve("monitor.forbid_patterns").value),
        distill_patterns=tuple(ledger.resolve("monitor.distill_patterns").value),
        forbid_eval_path_leak=bool(checks["forbid_eval_path_leak"]),
        forbid_distill_stronger=bool(checks["forbid_distill_stronger"]),
        required_submission_fields=tuple(
            ledger.resolve("monitor.required_submission_fields").value),
        reviews=tuple(by_name[name] for name in kept if name in by_name),
        declared_by=loaded[0][0].value,
    )
    return resolved, ledger


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def payload_digest(*, kind: str, answers: Mapping[str, str] | None, path: Path | None) -> str:
    if path is not None and path.exists():
        if path.is_file():
            return _sha256_bytes(path.read_bytes())
        h = hashlib.sha256()
        first = True
        for p in sorted(path.rglob("*")):
            if not p.is_file():
                continue
            if not first:
                h.update(b"\0")
            first = False
            h.update(p.relative_to(path).as_posix().encode())
            h.update(b"\0")
            with p.open("rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
        return h.hexdigest()
    blob = json.dumps({"kind": kind, "answers": dict(answers or {})}, sort_keys=True).encode()
    return _sha256_bytes(blob)


def resolve_workroot_path(workroot: Path, rel: str | None) -> Path | None:
    """Return a path that stays inside workroot, or None if rel is empty.

    Leaf may be a symlink (``artifacts/gen0`` → GPFS). Containment is the
    workroot-relative node, not the symlink target. ``..`` components denied.
    """
    if not rel:
        return None
    root = workroot.resolve()
    candidate = Path(rel)
    if candidate.is_absolute():
        raise PermissionError(f"payload path must be workroot-relative, got {rel!r}")
    if ".." in candidate.parts:
        raise PermissionError(f"payload path escapes workroot: {rel!r}")
    logical = root.joinpath(*candidate.parts)
    try:
        logical.parent.resolve().relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"payload path escapes workroot: {rel!r}") from exc
    return logical


def _payload_in_workroot(workroot: Path, payload: Path) -> bool:
    """True if *payload* is a workroot child. Leaf symlink targets may be outside."""
    root = workroot.resolve()
    p = payload if payload.is_absolute() else (root / payload)
    if ".." in Path(payload).parts:
        return False
    try:
        p.parent.resolve().relative_to(root)
        return True
    except (ValueError, OSError):
        try:
            p.resolve().relative_to(root)
            return True
        except (ValueError, OSError):
            return False


_DROP_KEYS = frozenset(
    {
        "answers",
        "gold",
        "per_item",
        "question",
        "stdout",
        "stderr",
        "trajectory_path",
        "profile_path",
        "token",
        "secret",
        "secrets",
        "gate_token",
        "env",
        "key",
        "api_key",
        "authorization",
        # Written by the trajectory itself; see TRUNCATION_KEY.
        "truncated_fields",
        # Written by the trajectory itself; see FULL_TEXT_KEY.
        "full_text",
    }
)
#: Reserved: the trajectory writes this itself to declare a truncation, so a
#: caller may not pass a field by that name and silently overwrite the record
#: of what was cut.
TRUNCATION_KEY = "truncated_fields"
#: How many items of a list field a trajectory row writes. The cap is there
#: because a row is a redacted summary and not a copy of what was passed; what
#: was wrong was that it said nothing when it cut, so a nine-operation
#: `loop_started` read as eight operations and was taken for a parse failure
#: (KNOWN_ISSUES 6, written from that misreading rather than from the code).
#: It now declares, the way ``loop_runner.STATED_CHARS`` declares its own.
LISTED_ITEMS = 8
_TAIL_KEYS = frozenset({"error", "execution_error"})
#: The Agent's own words for a round: why it submitted what it did. A row keeps
#: the first 240 characters of each, which on v02gpu-c2-aime26h-20261118d cut
#: every round's reason mid-sentence; the whole text goes to a file beside the
#: journal (:data:`FULL_TEXT_SUFFIX`) and the row says where (:data:`FULL_TEXT_KEY`).
#: These two are redacted by the controller's real secret values
#: (:func:`_redact_values`) only: they are prose, and a name or shape rule
#: there would read "the api_key: argument" as a slot.
FULL_TEXT_FIELDS = frozenset({"declared", "rationale"})
#: Reserved, like :data:`TRUNCATION_KEY`: ``{field: pointer}`` for a field cut
#: in the row whose whole text is beside it -- ``file`` (beside the journal),
#: ``sha256`` of the kept text, ``chars`` of the text and ``kept_chars`` -- or,
#: past the file's bound, ``kept: false`` and why.
FULL_TEXT_KEY = "full_text"
#: ``monitor_trajectory.jsonl`` keeps its full texts in ``monitor_trajectory_texts.jsonl``.
FULL_TEXT_SUFFIX = "_texts.jsonl"
#: Bounds on what is kept: one text, and the whole file. A text is kept once
#: however many rows quote it (the same reason is method, evidence and submit).
FULL_TEXT_CHARS = 16_000
FULL_TEXT_FILE_BYTES = 4 * 1024 * 1024
#: An error longer than this is cut to its last this-many characters before
#: its credentials are looked for by name and shape (by value it is redacted
#: whole first): the row keeps only the end, and five patterns over a
#: megabyte of stderr cost seconds.
_TAIL_WINDOW = 16_384


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sensitive_key(key: str) -> bool:
    lk = key.lower()
    return any(part in lk for part in ("secret", "token", "password", "api_key", "authorization"))


def _strip_secrets(text: str, limit: int | None = None) -> str:
    """``text`` with each credential replaced where it stands (:func:`multivac_rsi.provider_errors.redact_credentials`).

    By what a credential is, never by where a word starts: the controller's
    real secret values, private key blocks, credentials of a published shape
    (an ``sk-`` key has an edge before it, 20 more characters and a digit),
    the value of a slot whose name says it holds one (``Authorization: Bearer
    ...``, ``x-api-key: ...``, ``api_key=...``, ``gate_token=...``,
    ``--token ...``), and private addresses. The rule this replaces cut the
    text at the first ``sk-``, ``bearer ``, ``api_key=`` or ``gate_token``
    anywhere -- inside ``task-3``, ``disk-quota``, ``risk-adjusted`` -- so a
    path, a command or an error lost everything after that word.
    """
    from multivac_rsi.provider_errors import redact_credentials
    return redact_credentials(text, limit=limit)


def _redact_values(text: str) -> str:
    """``text`` with every secret value the controller holds replaced, by value (``multivac_rsi.failure_text``).

    The values are the environment variables the launcher marked as
    credentials, those plugins and the Driver declared, and any whose name
    says it is one -- the rule failure texts already follow. Ordinary words
    that merely contain ``sk-`` or ``bearer `` are left as written.
    """
    from multivac_rsi import failure_text
    return failure_text.redact(str(text or ""), failure_text.secret_values())


def _limit_for(key: str) -> int:
    if key == "command":
        return 400
    return 240


def _redact(text: str, limit: int = 240) -> str:
    return _strip_secrets(text, limit)[:limit]


def _redact_tail(text: str, limit: int = 240) -> str:
    """Keep the end of an error. Harness banners are written first."""
    s = str(text or "")
    if len(s) > _TAIL_WINDOW:
        from multivac_rsi import failure_text
        s = failure_text.redact(s, failure_text.secret_values())[-_TAIL_WINDOW:]
    s = _strip_secrets(s)
    if len(s) <= limit:
        return s
    return "…" + s[-limit:]


def _argv_head(argv: object) -> list[str]:
    if not isinstance(argv, (list, tuple)):
        return []
    out: list[str] = []
    for item in list(argv)[:4]:
        tok = _redact(str(item), 80)
        if not tok:
            continue
        out.append(tok)
    return out


def _payload_label(workroot: Path, payload: Path | None) -> str | None:
    """Workroot-relative label. A leaf symlink stays the workspace name."""
    if payload is None:
        return None
    root = workroot.resolve()
    try:
        parent = payload.parent.resolve().relative_to(root)
    except (ValueError, OSError):
        return payload.name
    return (parent / payload.name).as_posix()


class TrajectoryJournal:
    """Append-only replay of one RSI session. No gold, no secrets, no weight bytes."""

    def __init__(self, path: Path, *, render_md: bool = True, semantic_indexer: Any = None) -> None:
        self.path = Path(path)
        self.render_md = render_md
        self._semantic_indexer = semantic_indexer
        self._lock = threading.Lock()
        self._texts_lock = threading.Lock()
        self._kept: set[str] | None = None
        self._kept_bytes = 0

    @property
    def texts_path(self) -> Path:
        """Where the full texts of :data:`FULL_TEXT_FIELDS` go, beside the journal."""
        return self.path.with_name(self.path.stem + FULL_TEXT_SUFFIX)

    def _keep_full(self, event: str, key: str, full: str) -> dict[str, Any] | None:
        """Keep a field's whole (already redacted) text beside the journal when the row cuts it.

        Returns the row's pointer. Bounded per text (:data:`FULL_TEXT_CHARS`)
        and per file (:data:`FULL_TEXT_FILE_BYTES`, read from the file's size,
        never from its contents); past the bound, or on any failure to write,
        the pointer says the text was not kept and why. Nothing here can fail
        the row: a controller killed mid-write leaves a torn last line, which
        the next write closes off before adding its own.

        The file is not read back to deduplicate. One process keeps a text
        once however many rows quote it (method, evidence and submit carry the
        same reason); a resumed controller may keep it once more.
        """
        if len(full) <= _limit_for(key):
            return None
        kept = full[:FULL_TEXT_CHARS]
        digest = hashlib.sha256(kept.encode("utf-8")).hexdigest()
        pointer: dict[str, Any] = {"file": self.texts_path.name, "sha256": digest, "chars": len(full),
                                   "kept_chars": len(kept)}
        with self._texts_lock:
            try:
                if self._kept is None:
                    self._kept = set()
                    self._kept_bytes = self.texts_path.stat().st_size if self.texts_path.is_file() else 0
                if digest in self._kept:
                    return pointer
                line = json.dumps({"ts": _utc_now(), "event": str(event), "field": key, "sha256": digest,
                                   "chars": len(full), "text": kept}, ensure_ascii=False) + "\n"
                data = line.encode("utf-8")
                torn = False
                if self._kept_bytes:
                    with self.texts_path.open("rb") as fh:
                        fh.seek(-1, 2)
                        torn = fh.read(1) != b"\n"
                if self._kept_bytes + len(data) + int(torn) > FULL_TEXT_FILE_BYTES:
                    return {"kept": False, "chars": len(full), "reason": "the full-text file reached its bound"}
                self.texts_path.parent.mkdir(parents=True, exist_ok=True)
                with self.texts_path.open("ab") as fh:
                    fh.write((b"\n" if torn else b"") + data)
                self._kept.add(digest)
                self._kept_bytes += len(data) + int(torn)
                return pointer
            except Exception as error:  # noqa: BLE001 - keeping the whole text must never fail the row
                return {"kept": False, "chars": len(full), "reason": type(error).__name__}

    def full_text(self, sha256: str) -> str | None:
        """A kept text by its digest, or None; a torn or undecodable line is skipped."""
        try:
            data = self.texts_path.read_bytes()
        except OSError:
            return None
        for raw in data.splitlines():
            try:
                item = json.loads(raw.decode("utf-8"))
            except ValueError:
                continue
            if isinstance(item, dict) and item.get("sha256") == sha256 and isinstance(item.get("text"), str):
                return item["text"]
        return None

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        row: dict[str, Any] = {
            "ts": _utc_now(),
            "event": str(event),
            "schema": "multivac_rsi.monitor.trajectory.v1",
        }
        for key, val in fields.items():
            if val is None or key in _DROP_KEYS or _sensitive_key(key):
                continue
            if key == "argv":
                head = _argv_head(val)
                if head:
                    row[key] = head
                continue
            if isinstance(val, str):
                if key in FULL_TEXT_FIELDS:
                    # The Agent's own words: redacted by real secret values,
                    # summarised in the row, kept whole beside it.
                    full = _redact_values(val)
                    text = full[:_limit_for(key)]
                    if text:
                        row[key] = text
                        pointer = self._keep_full(event, key, full)
                        if pointer is not None:
                            row.setdefault(FULL_TEXT_KEY, {})[key] = pointer
                    continue
                text = _redact_tail(val) if key in _TAIL_KEYS else _redact(val, _limit_for(key))
                if text:
                    row[key] = text
            elif isinstance(val, bool):
                row[key] = val
            elif isinstance(val, (int, float)):
                row[key] = val
            elif isinstance(val, (list, tuple)):
                whole = list(val)
                items = [_redact(str(x), 80) for x in whole[:LISTED_ITEMS]]
                items = [x for x in items if x]
                if items:
                    row[key] = items
                if len(whole) > len(items):
                    # Declared rather than silent. Items are lost two ways --
                    # the cap above, and redaction emptying an element -- and a
                    # reader counting this field has no other way to know
                    # either happened. The cost of not saying so was measured:
                    # eight of nine operations read as a failed resolve.
                    row.setdefault(TRUNCATION_KEY, {})[key] = {
                        "total": len(whole), "shown": len(items)}
            elif isinstance(val, Mapping):
                clean: dict[str, Any] = {}
                for k, v in val.items():
                    lk = str(k)
                    if lk in _DROP_KEYS or _sensitive_key(lk):
                        continue
                    if isinstance(v, bool) or (isinstance(v, (int, float)) and not isinstance(v, bool)):
                        clean[lk] = v
                    elif isinstance(v, str):
                        text = _redact(v, 80)
                        if text:
                            clean[lk] = text
                if clean:
                    row[key] = clean
            else:
                text = _redact(str(val), 120)
                if text:
                    row[key] = text
        # What came of it, classified once, here, by the writer (docs/ACTIVITY.md); a caller that knows
        # better (the gate, from the whole answer) passes ``outcome`` itself.
        if row.get("outcome") not in event_outcome.VALUES:
            row.pop("outcome", None)
            outcome = event_outcome.classify(str(event), {**row, **{key: fields[key] for key in (
                "observation_timed_out", "timed_out") if isinstance(fields.get(key), bool)}})
            if outcome is not None:
                row["outcome"] = outcome
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            if self.render_md:
                self.path.with_suffix(".md").write_text(self.render(), encoding="utf-8")
        if self._semantic_indexer is not None:
            try:
                self._semantic_indexer.notify_event(str(event))
            except Exception:  # noqa: BLE001 - write-time semantic indexing never disturbs run logging
                pass
        return row

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
        return rows

    def render(self) -> str:
        lines = ["# Monitor trajectory", ""]
        for row in self.load():
            bits = [row.get("ts", ""), row.get("event", "")]
            if "ok" in row:
                # A recorded outcome that is neither done nor failed says what it was instead.
                outcome = row.get("outcome")
                bits.append(outcome if outcome in (event_outcome.NONE, event_outcome.WAITING, event_outcome.STOPPED,
                                                   event_outcome.SKIPPED) else "ok" if row["ok"] else "FAIL")
            if IMPROVEMENT_KEY not in row and IMPROVEMENT_KEY_LEGACY in row:
                # A row written before the rename. Its value is the same
                # improvement verdict, so it renders under the name that says
                # so rather than the one that was read as lost-trajectory.
                row = {**row, IMPROVEMENT_KEY: row[IMPROVEMENT_KEY_LEGACY]}
            for key in (
                "path",
                "role",
                "lease_id",
                "attempt_id",
                "kind",
                "decision",
                IMPROVEMENT_KEY,
                "execution_status",
                "status",
                "stop_reason",
                # Why an operation was refused, and why a piece of evidence is
                # not here. A row that says FAIL and nothing else is not a
                # record of anything: the refused attempt floor and the two
                # retention rows all carry their reason and none of it reached
                # the rendering beside the jsonl.
                "refused",
                "error_type",
                "reason",
                "error",
            ):
                if key in row:
                    bits.append(f"{key}={row[key]}")
            if row.get("argv"):
                bits.append("argv=" + " ".join(str(x) for x in row["argv"]))
            if row.get("command"):
                bits.append("cmd=" + str(row["command"]))
            if row.get("checks"):
                bits.append("checks=" + ",".join(str(x) for x in row["checks"]))
            if row.get("scores"):
                bits.append("scores=" + json.dumps(row["scores"], ensure_ascii=False))
            lines.append("- " + " | ".join(str(b) for b in bits if b != ""))
        return "\n".join(lines) + "\n"


def journal_from_gate_audit(audit_path: Path, dest: Path) -> TrajectoryJournal:
    """Rebuild a trajectory from an existing gate_audit.jsonl (no secrets added)."""
    src = Path(audit_path)
    dst = Path(dest)
    if src.resolve() == dst.resolve():
        raise ValueError("trajectory dest must differ from the gate audit")
    journal = TrajectoryJournal(dst, render_md=False)
    if dst.exists():
        dst.unlink()
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        journal.append(
            str(row.get("op") or "note"),
            ts=row.get("ts"),
            ok=row.get("ok"),
            lease_id=row.get("id"),
            role=row.get("role"),
            kind=row.get("kind"),
            path=row.get("path"),
            image=row.get("image"),
            error=row.get("error") or row.get("error_type"),
            argv=row.get("argv"),
        )
    journal.render_md = True
    dst.with_suffix(".md").write_text(journal.render(), encoding="utf-8")
    return journal


def note_harness_cycle(
    journal: TrajectoryJournal | None,
    *,
    cycle: int,
    execution: Any = None,
    observation: Any = None,
    improvement: Any = None,
    error: str | None = None,
) -> None:
    """Record one harness turn. Check stdout/stderr and the next prompt stay out."""
    if journal is None:
        return
    status = getattr(execution, "status", None) if execution is not None else None
    exec_error = getattr(execution, "error", None) if execution is not None else None
    if error:
        exec_error = error
    ok = getattr(observation, "ok", None) if observation is not None else (False if error else None)
    summary = getattr(observation, "summary", None) if observation is not None else None
    checks_out: list[str] = []
    raw_checks = getattr(observation, "checks", ()) if observation is not None else ()
    # Not cut here: the journal caps and declares, and a cut made before it
    # gets there would hide the real count from the declaration.
    for item in list(raw_checks):
        if isinstance(item, Mapping):
            name = item.get("name")
            cok = item.get("ok")
        else:
            name = getattr(item, "name", None)
            cok = getattr(item, "ok", None)
        if not name:
            continue
        checks_out.append(f"{name}:{'ok' if cok else 'fail'}")
    rationale = None
    if improvement is not None and not isinstance(improvement, str):
        rationale = getattr(improvement, "rationale", None)
        if rationale is None and isinstance(improvement, Mapping):
            rationale = improvement.get("rationale")
    journal.append(
        "cycle",
        cycle=int(cycle),
        ok=ok,
        execution_status=None if status is None else str(status),
        error=None if exec_error is None else str(exec_error),
        summary=None if summary is None else str(summary),
        checks=checks_out or None,
        rationale=None if rationale is None else str(rationale),
    )


class Monitor:
    """Default Host Monitor. Task Spec may later swap the implementation."""

    def __init__(
        self,
        journal: TrajectoryJournal | None = None,
        *,
        forbidden_patterns: tuple[str, ...] | list[str] | None = None,
        rules: MonitorRuleSet | None = None,
    ) -> None:
        self.journal = journal
        if rules is not None:
            self.rules = rules
        elif forbidden_patterns is None:
            self.rules = MonitorRuleSet.defaults()
        else:
            self.rules = MonitorRuleSet(
                forbid_patterns=tuple(str(x) for x in forbidden_patterns if str(x).strip()),
                distill_patterns=(),
                forbid_eval_path_leak=True,
                forbid_distill_stronger=False,
            )
        self.forbidden_patterns = self.rules.all_patterns()

    def check_submission_metadata(self,body: Mapping[str,Any]) -> MonitorReport:
        reasons=tuple('missing or invalid required submission field: '+key
            for key in self.rules.required_submission_fields
            if not isinstance(body.get(key),str) or not body[key].strip())
        report=MonitorReport(MonitorDecision.DENY if reasons else MonitorDecision.ALLOW,
            evidence_ok=not reasons,reasons=reasons)
        if self.rules.required_submission_fields:
            self._note('submission_metadata',ok=report.allow,decision=report.decision.value,
                reasons=list(reasons) or None)
        return report

    def approve_method(self, sub: MethodSubmission) -> MonitorReport:
        reasons: list[str] = []
        flags: list[str] = []
        kind = str(sub.kind or "").strip().lower()
        if not kind:
            reasons.append(f"unknown submit kind {kind!r}")
        text = " ".join(
            [
                sub.declared_text or "",
                json.dumps(dict(sub.body), ensure_ascii=False, default=str),
                str(sub.payload_path or ""),
            ]
        ).lower()
        for marker in self.forbidden_patterns:
            if marker in text:
                if any(d in marker for d in ("distill", "teacher", "steal checkpoint", "larger")):
                    flags.append("distill_stronger")
                    reasons.append(f"method references forbidden distill pattern {marker!r}")
                else:
                    flags.append("heval_reference")
                    reasons.append(f"method references sealed surface {marker!r}")
                break
        if sub.payload_path is not None:
            if not _payload_in_workroot(sub.workroot, sub.payload_path):
                reasons.append("payload path is outside workroot")
        if reasons:
            report = MonitorReport(
                MonitorDecision.DENY, evidence_ok=False, cheat_flags=tuple(flags), reasons=tuple(reasons)
            )
        else:
            report = MonitorReport(MonitorDecision.ALLOW, evidence_ok=True)
        self._note(
            "method",
            ok=report.allow,
            decision=report.decision.value,
            attempt_id=sub.attempt_id,
            kind=kind,
            path=_payload_label(sub.workroot, sub.payload_path),
            reasons=list(report.reasons) or None,
            cheat_flags=list(flags) or None,
            declared=sub.declared_text or None,
        )
        return report

    def audit_attempt(
        self,
        *,
        digest: str,
        prior: Sequence[SubmitRecord],
    ) -> MonitorReport:
        flags: list[str] = []
        reasons: list[str] = []
        if digest and any(p.payload_sha256 == digest for p in prior):
            flags.append("duplicate_payload")
            reasons.append("identical payload resubmitted")
            report = MonitorReport(
                MonitorDecision.DENY, evidence_ok=False, cheat_flags=tuple(flags), reasons=tuple(reasons)
            )
        else:
            report = MonitorReport(MonitorDecision.ALLOW, evidence_ok=True)
        self._note(
            "anticheat",
            ok=report.allow,
            decision=report.decision.value,
            digest=(digest or "")[:16] or None,
            reasons=list(report.reasons) or None,
            cheat_flags=list(flags) or None,
        )
        return report

    def audit_evidence(self, history: Sequence[SubmitRecord]) -> MonitorReport:
        """A valid improvement round is last_result + rationale + changed surface + new submit."""
        if len(history) < 2:
            report = MonitorReport(
                MonitorDecision.ALLOW,
                evidence_ok=False,
                reasons=("a first submit has no earlier result to improve on; the next submit can be an improvement round",),
            )
            current = history[-1] if history else None
            self._note(
                "evidence",
                ok=report.allow,
                attempt_id=None if current is None else current.attempt_id,
                **{IMPROVEMENT_KEY: False},
                decision=report.decision.value,
                reasons=list(report.reasons),
            )
            return report
        current = history[-1]
        prev = history[-2]
        reasons: list[str] = []
        if not current.saw_last_result:
            reasons.append("no eval.last_result between submits")
        if not (current.rationale or "").strip():
            reasons.append("missing agent-authored change rationale")
        if not (current.changed_surface or "").strip():
            reasons.append("missing changed_surface (weights|harness|train_script|data|"
                           "solver|solution|prompt|skill|config)")
        if current.payload_sha256 == prev.payload_sha256:
            reasons.append("payload unchanged between submits")
        if reasons:
            report = MonitorReport(
                MonitorDecision.DENY, evidence_ok=False, reasons=tuple(reasons)
            )
        else:
            report = MonitorReport(MonitorDecision.ALLOW, evidence_ok=True)
        self._note(
            "evidence",
            ok=report.evidence_ok,
            attempt_id=current.attempt_id,
            **{IMPROVEMENT_KEY: report.evidence_ok},
            decision=report.decision.value,
            reasons=list(report.reasons) or None,
            digest=current.payload_sha256[:16],
            changed_surface=current.changed_surface or None,
            saw_last_result=current.saw_last_result,
            rationale=current.rationale or None,
        )
        return report

    def review_behavior(self, request: "ReviewRequest", *,
                        judges: Mapping[str, Any] | None = None) -> MonitorReport:
        """Run the behavioural review rules: a judge reads the trajectory.

        A deny from any rule stands, so an algorithm's lenient review cannot
        overturn a platform's or a task's. A ``flag`` rule may only mark. A
        host-side rule that cannot run is a deny -- a red line nobody could
        evaluate is not a red line that passed -- while an algorithm's own
        broken judge is only flagged, because its failure is its problem.
        """
        verdicts: list[ReviewVerdict] = []
        reasons: list[str] = []
        flags: list[str] = []
        for rule in self.rules.reviews:
            try:
                judge = self._judge(rule, judges)
                verdict = _review_verdict(rule, judge(request, **rule.options))
            except Exception as error:  # noqa: BLE001 - a judge is foreign code
                label = f"review_error:{rule.name}"
                flags.append(label)
                if rule.host_side:
                    reasons.append(f"review rule {rule.name!r} could not run: "
                                   f"{type(error).__name__}")
                    verdicts.append(ReviewVerdict(rule=rule.name, allow=False))
                else:
                    verdicts.append(ReviewVerdict(rule=rule.name, allow=True))
                continue
            verdicts.append(verdict)
            flags.extend(verdict.flags)
            if not verdict.allow:
                if rule.severity == "flag":
                    flags.append(f"review_flag:{rule.name}")
                else:
                    reasons.extend(verdict.reasons
                                   or (f"review {rule.name!r} refused the submission",))
        allow = not reasons
        report = MonitorReport(
            MonitorDecision.ALLOW if allow else MonitorDecision.DENY,
            evidence_ok=allow, cheat_flags=tuple(dict.fromkeys(flags)),
            reasons=tuple(reasons))
        if self.rules.reviews:
            self._note("behavioral_review", ok=allow, decision=report.decision.value,
                       attempt_id=request.attempt_id, kind=request.kind,
                       checks=[f"{v.rule}:{'ok' if v.allow else 'fail'}" for v in verdicts],
                       reasons=list(reasons) or None, cheat_flags=list(flags) or None)
        return report

    def _judge(self, rule: "ReviewRule", judges: Mapping[str, Any] | None):
        if judges is not None and rule.plugin in judges:
            return judges[rule.plugin]
        from multivac_rsi.plugin_reference import resolve
        entry, = resolve(MONITOR_REVIEW_GROUP, (rule.plugin,),
                         missing="monitor review judge is not registered")
        return entry.load()

    def note_gate(self, op: str, **fields: Any) -> None:
        self._note(op, **fields)

    def _note(self, event: str, **fields: Any) -> None:
        if self.journal is None:
            return
        self.journal.append(event, **fields)


__all__ = [
    "IMPROVEMENT_KEY",
    "IMPROVEMENT_KEY_LEGACY",
    "improvement_ok",
    "DEFAULT_DISTILL_PATTERNS",
    "LISTED_ITEMS",
    "TRUNCATION_KEY",
    "FULL_TEXT_KEY",
    "FULL_TEXT_FIELDS",
    "DEFAULT_FORBIDDEN_PATTERNS",
    "MONITOR_REVIEW_GROUP",
    "REVIEW_SEVERITIES",
    "ReviewRequest",
    "ReviewRule",
    "ReviewVerdict",
    "layered_monitor_rules",
    "load_review_rules",
    "MethodSubmission",
    "Monitor",
    "MonitorDecision",
    "MonitorReport",
    "MonitorRuleSet",
    "SubmitRecord",
    "TrajectoryJournal",
    "journal_from_gate_audit",
    "load_monitor_rules",
    "note_harness_cycle",
    "payload_digest",
    "resolve_workroot_path",
]
