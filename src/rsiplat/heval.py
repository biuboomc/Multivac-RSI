"""Host-only hidden evaluation (HEVAL) boundary for RSIBench-style targets.

ISOLATION
---------
``rsiplat.heval`` is the sealed outer-loop eval surface. It wraps
``rsiplat.eval_contract`` (profile load / local stub scoring) and must only
be driven by Host / platform code (``Requester.HOST``).

* Agent tool surface (``AgentContext``), AgentGate, and harness main loop
  must **not** call the scorer, read Host-only held answers/keys, or request
  ``Role.HEVAL``.
* Agent may see a **sanitized** task description (stems only) and a
  **whitelisted** projection of observe/submit results.
* Full trajectories (with gold), profile answers, and HEVAL paths stay
  Host-side.

Local stub only — no Tinker / E2B / Harbor / paid APIs / new GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from rsiplat.compute.lease import LeaseRejected, Requester, Role
from rsiplat.eval_contract import (
    BOUNDARY as EVAL_BOUNDARY,
    BOUNDARY_NOTE as EVAL_BOUNDARY_NOTE,
    EvalItem,
    EvalProfile,
    EvalSession,
    FinalSelection,
    ObserveResult,
    AttemptIncompleteError,
    default_profile_path,
    load_eval_profile,
    profile_to_target,
    register_eval_profile,
    write_smoke_summary,
)
from rsiplat.targets import TargetCatalog, TargetDescriptor

BOUNDARY = (
    "heval ⊥ agent main path; Host-only observe/score; "
    "agent sees whitelist + sanitized stems only; local stub"
)

BOUNDARY_NOTE = (
    "BOUNDARY: rsiplat.heval is Host/platform-only. AgentGate, AgentContext, "
    "and harness main loop cannot call the scorer, read Host-only held answers, "
    "or request Role.HEVAL. Agent-visible fields are whitelisted; item stems may "
    "be exposed via a sanitized view. Local stub only (no Tinker/E2B)."
)

# Fields an agent may see from an observe / final_submit outcome.
# Anything else (gold, trajectory_path, result_path, item_scores with answers,
# HEVAL mount paths, profile.source_path with embedded answers) is Host-only.
AGENT_VISIBLE_RESULT_FIELDS: frozenset[str] = frozenset(
    {
        "attempt_id",
        "score",  # alias of aggregate for agent-facing brevity
        "aggregate",
        "status",
        "primary_metric",
        "profile_id",
        "per_item",  # scores only — never gold
        "ok",
        "improved",  # optional 1-bit when Host publishes comparison
        "n_tasks",
        "selected",  # True when this attempt was final_submit'd
    }
)

# Fields on the sanitized task description the agent may see.
AGENT_VISIBLE_TASK_FIELDS: frozenset[str] = frozenset(
    {
        "profile_id",
        "benchmark_key",
        "target_benchmark",
        "display_name",
        "primary_metric",
        "description",
        "n_tasks",
        "task_family",
        "aliases",
        "stems",  # [{id, question}] — no answer
        "checker_name",  # high-level checker label, not gold
        "boundary",
        "datasets",  # per-dataset ACL projection; no gold
    }
)


class HevalAccessDenied(PermissionError):
    """Raised when AGENT (or non-HOST) tries to use the HEVAL service."""

    def __init__(self, reason: str, code: str = "policy"):
        super().__init__(reason)
        self.reason = reason
        self.code = code


def require_host(requester: Requester | str, *, op: str) -> None:
    """Fail closed unless caller is Host/platform."""
    role = requester if isinstance(requester, Requester) else Requester(str(requester))
    if role is not Requester.HOST:
        raise HevalAccessDenied(
            f"heval.{op} requires Requester.HOST (got {role.value}); "
            "agent / AgentGate / harness must not call the scorer",
            "policy",
        )


def assert_role_heval_not_agent_requestable(requester: Requester, role: Role) -> None:
    """Belt check used by gate/tests: AGENT may never request Role.HEVAL."""
    if requester is Requester.AGENT and role is Role.HEVAL:
        raise LeaseRejected("agent may not request role heval", "policy")


# ---------------------------------------------------------------------------
# Sanitized agent views
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentItemStem:
    """Public stem only — never includes gold answer."""

    id: str
    question: str


@dataclass(frozen=True)
class AgentTaskView:
    """Configurable target-task description safe for the agent."""

    profile_id: str
    benchmark_key: str
    target_benchmark: str
    display_name: str
    primary_metric: str
    description: str
    n_tasks: int
    task_family: str
    aliases: tuple[str, ...]
    stems: tuple[AgentItemStem, ...]
    checker_name: str
    boundary: str = BOUNDARY_NOTE
    datasets: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = {
            "profile_id": self.profile_id,
            "benchmark_key": self.benchmark_key,
            "target_benchmark": self.target_benchmark,
            "display_name": self.display_name,
            "primary_metric": self.primary_metric,
            "description": self.description,
            "n_tasks": self.n_tasks,
            "task_family": self.task_family,
            "aliases": list(self.aliases),
            "stems": [{"id": s.id, "question": s.question} for s in self.stems],
            "checker_name": self.checker_name,
            "boundary": self.boundary,
            "datasets": [dict(x) for x in self.datasets],
        }
        # Enforce whitelist (drops accidental extras if schema grows).
        return {k: v for k, v in d.items() if k in AGENT_VISIBLE_TASK_FIELDS}


@dataclass(frozen=True)
class AgentEvalResult:
    """Whitelisted observe/submit projection toward the agent."""

    attempt_id: str
    score: float | None
    aggregate: float | None
    status: str
    primary_metric: str
    profile_id: str
    per_item: Mapping[str, float] | None
    ok: bool
    n_tasks: int
    improved: bool | None = None
    selected: bool = False
    boundary: str = BOUNDARY_NOTE

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "attempt_id": self.attempt_id,
            "score": self.score,
            "aggregate": self.aggregate,
            "status": self.status,
            "primary_metric": self.primary_metric,
            "profile_id": self.profile_id,
            "per_item": dict(self.per_item) if self.per_item is not None else None,
            "ok": self.ok,
            "n_tasks": self.n_tasks,
            "improved": self.improved,
            "selected": self.selected,
        }
        return {k: v for k, v in d.items() if k in AGENT_VISIBLE_RESULT_FIELDS}


def _dataset_agent_view(ds: Any) -> dict[str, Any] | None:
    """Project one dataset under its ACL. None ⇒ omit from agent view."""
    acl = ds.acl
    if not acl.any_visible():
        return None
    entry: dict[str, Any] = {"id": ds.id}
    if acl.names:
        entry["display_name"] = ds.display_name
        entry["role"] = ds.role
        entry["n_tasks"] = len(ds.items)
        entry["primary_metric"] = ds.primary_metric
        entry["checker_name"] = ds.checker
    if acl.items:
        entry["stems"] = [{"id": it.id, "question": it.question} for it in ds.items]
    if acl.run_local:
        entry["run_local"] = True
    if acl.pass_fail:
        entry["pass_fail"] = True
    if acl.scores:
        entry["scores_visible"] = True
    return entry


def sanitize_task_view(
    profile: EvalProfile,
    *,
    expose_stems: bool = True,
    items: Sequence[EvalItem] | None = None,
) -> AgentTaskView:
    """Build agent-visible task description (stems only; never gold)."""
    src_items = tuple(items) if items is not None else profile.items
    stems: tuple[AgentItemStem, ...] = ()
    if expose_stems:
        stems = tuple(AgentItemStem(id=it.id, question=it.question) for it in src_items)
    dataset_views: list[Mapping[str, Any]] = []
    if profile.datasets:
        for ds in profile.datasets:
            view = _dataset_agent_view(ds)
            if view is not None:
                dataset_views.append(view)
        # Multi-dataset profiles: stems only from datasets with items ACL.
        if expose_stems:
            acl_stems: list[AgentItemStem] = []
            for ds in profile.datasets:
                if ds.acl.items:
                    acl_stems.extend(AgentItemStem(id=it.id, question=it.question) for it in ds.items)
            stems = tuple(acl_stems)
    return AgentTaskView(
        profile_id=profile.profile_id,
        benchmark_key=profile.benchmark_key,
        target_benchmark=profile.target_benchmark,
        display_name=profile.display_name,
        primary_metric=profile.primary_metric,
        description=profile.official_eval.description,
        n_tasks=len(src_items) if src_items else profile.n_tasks,
        task_family=profile.task_family,
        aliases=profile.aliases,
        stems=stems,
        checker_name=profile.locked_interfaces.checker,
        datasets=tuple(dataset_views),
    )


def project_agent_result(
    observe: ObserveResult | None = None,
    *,
    selection: FinalSelection | None = None,
    improved: bool | None = None,
    include_per_item: bool = True,
) -> AgentEvalResult:
    """Whitelist fields returned toward the agent (no paths / gold / secrets)."""
    if observe is None and selection is None:
        raise ValueError("project_agent_result needs observe and/or selection")
    if observe is not None:
        per_item = dict(observe.per_item) if include_per_item else None
        return AgentEvalResult(
            attempt_id=observe.attempt_id,
            score=observe.aggregate,
            aggregate=observe.aggregate,
            status=observe.status,
            primary_metric=observe.primary_metric,
            profile_id=observe.profile_id,
            per_item=per_item,
            ok=observe.ok,
            n_tasks=len(observe.per_item),
            improved=improved,
            selected=selection is not None and selection.attempt_id == observe.attempt_id,
        )
    assert selection is not None
    per_item = dict(selection.per_item) if include_per_item else None
    return AgentEvalResult(
        attempt_id=selection.attempt_id,
        score=selection.aggregate,
        aggregate=selection.aggregate,
        status="completed",
        primary_metric="",  # selection alone may omit; Host should pass observe when possible
        profile_id=selection.profile_id,
        per_item=per_item,
        ok=True,
        n_tasks=len(selection.per_item),
        improved=improved,
        selected=True,
    )


def _contains_gold_leak(payload: Mapping[str, Any]) -> bool:
    """Heuristic: agent payload must not carry gold / path / answer keys."""
    forbidden_keys = frozenset(
        {
            "gold",
            "answer",
            "answers",
            "trajectory_path",
            "result_path",
            "selection_path",
            "item_scores",
            "source_path",
            "heval_src",
        }
    )
    for k, v in payload.items():
        lk = str(k).lower()
        if lk in forbidden_keys or lk.endswith("_path"):
            return True
        if isinstance(v, Mapping) and _contains_gold_leak(v):
            return True
        if isinstance(v, list):
            for row in v:
                if not isinstance(row, Mapping):
                    continue
                keys = {str(x).lower() for x in row}
                if keys & {"answer", "gold", "answers"}:
                    return True
                if _contains_gold_leak(row):
                    return True
    return False


# ---------------------------------------------------------------------------
# Host-only service
# ---------------------------------------------------------------------------


@dataclass
class HevalService:
    """Host-only eval runner. Agent callers are rejected before scoring.

    Holds the full ``EvalProfile`` (including gold) in process memory on the
    Host side. Agent-facing methods return sanitized / whitelisted views only.
    """

    profile: EvalProfile
    run_dir: Path
    requester: Requester = Requester.HOST
    _session: EvalSession = field(init=False, repr=False)
    _last_observe: ObserveResult | None = field(default=None, init=False, repr=False)
    _last_selection: FinalSelection | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        require_host(self.requester, op="__init__")
        self.run_dir = Path(self.run_dir)
        object.__setattr__(
            self,
            "_session",
            EvalSession(self.profile, self.run_dir),
        )

    @classmethod
    def open(
        cls,
        profile: EvalProfile | str | Path,
        run_dir: str | Path,
        *,
        requester: Requester = Requester.HOST,
    ) -> "HevalService":
        require_host(requester, op="open")
        if not isinstance(profile, EvalProfile):
            profile = load_eval_profile(profile)
        return cls(profile=profile, run_dir=Path(run_dir), requester=requester)

    @property
    def session(self) -> EvalSession:
        """Host-internal session (gold-bearing). Do not hand to agent code."""
        require_host(self.requester, op="session")
        return self._session

    def agent_task_view(self, *, expose_stems: bool = True) -> AgentTaskView:
        """Safe description + optional stems; never gold."""
        # Read-only projection — allowed even to document what agent may see;
        # does not require re-check beyond construction-time HOST gate.
        return sanitize_task_view(self.profile, expose_stems=expose_stems)

    def run_observe(
        self,
        attempt_id: str | None = None,
        answers: Mapping[str, str] | None = None,
        *,
        stub_correct: bool | None = None,
        requester: Requester | None = None,
    ) -> ObserveResult:
        """Score answers. Host-only; writes full trajectory under run_dir."""
        req = requester if requester is not None else self.requester
        require_host(req, op="run_observe")
        obs = self._session.run_observe(
            attempt_id, answers, stub_correct=stub_correct
        )
        self._last_observe = obs
        return obs

    def final_submit(
        self,
        attempt_id: str,
        *,
        requester: Requester | None = None,
    ) -> FinalSelection:
        req = requester if requester is not None else self.requester
        require_host(req, op="final_submit")
        sel = self._session.final_submit(attempt_id)
        self._last_selection = sel
        return sel

    def record_external_observe(
        self, attempt_id: str, per_item: Mapping[str, float], *, source: str,
        requester: Requester | None = None,
    ) -> ObserveResult:
        """Host-only record of a plugin scorer's numeric result."""
        req = requester if requester is not None else self.requester
        require_host(req, op="record_external_observe")
        obs = self._session.record_external_observe(attempt_id, per_item, source=source)
        self._last_observe = obs
        return obs

    def agent_result(
        self,
        *,
        observe: ObserveResult | None = None,
        selection: FinalSelection | None = None,
        improved: bool | None = None,
        include_per_item: bool = True,
    ) -> AgentEvalResult:
        """Whitelisted fields for downward feedback toward the agent."""
        obs = observe if observe is not None else self._last_observe
        sel = selection if selection is not None else self._last_selection
        view = project_agent_result(
            obs, selection=sel, improved=improved, include_per_item=include_per_item
        )
        leaked = _contains_gold_leak(view.to_dict())
        if leaked:
            raise RuntimeError("BUG: agent result projection leaked forbidden fields")
        return view

    def register_target(
        self,
        catalog: TargetCatalog,
        *,
        kind: str = "eval_task",
        mutable: bool = False,
        target_id: str | None = None,
        requester: Requester | None = None,
    ) -> TargetDescriptor:
        req = requester if requester is not None else self.requester
        require_host(req, op="register_target")
        return register_eval_profile(
            catalog, self.profile, kind=kind, mutable=mutable, target_id=target_id
        )


def reject_agent_heval_call(requester: Requester | str, *, op: str = "heval") -> None:
    """Public helper for AgentGate / harness: always deny AGENT → HEVAL."""
    require_host(requester, op=op)


__all__ = [
    "AGENT_VISIBLE_RESULT_FIELDS",
    "AGENT_VISIBLE_TASK_FIELDS",
    "BOUNDARY",
    "BOUNDARY_NOTE",
    "AgentEvalResult",
    "AgentItemStem",
    "AgentTaskView",
    "AttemptIncompleteError",
    "EVAL_BOUNDARY",
    "EVAL_BOUNDARY_NOTE",
    "HevalAccessDenied",
    "HevalService",
    "assert_role_heval_not_agent_requestable",
    "default_profile_path",
    "load_eval_profile",
    "profile_to_target",
    "project_agent_result",
    "register_eval_profile",
    "reject_agent_heval_call",
    "require_host",
    "sanitize_task_view",
    "write_smoke_summary",
]
