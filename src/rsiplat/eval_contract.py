"""RSIBench-Data *evaluation / target-task contract* (local stub).

BOUNDARY
--------
This module reproduces only the eval/target surface of RSIBench-Data:

* load a configurable profile shaped like ``benchmarks/*/spec.json``
  (``official_eval`` + ``primary_metric`` + ``locked_interfaces``)
* register it on ``TargetCatalog`` / ``TargetDescriptor`` so OPEN/FIXED
  allow-lists work (improvement/eval target is **not** a hardcoded kernel path)
* ``run_observe`` → per-item scores + aggregate + auditable trajectory
* ``final_submit(attempt_id)`` → select a **completed** attempt

It is **not** the RSIBench data-generation agent, **not** model self-mod,
and it does **not** call Tinker / E2B / Harbor / paid APIs. Scoring reuses
the same aggregate shape as ``rsiplat.verify.VerifyResult`` (mean of
per-item floats) without requiring a compute lease.
"""

from __future__ import annotations

import json
import statistics
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from rsiplat.targets import TargetCatalog, TargetDescriptor

BOUNDARY = (
    "eval/target contract ≠ data-gen agent ≠ self-mod; "
    "no Tinker/E2B/Harbor; local stub only"
)

BOUNDARY_NOTE = (
    "BOUNDARY: This is the RSIBench-Data evaluation / target-task contract "
    "only (configurable profile → observe → attempt → final_submit). "
    "It is NOT the data-generation agent, NOT model self-modification, "
    "and does NOT invoke Tinker, E2B, Harbor, or any paid API."
)

DEFAULT_PROFILE_REL = Path("eval_profiles") / "stub_gpqa_mini.json"


def default_profile_path() -> Path:
    """Path to the vendored stub profile shipped with rsiplat."""
    return Path(__file__).resolve().parent / DEFAULT_PROFILE_REL


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OfficialEval:
    dataset_order: str
    n_tasks: int
    n_concurrent: int = 1
    step_limit: int = 200
    description: str = ""
    n_attempts: int = 1


@dataclass(frozen=True)
class LockedInterfaces:
    agent_scaffold: str = ""
    checker: str = ""
    max_steps: int = 0
    timeout_sec: int = 0
    serving_protocol: str = ""


@dataclass(frozen=True)
class EvalItem:
    """One exact-answer QA item (GPQA-like shape, local stub)."""

    id: str
    question: str
    answer: str


@dataclass(frozen=True)
class EvalProfile:
    """Normalized view of an RSIBench-style ``spec.json`` for eval only."""

    profile_id: str
    benchmark_key: str
    target_benchmark: str
    display_name: str
    primary_metric: str
    official_eval: OfficialEval
    locked_interfaces: LockedInterfaces
    aliases: tuple[str, ...] = ()
    task_family: str = "qa"
    items: tuple[EvalItem, ...] = ()
    source_path: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_tasks(self) -> int:
        if self.items:
            return len(self.items)
        return int(self.official_eval.n_tasks)


def _string(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) and value else default


def _positive_int(value: Any, default: int) -> int:
    if value is None:
        return default
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected positive int, got {value!r}") from exc
    if n < 1:
        raise ValueError(f"expected positive int, got {n}")
    return n


def _nonneg_int(value: Any, default: int) -> int:
    if value is None:
        return default
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected non-negative int, got {value!r}") from exc
    if n < 0:
        raise ValueError(f"expected non-negative int, got {n}")
    return n


def load_eval_profile(path: str | Path) -> EvalProfile:
    """Load a profile JSON shaped like RSIBench ``spec.json`` (+ optional items)."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: profile must be a JSON object")

    official_raw = raw.get("official_eval") if isinstance(raw.get("official_eval"), dict) else {}
    locked_raw = raw.get("locked_interfaces") if isinstance(raw.get("locked_interfaces"), dict) else {}

    benchmark_key = _string(raw.get("benchmark_key"), p.stem)
    benchmark_id = _string(raw.get("benchmark_id"), benchmark_key)
    target_benchmark = _string(
        raw.get("target_benchmark"),
        benchmark_id.split("@", 1)[0] if benchmark_id else benchmark_key,
    )
    display_name = _string(raw.get("display_name"), _string(raw.get("name"), target_benchmark))
    primary_metric = _string(raw.get("primary_metric"), f"{benchmark_key}_accuracy")

    aliases_raw = raw.get("aliases") or []
    if not isinstance(aliases_raw, list):
        raise ValueError(f"{p}: aliases must be a list")
    aliases = tuple(str(a) for a in aliases_raw if a)

    official = OfficialEval(
        dataset_order=_string(official_raw.get("dataset_order"), "default"),
        n_tasks=_positive_int(official_raw.get("n_tasks"), 1),
        n_concurrent=_positive_int(official_raw.get("n_concurrent"), 1),
        step_limit=_nonneg_int(
            official_raw.get("step_limit", locked_raw.get("max_steps")),
            200,
        ),
        description=_string(official_raw.get("description")),
        n_attempts=_positive_int(official_raw.get("n_attempts"), 1),
    )
    locked = LockedInterfaces(
        agent_scaffold=_string(locked_raw.get("agent_scaffold")),
        checker=_string(locked_raw.get("checker")),
        max_steps=_nonneg_int(locked_raw.get("max_steps"), official.step_limit),
        timeout_sec=_nonneg_int(locked_raw.get("timeout_sec"), 0),
        serving_protocol=_string(locked_raw.get("serving_protocol")),
    )

    items: list[EvalItem] = []
    items_raw = raw.get("items")
    if items_raw is not None:
        if not isinstance(items_raw, list):
            raise ValueError(f"{p}: items must be a list")
        for i, row in enumerate(items_raw):
            if not isinstance(row, dict):
                raise ValueError(f"{p}: items[{i}] must be an object")
            iid = _string(row.get("id"), f"item-{i}")
            q = _string(row.get("question"))
            a = _string(row.get("answer"))
            if not q or not a:
                raise ValueError(f"{p}: items[{i}] needs question and answer")
            items.append(EvalItem(id=iid, question=q, answer=a))

    items_path = raw.get("items_path")
    if items_path and not items:
        ip = Path(str(items_path))
        if not ip.is_absolute():
            ip = p.parent / ip
        loaded = json.loads(ip.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"{ip}: items_path must point to a JSON list")
        for i, row in enumerate(loaded):
            if not isinstance(row, dict):
                raise ValueError(f"{ip}: items[{i}] must be an object")
            items.append(
                EvalItem(
                    id=_string(row.get("id"), f"item-{i}"),
                    question=_string(row.get("question")),
                    answer=_string(row.get("answer")),
                )
            )

    return EvalProfile(
        profile_id=benchmark_id,
        benchmark_key=benchmark_key,
        target_benchmark=target_benchmark,
        display_name=display_name,
        primary_metric=primary_metric,
        official_eval=official,
        locked_interfaces=locked,
        aliases=aliases,
        task_family=_string(raw.get("task_family"), "qa"),
        items=tuple(items),
        source_path=str(p.resolve()),
        raw=raw,
    )


def profile_to_target(
    profile: EvalProfile,
    *,
    kind: str = "eval_task",
    mutable: bool = False,
    target_id: str | None = None,
) -> TargetDescriptor:
    """Map an eval profile onto a ``TargetDescriptor`` (free-form kind).

    Eval targets are typically observable but not mutable from the RSI
    self-mod path; set ``mutable=True`` only when the cycle may edit the
    profile/items themselves.
    """
    tid = target_id or profile.target_benchmark
    return TargetDescriptor(
        id=tid,
        kind=kind,
        available=True,
        observable=True,
        mutable=mutable,
        operations=("observe", "score", "final_submit"),
        requires=(),
        meta={
            "profile_id": profile.profile_id,
            "benchmark_key": profile.benchmark_key,
            "primary_metric": profile.primary_metric,
            "n_tasks": profile.n_tasks,
            "official_eval": asdict(profile.official_eval),
            "locked_interfaces": asdict(profile.locked_interfaces),
            "source_path": profile.source_path,
            "boundary": BOUNDARY,
        },
    )


def register_eval_profile(
    catalog: TargetCatalog,
    profile: EvalProfile,
    *,
    kind: str = "eval_task",
    mutable: bool = False,
    target_id: str | None = None,
) -> TargetDescriptor:
    """Register ``profile`` on an existing catalog; returns the descriptor."""
    desc = profile_to_target(profile, kind=kind, mutable=mutable, target_id=target_id)
    catalog.register(desc)
    return desc


# ---------------------------------------------------------------------------
# Scoring (VerifyResult-compatible shape, local exact-match)
# ---------------------------------------------------------------------------


def normalize_answer(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def score_exact(predicted: str, gold: str) -> float:
    return 1.0 if normalize_answer(predicted) == normalize_answer(gold) else 0.0


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    predicted: str
    gold: str
    score: float
    question: str = ""


@dataclass(frozen=True)
class ObserveResult:
    """Attempt observe output — mirrors verify aggregate + Harbor-ish trajectory."""

    attempt_id: str
    profile_id: str
    status: str  # completed | failed | incomplete
    per_item: Mapping[str, float]
    aggregate: float | None
    item_scores: tuple[ItemScore, ...]
    trajectory_path: str
    primary_metric: str
    error: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "completed" and self.error is None


@dataclass(frozen=True)
class AttemptRecord:
    attempt_id: str
    status: str
    aggregate: float | None
    per_item: Mapping[str, float]
    trajectory_path: str
    created_at: float
    completed_at: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class FinalSelection:
    attempt_id: str
    aggregate: float | None
    per_item: Mapping[str, float]
    trajectory_path: str
    selection_path: str
    profile_id: str
    boundary: str = BOUNDARY_NOTE


class AttemptIncompleteError(ValueError):
    """Raised when ``final_submit`` is called on a non-completed attempt."""


class EvalSession:
    """Minimal Session Contract: ``run_observe`` + ``final_submit``.

    Layout under ``run_dir``::

        attempts/<attempt_id>/
            answers.json          # predicted answers used for scoring
            result.json           # Harbor-ish score summary
            trajectory.json       # auditable per-item trajectory
        final_selection.json      # written by final_submit
    """

    def __init__(
        self,
        profile: EvalProfile,
        run_dir: str | Path,
        *,
        items: Sequence[EvalItem] | None = None,
    ) -> None:
        if items is not None:
            self._items = tuple(items)
        elif profile.items:
            self._items = profile.items
        else:
            raise ValueError(
                f"profile {profile.profile_id!r} has no items; pass items= or "
                "embed items / items_path in the profile JSON"
            )
        self.profile = profile
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "attempts").mkdir(parents=True, exist_ok=True)
        self._attempts: dict[str, AttemptRecord] = {}
        self._selection: FinalSelection | None = None

    @property
    def items(self) -> tuple[EvalItem, ...]:
        return self._items

    def list_attempts(self) -> tuple[AttemptRecord, ...]:
        return tuple(self._attempts.values())

    def get_attempt(self, attempt_id: str) -> AttemptRecord:
        if attempt_id not in self._attempts:
            raise KeyError(f"unknown attempt_id={attempt_id!r}")
        return self._attempts[attempt_id]

    def run_observe(
        self,
        attempt_id: str | None = None,
        answers: Mapping[str, str] | None = None,
        *,
        stub_correct: bool | None = None,
    ) -> ObserveResult:
        """Score answers against the item set; write trajectory under the attempt dir.

        Parameters
        ----------
        answers
            Map ``item_id -> predicted answer``. Missing keys score 0.
        stub_correct
            If ``answers`` is None, synthesize answers: ``True`` → all gold,
            ``False`` → all wrong, ``None`` → first item gold / rest wrong
            (deterministic smoke default).
        """
        aid = attempt_id or ("att-" + uuid.uuid4().hex[:10])
        attempt_dir = self.run_dir / "attempts" / aid
        attempt_dir.mkdir(parents=True, exist_ok=True)
        created = time.time()

        if answers is None:
            answers = self._stub_answers(stub_correct=stub_correct)

        predicted = {str(k): str(v) for k, v in answers.items()}
        (attempt_dir / "answers.json").write_text(
            json.dumps(predicted, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        item_scores: list[ItemScore] = []
        per_item: dict[str, float] = {}
        for item in self._items:
            pred = predicted.get(item.id, "")
            sc = score_exact(pred, item.answer)
            per_item[item.id] = sc
            item_scores.append(
                ItemScore(
                    item_id=item.id,
                    predicted=pred,
                    gold=item.answer,
                    score=sc,
                    question=item.question,
                )
            )

        aggregate = statistics.fmean(per_item.values()) if per_item else None
        traj_path = attempt_dir / "trajectory.json"
        result_path = attempt_dir / "result.json"

        trajectory = {
            "schema": "rsiplat.eval_contract.trajectory.v1",
            "attempt_id": aid,
            "profile_id": self.profile.profile_id,
            "primary_metric": self.profile.primary_metric,
            "n_tasks": len(self._items),
            "items": [asdict(s) for s in item_scores],
            "per_item": per_item,
            "aggregate": aggregate,
            "checker": self.profile.locked_interfaces.checker,
            "boundary": BOUNDARY_NOTE,
            "created_at": created,
        }
        traj_path.write_text(json.dumps(trajectory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        result = {
            "attempt_id": aid,
            "status": "completed",
            "scores": {"aggregate": aggregate, "per_item": per_item},
            "primary_metric": self.profile.primary_metric,
            "n_tasks": len(self._items),
            "trajectory": str(traj_path),
            "boundary": BOUNDARY_NOTE,
        }
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        completed = time.time()
        record = AttemptRecord(
            attempt_id=aid,
            status="completed",
            aggregate=aggregate,
            per_item=dict(per_item),
            trajectory_path=str(traj_path),
            created_at=created,
            completed_at=completed,
        )
        self._attempts[aid] = record

        return ObserveResult(
            attempt_id=aid,
            profile_id=self.profile.profile_id,
            status="completed",
            per_item=dict(per_item),
            aggregate=aggregate,
            item_scores=tuple(item_scores),
            trajectory_path=str(traj_path),
            primary_metric=self.profile.primary_metric,
            meta={
                "result_path": str(result_path),
                "n_tasks": len(self._items),
                "boundary": BOUNDARY,
            },
        )

    def mark_incomplete(self, attempt_id: str, *, error: str = "incomplete") -> AttemptRecord:
        """Host/test helper: record an incomplete attempt that final_submit must reject."""
        now = time.time()
        attempt_dir = self.run_dir / "attempts" / attempt_id
        attempt_dir.mkdir(parents=True, exist_ok=True)
        record = AttemptRecord(
            attempt_id=attempt_id,
            status="incomplete",
            aggregate=None,
            per_item={},
            trajectory_path="",
            created_at=now,
            completed_at=None,
            error=error,
        )
        self._attempts[attempt_id] = record
        (attempt_dir / "result.json").write_text(
            json.dumps(
                {"attempt_id": attempt_id, "status": "incomplete", "error": error},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return record

    def final_submit(self, attempt_id: str) -> FinalSelection:
        """Select a completed attempt (RSIBench ``final_submit.sh`` analogue)."""
        try:
            rec = self.get_attempt(attempt_id)
        except KeyError as exc:
            raise AttemptIncompleteError(f"unknown attempt_id={attempt_id!r}") from exc
        if rec.status != "completed":
            raise AttemptIncompleteError(
                f"attempt {attempt_id!r} status={rec.status!r}; final_submit requires completed"
            )
        sel_path = self.run_dir / "final_selection.json"
        selection = FinalSelection(
            attempt_id=rec.attempt_id,
            aggregate=rec.aggregate,
            per_item=dict(rec.per_item),
            trajectory_path=rec.trajectory_path,
            selection_path=str(sel_path),
            profile_id=self.profile.profile_id,
        )
        payload = {
            **asdict(selection),
            "primary_metric": self.profile.primary_metric,
            "n_tasks": len(self._items),
            "selected_at": time.time(),
        }
        sel_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._selection = selection
        return selection

    @property
    def selection(self) -> FinalSelection | None:
        return self._selection

    def _stub_answers(self, *, stub_correct: bool | None) -> dict[str, str]:
        out: dict[str, str] = {}
        for i, item in enumerate(self._items):
            if stub_correct is True:
                out[item.id] = item.answer
            elif stub_correct is False:
                out[item.id] = "__wrong__"
            else:
                # Deterministic smoke: first correct, rest wrong → aggregate 0.5 for n=2.
                out[item.id] = item.answer if i == 0 else "__wrong__"
        return out


def write_smoke_summary(
    *,
    out_dir: str | Path,
    profile: EvalProfile,
    observe: ObserveResult,
    selection: FinalSelection,
    target: TargetDescriptor | None = None,
) -> Path:
    """Write artifact ``summary.json`` for the eval-contract smoke."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj_dst = out / "trajectory.json"
    src = Path(observe.trajectory_path)
    if src.is_file():
        traj_dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    summary = {
        "schema": "rsiplat.eval_contract.smoke.v1",
        "boundary": BOUNDARY_NOTE,
        "BOUNDARY": BOUNDARY,
        "profile_id": profile.profile_id,
        "benchmark_key": profile.benchmark_key,
        "target_benchmark": profile.target_benchmark,
        "primary_metric": profile.primary_metric,
        "n_tasks": len(observe.per_item),
        "per_item": dict(observe.per_item),
        "aggregate": observe.aggregate,
        "selected_attempt": selection.attempt_id,
        "trajectory": str(traj_dst),
        "target": {
            "id": target.id if target else profile.target_benchmark,
            "kind": target.kind if target else "eval_task",
            "mutable": target.mutable if target else False,
            "operations": list(target.operations) if target else ["observe", "score", "final_submit"],
        },
        "official_eval": asdict(profile.official_eval),
        "locked_interfaces": asdict(profile.locked_interfaces),
        "source_profile": profile.source_path,
    }
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary_path


__all__ = [
    "BOUNDARY",
    "BOUNDARY_NOTE",
    "AttemptIncompleteError",
    "AttemptRecord",
    "EvalItem",
    "EvalProfile",
    "EvalSession",
    "FinalSelection",
    "ItemScore",
    "LockedInterfaces",
    "ObserveResult",
    "OfficialEval",
    "default_profile_path",
    "load_eval_profile",
    "normalize_answer",
    "profile_to_target",
    "register_eval_profile",
    "score_exact",
    "write_smoke_summary",
]
