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
the same aggregate shape as ``multivac_rsi.verify.VerifyResult`` (mean of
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

from multivac_rsi.targets import TargetCatalog, TargetDescriptor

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

# Vendored stub GPQA mini — **test / fixture / example only**.
# NOT a Host.bind_eval_session or Host.heval production default.
FIXTURE_PROFILE_REL = Path("eval_profiles") / "stub_gpqa_mini.json"
DEFAULT_PROFILE_REL = FIXTURE_PROFILE_REL  # backward-compat alias


def fixture_profile_path() -> Path:
    """Path to the vendored stub GPQA mini profile (tests/fixtures/examples).

    Host APIs must receive an explicit ``profile=`` or ``broker=``; they do
    not call this helper as a silent default.
    """
    return Path(__file__).resolve().parent / FIXTURE_PROFILE_REL


def default_profile_path() -> Path:
    """Alias of ``fixture_profile_path`` for test/script compatibility.

    Name retained so existing tests keep working. Do **not** treat this as a
    Host production default.
    """
    return fixture_profile_path()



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
    distractor: str = ""  # Host-only incorrect alternative; never projected to agent stems


# Agent ACL bits. Gold / official scorer / HEVAL mounts are never agent-settable.
AGENT_ACL_BITS = frozenset({"names", "items", "scores", "run_local", "pass_fail"})
FORBIDDEN_AGENT_ACL_KEYS = frozenset({"gold", "scorer", "mount", "answer", "answers"})
DATASET_ROLES = frozenset({"practice", "hillclimb", "heldout", "capability", "custom"})


@dataclass(frozen=True)
class AgentDatasetAcl:
    """What the agent may receive for one dataset. All bits default false."""

    names: bool = False
    items: bool = False
    scores: bool = False
    run_local: bool = False
    pass_fail: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "names": self.names,
            "items": self.items,
            "scores": self.scores,
            "run_local": self.run_local,
            "pass_fail": self.pass_fail,
        }

    def any_visible(self) -> bool:
        return bool(self.names or self.items or self.scores or self.run_local or self.pass_fail)


@dataclass(frozen=True)
class EvalDataset:
    """One Host-scored dataset with an independent agent ACL."""

    id: str
    role: str
    display_name: str
    items: tuple[EvalItem, ...]
    acl: AgentDatasetAcl = field(default_factory=AgentDatasetAcl)
    checker: str = ""
    primary_metric: str = ""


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
    datasets: tuple[EvalDataset, ...] = ()
    source_path: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)
    #: What this profile is for: ``train``, ``gate`` or ``sealed`` (see
    #: ``multivac_rsi.eval_levels``). Empty keeps the meaning a profile's
    #: position has always had: ``[0]`` is the gate and the rest are
    #: sealed, which is how ``eval_profiles[1]`` is already used.
    purpose: str = ""

    @property
    def n_tasks(self) -> int:
        if self.items:
            return len(self.items)
        return int(self.official_eval.n_tasks)

    def dataset(self, dataset_id: str) -> EvalDataset:
        for ds in self.datasets:
            if ds.id == dataset_id:
                return ds
        raise KeyError(f"unknown dataset_id={dataset_id!r}")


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
        items.extend(_parse_items(items_raw, label=f"{p}: items"))

    items_path = raw.get("items_path")
    if items_path and not items:
        ip = Path(str(items_path))
        if not ip.is_absolute():
            ip = p.parent / ip
        loaded = json.loads(ip.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"{ip}: items_path must point to a JSON list")
        items.extend(_parse_items(loaded, label=f"{ip}: items"))

    datasets = _parse_datasets(
        raw.get("datasets"),
        path=p,
        fallback_items=tuple(items),
        fallback_id=benchmark_key,
        fallback_name=display_name,
        fallback_checker=locked.checker,
        fallback_metric=primary_metric,
    )
    if datasets and not items:
        merged: list[EvalItem] = []
        seen: set[str] = set()
        for ds in datasets:
            for it in ds.items:
                if it.id in seen:
                    continue
                seen.add(it.id)
                merged.append(it)
        items = merged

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
        datasets=datasets,
        source_path=str(p.resolve()),
        raw=raw,
        purpose=_string(raw.get("purpose")).strip().lower(),
    )


def _parse_items(rows: Sequence[Any], *, label: str) -> list[EvalItem]:
    out: list[EvalItem] = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{label}[{i}] must be an object")
        iid = _string(row.get("id"), f"item-{i}")
        q = _string(row.get("question"))
        a = _string(row.get("answer") or row.get("correct_answer"))
        if not q or not a:
            raise ValueError(f"{label}[{i}] needs question and answer")
        distractor = _string(row.get("distractor") or row.get("incorrect_answer"))
        out.append(EvalItem(id=iid, question=q, answer=a, distractor=distractor))
    return out


def _parse_acl(raw: Any, *, label: str) -> AgentDatasetAcl:
    if raw is None:
        return AgentDatasetAcl()
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: acl must be an object")
    forbidden = FORBIDDEN_AGENT_ACL_KEYS & {str(k) for k in raw}
    if forbidden:
        raise ValueError(
            f"{label}: agent ACL cannot include {sorted(forbidden)}; "
            "gold/scorer/mount stay Host-only"
        )
    unknown = {str(k) for k in raw} - AGENT_ACL_BITS
    if unknown:
        raise ValueError(f"{label}: unknown ACL bits {sorted(unknown)}")
    return AgentDatasetAcl(
        names=bool(raw.get("names", False)),
        items=bool(raw.get("items", False)),
        scores=bool(raw.get("scores", False)),
        run_local=bool(raw.get("run_local", False)),
        pass_fail=bool(raw.get("pass_fail", False)),
    )


def _parse_datasets(
    raw: Any,
    *,
    path: Path,
    fallback_items: tuple[EvalItem, ...],
    fallback_id: str,
    fallback_name: str,
    fallback_checker: str,
    fallback_metric: str,
) -> tuple[EvalDataset, ...]:
    if raw is None:
        if not fallback_items:
            return ()
        return (
            EvalDataset(
                id=fallback_id or "hillclimb",
                role="hillclimb",
                display_name=fallback_name,
                items=fallback_items,
                acl=AgentDatasetAcl(names=True, items=True, scores=True),
                checker=fallback_checker,
                primary_metric=fallback_metric,
            ),
        )
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: datasets must be a non-empty list when present")
    out: list[EvalDataset] = []
    seen: set[str] = set()
    for i, row in enumerate(raw):
        label = f"{path}: datasets[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{label} must be an object")
        ds_id = _string(row.get("id"), f"dataset-{i}")
        if ds_id in seen:
            raise ValueError(f"{label}: duplicate dataset id {ds_id!r}")
        seen.add(ds_id)
        role = _string(row.get("role"), "custom")
        if role not in DATASET_ROLES:
            raise ValueError(f"{label}: role must be one of {sorted(DATASET_ROLES)}")
        items_raw = row.get("items")
        ds_items: list[EvalItem] = []
        if items_raw is not None:
            if not isinstance(items_raw, list):
                raise ValueError(f"{label}: items must be a list")
            ds_items = _parse_items(items_raw, label=f"{label}.items")
        items_path = row.get("items_path")
        if items_path and not ds_items:
            ip = Path(str(items_path))
            if not ip.is_absolute():
                ip = path.parent / ip
            loaded = json.loads(ip.read_text(encoding="utf-8"))
            if not isinstance(loaded, list):
                raise ValueError(f"{ip}: items_path must point to a JSON list")
            ds_items = _parse_items(loaded, label=f"{ip}")
        if not ds_items:
            raise ValueError(f"{label}: needs items or items_path")
        out.append(
            EvalDataset(
                id=ds_id,
                role=role,
                display_name=_string(row.get("display_name"), ds_id),
                items=tuple(ds_items),
                acl=_parse_acl(row.get("acl"), label=label),
                checker=_string(row.get("checker"), fallback_checker),
                primary_metric=_string(row.get("primary_metric"), fallback_metric),
            )
        )
    return tuple(out)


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
















__all__ = [
    "BOUNDARY",
    "BOUNDARY_NOTE",
    "AgentDatasetAcl",
    "EvalDataset",
    "EvalItem",
    "EvalProfile",
    "LockedInterfaces",
    "OfficialEval",
    "default_profile_path",
    "fixture_profile_path",
    "FIXTURE_PROFILE_REL",
    "load_eval_profile",
    "normalize_answer",
    "profile_to_target",
    "register_eval_profile",
    "score_exact",
]
