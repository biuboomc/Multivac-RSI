"""Optional agent-owned initialization before the improvement loop.

Initialization is a bootstrap/recomposition step, not a blank-slate setup.
The agent receives a work container and may arrange the resources, tools,
tests, memory, and workflow it wants to use.  The platform only requires a
small readiness result; the contents of the environment remain agent-owned.

``WorkplaceInitializer`` is the default bootstrap used with ``InnerLoop``:
it records a short compatibility inventory, seeds internal checks when
missing, ensures ``.rsi/`` workplace layout (without wiping cycle history),
and returns an initial plan prompt the first execute step can consume.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from rsiplat.agent import AgentContext
from rsiplat.workcontainer import WorkContainer

# Agent-visible workplace paths (relative to the host/agent workspace).
RSI_DIR = Path(".rsi")
INVENTORY_REL = RSI_DIR / "inventory.json"
CHECKS_REL = RSI_DIR / "checks.json"
CYCLES_REL = RSI_DIR / "cycles.jsonl"
INITIAL_PLAN_REL = RSI_DIR / "initial_plan.json"

# Default internal checks: compileall succeeds on empty / stub workspaces and
# does not require project-specific tests. Never touches HEVAL.
_DEFAULT_CHECKS: tuple[dict[str, object], ...] = (
    {
        "name": "python-compile",
        "argv": ["python", "-m", "compileall", "-q", "."],
        "timeout_s": 60.0,
    },
)


@dataclass(frozen=True)
class InitializationResult:
    """Result of bootstrap; ``state`` is optional agent-chosen metadata.

    Convention for workplace bootstrap (``WorkplaceInitializer``):
    * ``state["plan_prompt"]`` — string the first execute may use
    * ``state["initial_plan"]`` — ``{"prompt", "rationale"}`` dict
    * ``state["checks_written"]`` / ``state["inventory_path"]`` — layout hints
    """

    ready: bool
    note: str = ""
    state: Mapping[str, object] = field(default_factory=dict)


class Initializer(Protocol):
    """Agent-supplied bootstrap procedure."""

    def initialize(self, ctx: AgentContext, work: WorkContainer) -> InitializationResult: ...


class NoopInitializer:
    """Compatibility initializer for existing improvers."""

    def initialize(self, ctx: AgentContext, work: WorkContainer) -> InitializationResult:
        return InitializationResult(ready=True, note="no-op bootstrap")


def _workspace_of(ctx: AgentContext) -> Path:
    """Prefer an attached work-container root when present; else host workspace."""
    workdir = ctx.workspace
    work = getattr(ctx, "work", None)
    if work is not None:
        root = getattr(work, "root", None) or getattr(work, "workdir", None)
        if root is not None:
            workdir = root
    return Path(workdir)


def _json_write(path: Path, data: object, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=indent) + "\n",
        encoding="utf-8",
    )


def _backend_inventory(backend: object) -> dict[str, object]:
    """Short, secret-free summary of backend capabilities."""
    if backend is None:
        return {}
    name = getattr(backend, "name", None)
    out: dict[str, object] = {"name": str(name) if name is not None else type(backend).__name__}
    for key in (
        "max_gpu_per_lease",
        "sessions",
        "may_queue",
        "supports_pools",
        "notes",
    ):
        if hasattr(backend, key):
            val = getattr(backend, key)
            if isinstance(val, (str, int, float, bool)) or val is None:
                out[key] = val
    gpu_types = getattr(backend, "gpu_types", None)
    if gpu_types is not None:
        try:
            out["gpu_types"] = sorted(str(x) for x in gpu_types)
        except TypeError:
            out["gpu_types"] = str(gpu_types)
    network_modes = getattr(backend, "network_modes", None)
    if network_modes is not None:
        try:
            out["network_modes"] = sorted(
                getattr(m, "value", str(m)) for m in network_modes
            )
        except TypeError:
            out["network_modes"] = str(network_modes)
    return out


def build_inventory(ctx: AgentContext) -> dict[str, object]:
    """Build a short agent-visible inventory from compatibility / targets.

    Never includes host secrets, env maps with credentials, or HEVAL refs.
    """
    compat = getattr(ctx, "compatibility", None)
    targets_out: list[dict[str, object]] = []
    features: list[str] = []
    resources: dict[str, object] = {}
    backend_summary: dict[str, object] = {}

    if compat is not None:
        backend_summary = _backend_inventory(getattr(compat, "backend", None))
        for t in getattr(compat, "targets", ()) or ():
            targets_out.append(
                {
                    "id": str(getattr(t, "id", "")),
                    "kind": str(getattr(t, "kind", "") or ""),
                    "available": bool(getattr(t, "available", True)),
                    "observable": bool(getattr(t, "observable", True)),
                    "mutable": bool(getattr(t, "mutable", True)),
                    "operations": list(getattr(t, "operations", ()) or ()),
                    "requires": list(getattr(t, "requires", ()) or ()),
                }
            )
        feats = getattr(compat, "features", None) or ()
        features = sorted(str(f) for f in feats)
        raw_res = getattr(compat, "resources", None) or {}
        if isinstance(raw_res, Mapping):
            # Keep only JSON-friendly scalars / short lists — no nested secrets.
            for k, v in raw_res.items():
                key = str(k)
                if key.lower() in {"secret", "secrets", "token", "password", "api_key", "credential"}:
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    resources[key] = v
                elif isinstance(v, (list, tuple)) and all(
                    isinstance(x, (str, int, float, bool)) or x is None for x in v
                ):
                    resources[key] = list(v)
                else:
                    resources[key] = str(v)[:200]

    task = getattr(ctx, "task", None)
    goal = str(getattr(task, "goal", "") or "") if task is not None else ""
    task_id = str(getattr(task, "task_id", "") or "") if task is not None else ""

    return {
        "backend": backend_summary,
        "targets": targets_out,
        "features": features,
        "resources": resources,
        "task_id": task_id,
        "goal": goal[:500],
        "workspace": str(_workspace_of(ctx)),
        "heval_requested": False,
    }


def default_check_manifest() -> list[dict[str, object]]:
    """Return a copy of the default internal-check set (no HEVAL)."""
    return [dict(c) for c in _DEFAULT_CHECKS]


def build_initial_plan(
    ctx: AgentContext,
    *,
    inventory: Mapping[str, object],
    checks: Sequence[Mapping[str, object]],
) -> dict[str, str]:
    """Deterministic first-cycle plan prompt for ``KernelCycleImprover`` / execute."""
    goal = ""
    task = getattr(ctx, "task", None)
    if task is not None:
        goal = str(getattr(task, "goal", "") or "").strip()

    # Prefer agent-facing viable targets: available + mutable + resources ok.
    # Inventory is already secret-scrubbed; resource keys come from inventory.
    inv_resources = inventory.get("resources") or {}
    resource_keys = set(inv_resources.keys()) if isinstance(inv_resources, Mapping) else set()
    target_ids: list[str] = []
    for t in inventory.get("targets") or []:
        if not isinstance(t, Mapping) or not t.get("id"):
            continue
        if t.get("available") is False:
            continue
        if t.get("mutable") is False:
            continue
        reqs = t.get("requires") or []
        if isinstance(reqs, (list, tuple)) and any(str(r) not in resource_keys for r in reqs):
            continue
        target_ids.append(str(t["id"]))
    check_names = [
        str(c.get("name"))
        for c in checks
        if isinstance(c, Mapping) and c.get("name")
    ]
    features = inventory.get("features") or []
    backend_name = ""
    backend = inventory.get("backend")
    if isinstance(backend, Mapping):
        backend_name = str(backend.get("name") or "")

    lines = [
        "Workplace initialized under .rsi/.",
        "Begin the first RSI improvement cycle.",
    ]
    if goal:
        lines.append(f"Task goal: {goal[:400]}")
    if backend_name:
        lines.append(f"Compute backend: {backend_name}")
    if target_ids:
        lines.append(f"Available targets: {', '.join(target_ids)}")
    else:
        lines.append("Available targets: (none advertised; improve workspace code/workflow).")
    if features:
        lines.append(f"Compatibility features: {', '.join(str(f) for f in features)}")
    if check_names:
        lines.append(f"Internal checks: {', '.join(check_names)}")
    lines.append(
        "Inspect the workspace and .rsi/inventory.json, satisfy internal checks, "
        "then apply one concrete improvement aligned with the goal."
    )
    prompt = "\n".join(lines)
    rationale = "workplace bootstrap: inventory + default checks + first execute plan"
    return {"prompt": prompt, "rationale": rationale}


class WorkplaceInitializer:
    """Default agent-owned workplace bootstrap for Phase 2.

    On ``initialize``:

    1. Ensure ``<workspace>/.rsi/`` exists.
    2. Write ``.rsi/inventory.json`` from ``ctx.compatibility`` / targets
       (agent-visible, no host secrets).
    3. If ``.rsi/checks.json`` is missing, seed a default internal check set
       (``python -m compileall`` — passes on empty/stub workspaces).
    4. Ensure ``.rsi/cycles.jsonl`` exists as an empty file when absent;
       **never** truncate or rewrite an existing cycle history.
    5. Write ``.rsi/initial_plan.json`` and return ``InitializationResult``
       with ``ready=True`` and ``state["plan_prompt"]`` /
       ``state["initial_plan"]`` for the first execute.

    Idempotent: re-running refreshes inventory + initial plan, leaves existing
    ``checks.json`` and ``cycles.jsonl`` content intact.
    """

    def __init__(
        self,
        *,
        default_checks: Sequence[Mapping[str, object]] | None = None,
        refresh_inventory: bool = True,
    ) -> None:
        self._default_checks = (
            [dict(c) for c in default_checks]
            if default_checks is not None
            else default_check_manifest()
        )
        self.refresh_inventory = refresh_inventory

    def initialize(self, ctx: AgentContext, work: WorkContainer) -> InitializationResult:
        workspace = _workspace_of(ctx)
        rsi = workspace / RSI_DIR
        rsi.mkdir(parents=True, exist_ok=True)

        inventory = build_inventory(ctx)
        inventory_path = workspace / INVENTORY_REL
        if self.refresh_inventory or not inventory_path.is_file():
            _json_write(inventory_path, inventory)

        checks_path = workspace / CHECKS_REL
        checks_written = False
        if checks_path.is_file():
            try:
                existing = json.loads(checks_path.read_text(encoding="utf-8"))
                checks: list[dict[str, object]] = (
                    [dict(c) for c in existing] if isinstance(existing, list) else list(self._default_checks)
                )
            except (json.JSONDecodeError, OSError, TypeError):
                checks = list(self._default_checks)
                _json_write(checks_path, checks)
                checks_written = True
        else:
            checks = list(self._default_checks)
            _json_write(checks_path, checks)
            checks_written = True

        cycles_path = workspace / CYCLES_REL
        cycles_seeded = False
        if not cycles_path.exists():
            # Empty JSONL (no header line) — persist_cycle appends records later.
            cycles_path.write_text("", encoding="utf-8")
            cycles_seeded = True

        plan = build_initial_plan(ctx, inventory=inventory, checks=checks)
        plan_path = workspace / INITIAL_PLAN_REL
        _json_write(plan_path, plan)

        # Soft touch: work container is ready (Host already started it); do not
        # exec HEVAL or forward host secrets. Optional ping is skipped — layout
        # alone is enough for readiness.
        _ = work  # protocol surface; workplace files live on the agent workspace

        ctx.log(
            "workplace_init",
            inventory=str(INVENTORY_REL),
            checks_written=checks_written,
            cycles_seeded=cycles_seeded,
            heval=False,
        )

        state: dict[str, object] = {
            "plan_prompt": plan["prompt"],
            "initial_plan": dict(plan),
            "inventory_path": str(INVENTORY_REL),
            "checks_path": str(CHECKS_REL),
            "checks_written": checks_written,
            "cycles_seeded": cycles_seeded,
            "initial_plan_path": str(INITIAL_PLAN_REL),
            "heval_requested": False,
        }
        note = "workplace ready: inventory + checks + initial plan"
        return InitializationResult(ready=True, note=note, state=state)


def default_workplace_initializer() -> WorkplaceInitializer:
    """Factory for the default Phase-2 workplace bootstrap.

    Typical use::

        InnerLoop(
            host,
            KernelCycleImprover(),  # default: HarnessExecutor (Option A)
            initializer=default_workplace_initializer(),
        )

    Or via ``Host.initialize_agent(default_workplace_initializer(), ...)``.
    ``KernelCycleImprover`` seeds its first execute prompt from
    ``.rsi/initial_plan.json`` when present (``seed_from_workplace=True``).
    """
    return WorkplaceInitializer()


def load_workplace_initial_plan(workspace: Path | str) -> dict[str, str] | None:
    """Load ``.rsi/initial_plan.json`` if present; else ``None``.

    Used by ``KernelCycleImprover`` to seed the first execute prompt after
    ``WorkplaceInitializer`` ran.
    """
    path = Path(workspace) / INITIAL_PLAN_REL
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    prompt = data.get("prompt")
    if not prompt:
        return None
    return {
        "prompt": str(prompt),
        "rationale": str(data.get("rationale") or ""),
    }


__all__ = [
    "CHECKS_REL",
    "CYCLES_REL",
    "INITIAL_PLAN_REL",
    "INVENTORY_REL",
    "Initializer",
    "InitializationResult",
    "NoopInitializer",
    "RSI_DIR",
    "WorkplaceInitializer",
    "build_initial_plan",
    "build_inventory",
    "default_check_manifest",
    "default_workplace_initializer",
    "load_workplace_initial_plan",
]
