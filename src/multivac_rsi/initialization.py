"""Optional agent-owned initialization before the improvement loop.

Initialization is a bootstrap/recomposition step, not a blank-slate setup.
The agent receives a work container and may arrange the resources, tools,
tests, memory, and workflow it wants to use.  The platform only requires a
small readiness result; the contents of the environment remain agent-owned.

``WorkplaceInitializer`` is the default bootstrap used by Agent initialization:
it records a short compatibility inventory, seeds internal checks when
missing, ensures ``.rsi/`` workplace layout (without wiping cycle history),
and returns an initial plan prompt the first execute step can consume.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from multivac_rsi.agent import AgentContext
from multivac_rsi.workcontainer import WorkContainer

# Agent-visible workplace paths (relative to the host/agent workspace).
RSI_DIR = Path(".rsi")
INVENTORY_REL = RSI_DIR / "inventory.json"
CHECKS_REL = RSI_DIR / "checks.json"
CYCLES_REL = RSI_DIR / "cycles.jsonl"
INITIAL_PLAN_REL = RSI_DIR / "initial_plan.json"
OPENING_BRIEF_REL = RSI_DIR / "opening_brief.md"
OPENING_BRIEF_INJECTED_REL = RSI_DIR / "opening_brief.injected"
RUN_INTENT_REL = RSI_DIR / "run_intent.json"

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
    task_extra = getattr(task, "extra", {}) if task is not None else {}
    evaluation_goals = (
        dict(task_extra.get("evaluation_goals"))
        if isinstance(task_extra, Mapping) and isinstance(task_extra.get("evaluation_goals"), Mapping)
        else {}
    )
    iteration_policy = (
        dict(task_extra.get("iteration_policy"))
        if isinstance(task_extra, Mapping) and isinstance(task_extra.get("iteration_policy"), Mapping)
        else {}
    )
    run_intent = (
        dict(task_extra.get("run_intent"))
        if isinstance(task_extra, Mapping) and isinstance(task_extra.get("run_intent"), Mapping)
        else {}
    )
    iteration_stop = (
        dict(task_extra.get("iteration_stop"))
        if isinstance(task_extra, Mapping) and isinstance(task_extra.get("iteration_stop"), Mapping)
        else {}
    )

    return {
        "backend": backend_summary,
        "targets": targets_out,
        "features": features,
        "resources": resources,
        "task_id": task_id,
        "goal": goal[:500],
        "evaluation_goals": evaluation_goals,
        "iteration_policy": iteration_policy,
        "iteration_stop": iteration_stop,
        "run_intent": run_intent,
        "workspace": str(_workspace_of(ctx)),
        "heval_requested": False,
    }


def write_run_intent(workspace: Path | str, projection: Mapping[str, object]) -> Path:
    """Write the safe startup projection once and reject later mutation."""
    path = Path(workspace) / RUN_INTENT_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    canonical = json.dumps(dict(projection), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("existing run_intent.json is not valid JSON") from exc
        current = json.dumps(existing, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if current != canonical:
            raise ValueError("run intent is immutable for an existing workspace")
        return path
    path.write_text(canonical, encoding="utf-8")
    return path


def default_check_manifest() -> list[dict[str, object]]:
    """Return a copy of the default internal-check set (no HEVAL)."""
    return [dict(c) for c in _DEFAULT_CHECKS]


def build_initial_plan(
    ctx: AgentContext,
    *,
    inventory: Mapping[str, object],
    checks: Sequence[Mapping[str, object]],
) -> dict[str, str]:
    """First-cycle prompt aligned with free-exploration opening brief.

    Product path injects ``.rsi/opening_brief.md`` as the harness session's
    first user message (see ``build_opening_brief`` / ``prepare_turn_prompt``).
    This text describes the initial human goal; it never supplies research continuation.
    """
    goal = ""
    task = getattr(ctx, "task", None)
    if task is not None:
        goal = str(getattr(task, "goal", "") or "").strip()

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
        "Product mode: free exploration inside the harness session "
        "(outer shell = budget / lease / hidden HEVAL).",
        "Start by reading .rsi/opening_brief.md and .rsi/inventory.json.",
    ]
    if goal:
        lines.append(f"Task goal: {goal[:400]}")
    if backend_name:
        lines.append(f"Compute backend: {backend_name}")
    if target_ids:
        lines.append(f"Available targets: {', '.join(target_ids)}")
    else:
        lines.append("Available targets: (none advertised; explore workspace code/workflow).")
    if features:
        lines.append(f"Compatibility features: {', '.join(str(f) for f in features)}")
    if check_names:
        lines.append(f"Internal checks: {', '.join(check_names)}")
    lines.append(
        "Read the named files, use skills under docs/skill/ or harness/<id>/skills/, "
        "then explore and improve within budget — Host does not rewrite your next prompt."
    )
    prompt = "\n".join(lines)
    rationale = "workplace bootstrap: opening brief + inventory + free exploration"
    return {"prompt": prompt, "rationale": rationale}




def build_opening_brief(
    ctx: AgentContext | None = None,
    *,
    workspace: Path | str | None = None,
    goal: str | None = None,
    engine_id: str | None = None,
    inventory: Mapping[str, object] | None = None,
    budget_note: str | None = None,
) -> str:
    """Build an AI4AI / RSIBench-style opening brief that *names* files to read.

    Always names ``.rsi/inventory.json`` and skills entry paths. Harness start
    must feed this as the first user message — seeding inventory alone is not
    enough for the product hard step.
    """
    import os

    ws: Path | None = Path(workspace) if workspace is not None else None
    if ws is None and ctx is not None:
        ws = _workspace_of(ctx)

    if goal is None and ctx is not None:
        task = getattr(ctx, "task", None)
        if task is not None:
            goal = str(getattr(task, "goal", "") or "").strip() or None
    goal_s = (goal or "").strip()

    if budget_note is None and ctx is not None:
        budget = getattr(ctx, "budget", None)
        if budget is not None:
            try:
                rem = budget.remaining()
                if isinstance(rem, Mapping) and rem:
                    parts = [f"{k}={v}" for k, v in list(rem.items())[:8]]
                    budget_note = "remaining: " + ", ".join(parts)
            except Exception:
                budget_note = None
    budget_s = (budget_note or "Host outer shell enforces wall/lease/token budgets").strip()

    eng = (engine_id or "").strip() or None
    if eng is None:
        eng = (os.environ.get("RSI_HARNESS") or "").strip() or None
    if eng is None:
        # Host-side workplace init runs before an engine is selected; the
        # harness session rewrites the brief with its id when it starts.
        eng = "<engine>"

    if inventory is None and ctx is not None:
        try:
            inventory = build_inventory(ctx)
        except Exception:
            inventory = {}
    inv = inventory or {}
    backend_name = ""
    backend = inv.get("backend")
    if isinstance(backend, Mapping):
        backend_name = str(backend.get("name") or "")

    skill_docs = "docs/skill/"
    if ws is not None and (ws / "docs" / "skills").is_dir() and not (ws / "docs" / "skill").is_dir():
        skill_docs = "docs/skills/"
    skill_harness = f"harness/{eng}/skills/"

    lines = [
        "# RSI opening brief",
        "",
        "You are the RSI agent for this harness session.",
        "Product mode is **free exploration** inside the session.",
        "The Host outer shell fixes budget / lease / policy; HEVAL stays Host-hidden.",
        "Research continuation and candidate selection are your decisions.",
        "",
        f"Role: explorer + improver on this workspace (harness={eng}).",
    ]
    if goal_s:
        lines.append(f"Goal: {goal_s[:500]}")
    else:
        lines.append("Goal: (none set — explore the workplace and improve what you can measure.)")
    if ctx is not None:
        task_view = getattr(ctx, "task", None)
        task_extra = getattr(task_view, "extra", {}) if task_view is not None else {}
        eval_goals = task_extra.get("evaluation_goals") if isinstance(task_extra, Mapping) else None
        if isinstance(eval_goals, Mapping):
            # TaskPackage inserts only the safe projection. Keep this compact
            # so the opening brief states the initial target without exposing
            # evaluator paths, hidden data or credentials.
            try:
                import json as _json

                lines.append("Initial evaluation goals (task-configured): " + _json.dumps(
                    dict(eval_goals), ensure_ascii=False, separators=(",", ":")
                )[:1200])
            except (TypeError, ValueError):
                pass
            if str(eval_goals.get("ownership") or "").strip() == "agent_owned":
                lines.extend([
                    "Ownership mode: agent_owned.",
                    "The Host sends only this initial prompt. After each turn, choose your own next action;",
                    "write `.rsi/agent_next.json` with `{'prompt': '...'}` to continue or `{'stop': true}` to stop.",
                    "The Host enforces only the configured safety stop policy and never writes a semantic continuation prompt.",
                ])
    lines.append(f"Budget / boundary: {budget_s}")
    if backend_name:
        lines.append(f"Compute backend (from inventory): {backend_name}")
    lines.extend(
        [
            "",
            "Start by reading these workspace files (do not skip):",
            "",
            "1. `.rsi/inventory.json` — compatibility targets, features, backend summary",
            "2. `.rsi/opening_brief.md` — this brief (on disk for re-read)",
            "3. `.rsi/checks.json` — agent-visible internal checks (when present)",
            f"4. `{skill_docs}` — optional skill docs (multivac-rsi-compute / eval / observe / iterate)",
            f"5. `{skill_harness}` — harness-seeded skills for this engine",
            "",
            "`.rsi/` layout reminder: inventory.json, checks.json, cycles.jsonl, "
            "opening_brief.md, optional last_connect.json / agent_next.json.",
            "",
            "After reading inventory + skills, explore freely: lease/connect via "
            "`multivac-rsi` CLI when you need machines, submit-attempt for Host scores when useful.",
            "Do not wait for Host to feed the next improvement prompt.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_opening_brief(
    workspace: Path | str,
    brief: str | None = None,
    *,
    ctx: AgentContext | None = None,
    engine_id: str | None = None,
    goal: str | None = None,
) -> Path:
    """Write ``.rsi/opening_brief.md``; build from ctx when ``brief`` is omitted."""
    ws = Path(workspace)
    (ws / RSI_DIR).mkdir(parents=True, exist_ok=True)
    if brief is None:
        brief = build_opening_brief(ctx, workspace=ws, engine_id=engine_id, goal=goal)
    path = ws / OPENING_BRIEF_REL
    path.write_text(brief if brief.endswith("\n") else brief + "\n", encoding="utf-8")
    return path


def load_opening_brief(workspace: Path | str) -> str | None:
    """Return opening brief text from disk, or None."""
    path = Path(workspace) / OPENING_BRIEF_REL
    if not path.is_file():
        return None
    try:
        data = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return data if data.strip() else None


def prepare_turn_prompt(
    workspace: Path | str,
    prompt: str | None,
    *,
    ctx: AgentContext | None = None,
    engine_id: str | None = None,
    goal: str | None = None,
    force_brief: bool = False,
) -> str:
    """Ensure opening brief exists and prepend it once as the session's first user text.

    Marker: ``.rsi/opening_brief.injected``. On the first turn the brief is the
    leading user content (caller's prompt is appended when non-empty). Empty /
    ``health-check`` placeholders are replaced by the brief alone.
    """
    ws = Path(workspace)
    existing = load_opening_brief(ws)
    if existing is None or force_brief:
        written = write_opening_brief(ws, ctx=ctx, engine_id=engine_id, goal=goal)
        brief = written.read_text(encoding="utf-8")
    else:
        brief = existing

    # Engine argument semantics are infrastructure documentation, not a
    # research continuation or a change to the effective permission policy.
    # DSH treats sandbox_permissions as an escalation request; passing the
    # standing mode is rejected before the requested operation is attempted.
    tool_protocol = ""
    if engine_id == "dsh":
        tool_protocol = (
            "\n\nDSH tool-call protocol: for ordinary bash/exec/write/edit calls, "
            "omit the optional sandbox_permissions and justification fields. "
            "Omitting them uses the configured standing policy; it does not bypass permissions. "
            "sandbox_permissions requests a strictly wider per-call grant, not the current mode. "
            "If a tool reports that an escalation is not strictly wider than the current mode, "
            "remove those optional fields before retrying the intended operation. "
            "Follow actual permission denials; do not alter policy or request Host credentials. "
            "At the end of your turn, record your own continuation or stop decision in "
            '`.rsi/agent_next.json` as valid JSON: {"prompt": "your own next input"} '
            'to continue, or {"stop": true} to stop. A decision/reason object alone is invalid. '
            "A native harness goal does not replace that protocol."
        )

    marker = ws / OPENING_BRIEF_INJECTED_REL
    raw = (prompt or "").strip()
    placeholder = raw in {"", "health-check"}
    if marker.is_file() and not force_brief:
        return raw if not placeholder else brief.strip()

    marker.parent.mkdir(parents=True, exist_ok=True)
    # Deliver operational lessons as content on the common first-turn path,
    # including custom task briefs and harnesses without native skill discovery.
    # Later Agent-authored continuation is returned above without rewriting.
    from multivac_rsi.runner.skills import PLATFORM_STARTUP_SKILL, load_platform_skill, seed_workspace_skill_docs

    seed_workspace_skill_docs(ws, force=False)
    startup_skill = "\n\n---\n\n" + load_platform_skill(PLATFORM_STARTUP_SKILL).strip()
    marker.write_text("1\n", encoding="utf-8")
    if placeholder:
        return brief.strip() + tool_protocol + startup_skill
    return brief.strip() + tool_protocol + startup_skill + "\n\n---\n\n" + raw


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
        iteration_policy = inventory.get("iteration_policy")
        if isinstance(iteration_policy, Mapping) and iteration_policy:
            _json_write(rsi / "iteration_policy.json", dict(iteration_policy))
        run_intent = inventory.get("run_intent")
        run_intent_path = None
        if isinstance(run_intent, Mapping) and run_intent:
            run_intent_path = write_run_intent(workspace, run_intent)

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

        # Seed optional skill docs; always materialize opening brief on disk.
        # Harness product start must still inject the brief as the first user
        # message (see prepare_turn_prompt) — file alone is not the hard step.
        try:
            from multivac_rsi.runner.skills import seed_workspace_skill_docs

            seed_workspace_skill_docs(workspace, force=False)
        except Exception:
            pass
        brief_path = write_opening_brief(workspace, ctx=ctx)

        # Soft touch: work container is ready (Host already started it); do not
        # exec HEVAL or forward host secrets. Optional ping is skipped — layout
        # alone is enough for readiness.
        _ = work  # protocol surface; workplace files live on the agent workspace

        ctx.log(
            "workplace_init",
            inventory=str(INVENTORY_REL),
            opening_brief=str(OPENING_BRIEF_REL),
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
            "opening_brief_path": str(OPENING_BRIEF_REL),
            "run_intent_path": str(RUN_INTENT_REL) if run_intent_path else None,
            "heval_requested": False,
        }
        note = "workplace ready: inventory + checks + opening brief + initial plan"
        return InitializationResult(ready=True, note=note, state=state)


def default_workplace_initializer() -> WorkplaceInitializer:
    """Provide initial inventory and context to the Agent runtime."""
    return WorkplaceInitializer()


def load_workplace_initial_plan(workspace: Path | str) -> dict[str, str] | None:
    """Load ``.rsi/initial_plan.json`` if present; else ``None``.

    This is initial context supplied to the Agent, not a Host planning loop.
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
    "OPENING_BRIEF_INJECTED_REL",
    "OPENING_BRIEF_REL",
    "Initializer",
    "InitializationResult",
    "NoopInitializer",
    "RSI_DIR",
    "WorkplaceInitializer",
    "build_initial_plan",
    "build_inventory",
    "write_run_intent",
    "build_opening_brief",
    "default_check_manifest",
    "default_workplace_initializer",
    "load_opening_brief",
    "load_workplace_initial_plan",
    "prepare_turn_prompt",
    "write_opening_brief",
]
