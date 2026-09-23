"""Deprecated Host-staged improve planners (not the product path).

Product default is free exploration inside a harness session (budget / lease /
HEVAL outer shell). Host InnerLoop planners that rewrite the next execute
prompt — including ``TemplatePlanImprover`` — are non-product compatibility
only. Prefer not importing this module from product docs, skills, or CLI.
"""

from __future__ import annotations

from typing import Any

from rsiplat.agent import AgentContext
from rsiplat.runner.cycle_history import format_history_for_prompt, read_cycles
from rsiplat.targets import pick_selected_target


class TemplatePlanImprover:
    """DEPRECATED — Host-written next ``ImprovementPlan`` (not product path).

    Deterministic next-prompt from an Observation (no model vendor). Kept for
    tests and transitional ``KernelCycleImprover(agent_owned=False)`` wiring.
    Product docs/skills/CLI must not teach this as the main path.

    When ``use_history`` is true (default), recent lines from
    ``<workspace>/.rsi/cycles.jsonl`` enrich the prompt so multi-round
    InnerLoop can refer to prior pass/fail without an LLM.
    """

    def __init__(self, *, use_history: bool = True, history_limit: int = 5) -> None:
        self.use_history = use_history
        self.history_limit = max(0, int(history_limit))

    def reflect_improve(self, ctx: AgentContext, observation: Any):
        from rsiplat.runner.loop_exec import (
            ImprovementPlan,
            Observation,
            _default_next_prompt,
            _execution_ok,
            _summarize,
            _workspace_of,
        )

        if not isinstance(observation, Observation):
            observation = Observation(
                execution=observation,
                checks=(),
                summary=_summarize(observation, ()),
                ok=_execution_ok(observation),
            )
        history_block = ""
        n_history = 0
        if self.use_history and self.history_limit > 0:
            prior = read_cycles(_workspace_of(ctx), limit=self.history_limit)
            n_history = len(prior)
            history_block = format_history_for_prompt(prior, max_cycles=self.history_limit)
        selected_id: str | None = None
        compat = getattr(ctx, "compatibility", None)
        if compat is not None:
            targets = getattr(compat, "targets", ()) or ()
            resources = getattr(compat, "resources", None)
            chosen = pick_selected_target(targets, available_resources=resources)
            if chosen is not None:
                selected_id = chosen.id
        prompt = _default_next_prompt(
            observation,
            history_block=history_block,
            selected_target=selected_id,
        )
        meta: dict[str, object] = {
            "planner": "template",
            "history_cycles": n_history,
            "heval_requested": False,
            "deprecated": True,
        }
        if selected_id is not None:
            meta["selected_target"] = selected_id
        plan = ImprovementPlan(
            prompt=prompt,
            rationale=observation.summary,
            based_on_ok=observation.ok,
            meta=meta,
        )
        ctx.log(
            "improve",
            planner="template",
            based_on_ok=plan.based_on_ok,
            history_cycles=plan.meta.get("history_cycles", 0),
            selected_target=selected_id,
            deprecated=True,
        )
        return plan


__all__ = ["TemplatePlanImprover"]
