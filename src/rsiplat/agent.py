"""``AgentContext``: the complete agent-visible surface, in one object.

Everything the improver may touch is an attribute here. If something is not
reachable from ``AgentContext``, the agent is not supposed to have it. This
is the code-level statement of the needs/provider table (X items -> typed
interfaces):

    ctx.task       AgentTaskView          what the task is; no hidden fields
    ctx.compute    ComputeClient          request/wait/put/exec/logs/get/release/session
    ctx.artifacts  ArtifactClient         add_text/add_bytes/add_path/read_*
    ctx.archive    ArchiveClient          snapshot()/submit()/rollback()/head
    ctx.verify     VerifyService          register()/run()
    ctx.train      TrainService           train()/submit_job()
    ctx.infer      InferService           run()
    ctx.env        EnvService             exec()
    ctx.feedback   FeedbackView           last()/history()  (granularity-limited)
    ctx.budget     BudgetView             remaining()
    ctx.llm        LLMClient | None       complete(); tokens are charged to the budget
    ctx.log(msg)   -> ledger NOTE
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rsiplat.archive import ArchiveClient
from rsiplat.budget import Budget, BudgetView, LedgerKind, TokenBudgetRejected
from rsiplat.compatibility import CompatibilityView
from rsiplat.compute.client import ComputeClient
from rsiplat.feedback import FeedbackView
from rsiplat.image import DockerRuntime
from rsiplat.services import ArtifactClient, EnvService, InferService, TrainService
from rsiplat.spec import AgentTaskView
from rsiplat.verify import VerifyService
from rsiplat.workcontainer import WorkContainer
from rsiplat.provider_errors import classify_provider_error
from rsiplat.generation_limits import DEFAULT_MAX_TOKENS


class LLMClient(Protocol):
    """Whatever model the improver is allowed to call. Implementations live host-side and
    talk to the LLM proxy; the agent never holds the key."""

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> str: ...


class _MeteredLLM:
    def __init__(self, inner: LLMClient, budget: Budget):
        self._inner = inner
        self._budget = budget
        owner = getattr(inner, 'request_budget_owner', None)
        if owner is not None and owner is not budget:
            raise ValueError('driver request budget belongs to a different Agent context')
        self._request_metered = owner is budget
        self._request_owner = owner

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        if getattr(self._inner, 'request_budget_owner', None) is not self._request_owner:
            raise ValueError('driver request budget changed during the Agent context')
        try:
            out = self._inner.complete(prompt, system=system, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001 - record, then preserve caller semantics
            if isinstance(exc, TokenBudgetRejected):
                self._budget.note_rejected('llm', 'driver request budget exhausted', exc.code)
                raise
            failure = classify_provider_error(exc)
            self._budget.ledger.record(
                LedgerKind.PROVIDER_ERROR,
                ref="llm",
                charged=False,
                note=failure.category,
                data=failure.to_dict(),
            )
            raise
        # crude token estimate; a real proxy reports exact usage
        if not self._request_metered:
            self._budget.charge_tokens((len(prompt) + len(system or "") + len(out)) // 4, ref="llm")
        return out


@dataclass(frozen=True)
class AgentContext:
    task: AgentTaskView
    compute: ComputeClient
    artifacts: ArtifactClient
    archive: ArchiveClient
    verify: VerifyService
    train: TrainService
    infer: InferService
    env: EnvService
    feedback: FeedbackView
    budget: BudgetView
    workspace: Path
    llm: LLMClient | None
    _budget_host: Budget
    # Optional additions for the agent-owned bootstrap/workplace path.
    compatibility: CompatibilityView | None = None
    work: WorkContainer | None = None
    image_runtime: DockerRuntime | None = None

    def log(self, msg: str, **data) -> None:
        self._budget_host.ledger.record(LedgerKind.NOTE, ref="agent", charged=False, note=msg, data=dict(data))

    @staticmethod
    def wrap_llm(inner: LLMClient | None, budget: Budget) -> LLMClient | None:
        return _MeteredLLM(inner, budget) if inner is not None else None
