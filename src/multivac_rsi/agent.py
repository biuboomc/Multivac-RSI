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
import threading
from typing import Mapping, Protocol

from multivac_rsi.archive import ArchiveClient
from multivac_rsi.budget import Budget, BudgetView, LedgerKind, TokenBudgetRejected
from multivac_rsi.compatibility import CompatibilityView
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.feedback import FeedbackView
from multivac_rsi.image import DockerRuntime
from multivac_rsi.services import ArtifactClient, EnvService, InferService, TrainService
from multivac_rsi.spec import AgentTaskView
from multivac_rsi.verify import VerifyService
from multivac_rsi.workcontainer import WorkContainer
from multivac_rsi.provider_errors import classify_provider_error
from multivac_rsi.generation_limits import DEFAULT_MAX_TOKENS


class LLMClient(Protocol):
    """Whatever model the improver is allowed to call. Implementations live host-side and
    talk to the LLM proxy; the agent never holds the key."""

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> str: ...


class _MeteredLLM:
    """A model handle metered on one budget, and named so charges can be told apart.

    ``ref`` is what the ledger records against each charge. It was the literal
    ``"llm"`` for every call, which is enough while a run has one caller and
    not enough the moment it has several: a multi-agent algorithm's whole claim
    is about what its sessions each did, and a ledger that says ``"llm"`` four
    hundred times cannot answer it. :meth:`session` is how a second name is
    taken, and sharing ``budget`` is what keeps the sessions honest.
    """

    def __init__(self, inner: LLMClient, budget: Budget, ref: str = "llm"):
        self._inner = inner
        self._budget = budget
        self._ref = str(ref or "llm")
        owner = getattr(inner, 'request_budget_owner', None)
        if owner is not None and owner is not budget:
            raise ValueError('driver request budget belongs to a different Agent context')
        self._request_metered = owner is budget
        self._request_owner = owner
        self._last_reply_local = threading.local()
        # A driver that resends a transient failure records each retry here, so
        # a 502 it recovered from is still in the run's ledger.
        observe = getattr(inner, 'observe_retries', None)
        ledger = getattr(budget, 'ledger', None)
        if callable(observe) and ledger is not None:
            observe(ledger, ref=self._ref)

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        if getattr(self._inner, 'request_budget_owner', None) is not self._request_owner:
            raise ValueError('driver request budget changed during the Agent context')
        self._last_reply_local.value = None
        try:
            out = self._inner.complete(prompt, system=system, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001 - record, then preserve caller semantics
            self._last_reply_local.value = self._inner_reply()
            if isinstance(exc, TokenBudgetRejected):
                self._budget.note_rejected('llm', 'driver request budget exhausted', exc.code)
                raise
            failure = classify_provider_error(exc)
            self._budget.ledger.record(
                LedgerKind.PROVIDER_ERROR,
                ref=self._ref,
                charged=False,
                note=failure.category,
                data=failure.to_dict(),
            )
            raise
        facts = self._inner_reply()
        self._last_reply_local.value = facts
        # When the driver owns the request budget, its settled row already
        # carries the provider's usage and these same facts. Otherwise the
        # provider's own counts are charged when the reply reported them, and
        # a length estimate only when it did not -- and the row says which.
        if not self._request_metered:
            prompt_tokens = (facts or {}).get("prompt_tokens")
            completion_tokens = (facts or {}).get("completion_tokens")
            if type(prompt_tokens) is int and type(completion_tokens) is int:
                tokens, source = prompt_tokens + completion_tokens, "provider_usage"
            else:
                tokens = (len(prompt) + len(system or "") + len(out)) // 4
                source = "length_estimate"
            self._budget.charge_tokens(tokens, ref=self._ref, reply=facts,
                                       tokens_from=source)
        return out

    def _inner_reply(self) -> dict | None:
        read = getattr(self._inner, "last_reply", None)
        if not callable(read):
            return None
        try:
            facts = read()
        except Exception:  # noqa: BLE001 - a diagnostic never fails the call
            return None
        return dict(facts) if isinstance(facts, Mapping) else None

    def last_reply(self) -> dict | None:
        """Counts and stop reason of this handle's last call, never its text.

        What :func:`multivac_rsi.loop_operations.part_edit.require_text` names an
        empty answer from, so the refusal says what happened rather than
        guessing at a reasoning allowance.
        """
        reply = getattr(self._last_reply_local, "value", None)
        return dict(reply) if reply is not None else None

    def session(self, name: str) -> "_MeteredLLM":
        """A second handle on this same budget, whose charges say ``name``.

        Several model sessions in one run is what a multi-agent algorithm is,
        and the thing that must stay true of it is that they share one budget:
        this is the same wrapping an Agent's own handle gets, so opening more
        sessions buys no more inference than opening none. What this adds is
        only that the ledger can tell them apart.

        When the driver owns the request budget the tokens are charged there
        and not here, so a name on this side would head a column with nothing
        under it. That is recorded once, as the session opens, rather than left
        as an absence for a reader to interpret as "this session spent
        nothing".
        """
        label = str(name or "").strip()
        if not label or "/" in label:
            raise ValueError(
                "a model session is named, and the name carries no '/': the ledger ref is "
                + repr(self._ref + "/<name>") + " and a second separator would make two "
                "sessions' refs ambiguous")
        ref = self._ref + "/" + label
        if self._request_metered:
            self._budget.ledger.record(
                LedgerKind.NOTE, ref=ref, charged=False,
                note="model session opened; its tokens are charged by the driver's own "
                     "request budget and are not attributed to this name",
                data={"session": label, "attributed_here": False})
        return _MeteredLLM(self._inner, self._budget, ref)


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
