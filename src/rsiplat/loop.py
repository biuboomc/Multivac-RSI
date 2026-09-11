"""Inner-loop runner ([12] harness).

The platform does not decide *how* to improve; that is the ``Improver``'s
job (the agent). The runner only:

* calls ``improver.step(ctx, i)`` until it returns ``False``, the budget is
  exhausted, or ``max_steps`` is hit;
* sweeps the gateway (timeouts, idle WORKER release) between steps;
* converts agent-side exceptions into ledger entries instead of crashing the
  run (an improver bug is data, not an outage), while letting infra errors
  through as ``FAILED`` leases that are not billed;
* stops after ``max_consecutive_errors`` improver exceptions.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Protocol

from rsiplat.agent import AgentContext
from rsiplat.budget import LedgerKind
from rsiplat.compute.backend import BackendError
from rsiplat.compute.lease import LeaseRejected
from rsiplat.host import Host


class Improver(Protocol):
    def step(self, ctx: AgentContext, i: int) -> bool:
        """Perform one improvement attempt. Return False to stop the loop."""
        ...


@dataclass
class LoopReport:
    steps: int = 0
    stop_reason: str = ""
    errors: int = 0
    rejected: int = 0
    infra_failures: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    @property
    def wall_s(self) -> float:
        return (self.finished_at or time.time()) - self.started_at


class InnerLoop:
    def __init__(self, host: Host, improver: Improver, *, max_steps: int = 100, max_consecutive_errors: int = 5):
        self.host = host
        self.improver = improver
        self.max_steps = max_steps
        self.max_consecutive_errors = max_consecutive_errors

    def run(self) -> LoopReport:
        ctx = self.host.agent_context()
        ledger = self.host.ledger
        rep = LoopReport()
        consecutive = 0
        for i in range(self.max_steps):
            self.host.gateway.sweep()
            if self.host.budget.remaining().exhausted:
                rep.stop_reason = "budget"
                break
            ledger.record(LedgerKind.NOTE, ref="loop", charged=False, note=f"step {i} start")
            try:
                cont = self.improver.step(ctx, i)
                consecutive = 0
            except LeaseRejected as e:
                rep.rejected += 1
                consecutive += 1
                ledger.record(LedgerKind.NOTE, ref="loop", charged=False, note=f"step {i} rejected: {e.reason}",
                              data={"code": e.code})
                cont = True
            except BackendError as e:
                rep.infra_failures += 1
                ledger.record(LedgerKind.INFRA_FAILURE, ref="loop", charged=False, note=f"step {i}: {e}")
                cont = True
            except Exception as e:  # improver bug: record, keep going
                rep.errors += 1
                consecutive += 1
                ledger.record(LedgerKind.NOTE, ref="loop", charged=False, note=f"step {i} improver error: {e!r}",
                              data={"traceback": traceback.format_exc()[-4000:]})
                cont = True
            rep.steps = i + 1
            if cont is False:
                rep.stop_reason = "improver"
                break
            if consecutive >= self.max_consecutive_errors:
                rep.stop_reason = "consecutive_errors"
                break
        else:
            rep.stop_reason = "max_steps"
        self.host.gateway.sweep()
        rep.finished_at = time.time()
        ledger.record(LedgerKind.NOTE, ref="loop", charged=False, note=f"stop: {rep.stop_reason}",
                      data={"steps": rep.steps, "errors": rep.errors, "rejected": rep.rejected})
        return rep
