"""Whole inner loop on the local backend, driving the toy example's improver."""

import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[1] / "examples" / "toy_primes"
sys.path.insert(0, str(EXAMPLE))

from improver import VERSIONS, ScriptedImprover  # noqa: E402
from run import hidden_eval, make_task  # noqa: E402

from rsiplat.archive import NodeState  # noqa: E402
from rsiplat.budget import LedgerKind  # noqa: E402
from rsiplat.candidate import Candidate, CandidateKind  # noqa: E402
from rsiplat.compute.backends.local import LocalProcessBackend  # noqa: E402
from rsiplat.compute.lease import LeaseRejected  # noqa: E402
from rsiplat.host import Host  # noqa: E402
from rsiplat.loop import InnerLoop  # noqa: E402
from rsiplat.spec import FeedbackGranularity  # noqa: E402


def test_toy_loop_improves_and_stays_within_boundaries(tmp_path):
    host = Host.create(make_task(FeedbackGranularity.AGGREGATE), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")
    seed = Candidate.new(CandidateKind.CODE, [host.artifacts.add_text("def solve(n):\n    return 0\n", "solve.py")])
    host.archive.seed(seed, 0.0)
    rep = InnerLoop(host, ScriptedImprover(try_worker=True), max_steps=len(VERSIONS) + 2).run()
    assert rep.stop_reason == "improver" and rep.errors == 0 and rep.rejected == 0
    nodes = host.archive.nodes()
    assert len(nodes) == len(VERSIONS) + 1
    assert nodes[-1].inner_score == 1.0
    # hidden eval from the host side; sieve version is exact on hidden items
    scores = hidden_eval(host, nodes[-1].candidate)
    assert scores and all(v == 1.0 for v in scores.values())
    # the worker session ran and one command was denied + ledgered
    cmds = host.ledger.of_kind(LedgerKind.SESSION_CMD)
    assert len(cmds) == 2 and cmds[1].data["denied"]
    # the agent could not have asked for HEVAL itself
    from rsiplat.compute.lease import LeaseSpec, Role
    with pytest.raises(LeaseRejected):
        host.agent_context().compute.request(LeaseSpec(role=Role.HEVAL, image="x", timeout_s=10))
    # all leases closed
    assert host.gateway.active_leases() == []
    host.close()


def test_loop_survives_improver_exceptions(host):
    class Broken:
        def step(self, ctx, i):
            raise RuntimeError("agent bug")

    rep = InnerLoop(host, Broken(), max_steps=20, max_consecutive_errors=3).run()
    assert rep.stop_reason == "consecutive_errors" and rep.errors == 3 and rep.steps == 3


def test_loop_stops_on_budget(tmp_path):
    from rsiplat.spec import BudgetSpec
    from conftest import make_task as mk
    task = mk(strict=False, train_gpu=0, budget=BudgetSpec(wall_s=600, lease_count=2, max_concurrent_leases=2))
    host = Host.create(task, LocalProcessBackend(tmp_path / "u"), tmp_path / "r")

    class UsesLeases:
        def step(self, ctx, i):
            from rsiplat.compute.lease import LeaseSpec, Role
            with ctx.compute.lease(LeaseSpec(role=Role.ENV, image="x", timeout_s=30)):
                pass
            return True

    rep = InnerLoop(host, UsesLeases(), max_steps=10).run()
    assert rep.stop_reason == "budget" and rep.steps == 2
    host.close()
