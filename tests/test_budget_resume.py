"""Persisted budget accounting survives a controller restart."""

from __future__ import annotations

from pathlib import Path

from rsiplat.budget import Budget, Ledger, LedgerKind
from rsiplat.spec import BudgetSpec


class _Clocks:
    mono = 0.0
    wall = 1_000.0

    def monotonic(self) -> float:
        return self.mono

    def time(self) -> float:
        return self.wall


def test_ledger_load_and_budget_resume_restores_cumulative_usage(tmp_path: Path):
    clocks = _Clocks()
    path = tmp_path / "ledger.jsonl"
    spec = BudgetSpec(wall_s=50, gpu_s=20, llm_tokens=100, lease_count=5)

    ledger = Ledger(path)
    Budget(spec, ledger, clocks.monotonic, wall_clock=clocks.time)
    ledger.record(LedgerKind.LEASE, ref="lease-a", wall_s=4, gpu_s=8, charged=True)
    ledger.record(LedgerKind.LLM, ref="turn-1", tokens=13)
    clocks.wall = 1_012.0

    resumed_ledger = Ledger(path, load_existing=True)
    resumed = Budget.resume(spec, resumed_ledger, clocks.monotonic, wall_clock=clocks.time)
    remaining = resumed.remaining()

    assert remaining.wall_s == 38
    assert remaining.gpu_s == 12
    assert remaining.llm_tokens == 87
    assert remaining.leases == 4


def test_ledger_resume_ignores_partial_final_line(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(
        '{"ts": 1000, "kind": "note", "ref": "budget.start", '
        '"charged": false, "data": {"started_at_wall": 1000}}\n'
        '{"ts": ',
        encoding="utf-8",
    )
    ledger = Ledger(path, load_existing=True)
    assert len(list(ledger)) == 1
    assert ledger.of_kind(LedgerKind.NOTE)[0].ref == "budget.start"
