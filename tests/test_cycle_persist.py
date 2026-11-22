"""Multi-round InnerLoop cycle persistence under ``.rsi/cycles.jsonl``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Role
from multivac_rsi.host import Host
from multivac_rsi.runner import CYCLES_REL, LAST_CYCLE_REL, CheckSpec, CycleRecord, HarnessExecutor, ImprovementPlan, Observation, read_cycles
from multivac_rsi.runner.cycle_history import format_history_for_prompt, persist_cycle
from multivac_rsi.runner.harness import HarnessMessage, HarnessTurnResult
from multivac_rsi.runner.loop_exec import WorkspaceObserver

from conftest import make_task


def _host(tmp_path: Path) -> Host:
    return Host.create(make_task(strict=False), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")








def test_read_cycles_api_and_format_history(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    obs = Observation(
        execution=HarnessTurnResult(
            messages=(HarnessMessage(role="assistant", content="hi"),),
            status="ok",
        ),
        checks=(),
        summary="exec=ok; checks=none",
        ok=True,
        meta={"heval_requested": False},
    )
    plan = ImprovementPlan(prompt="next", rationale="exec=ok", based_on_ok=True)
    persist_cycle(ws, cycle=0, observation=obs, improvement=plan, execution=obs.execution)
    persist_cycle(
        ws,
        cycle=1,
        observation=Observation(
            execution=HarnessTurnResult(messages=(), status="ok"),
            checks=(),
            summary="exec=ok; checks_failed=unit",
            ok=False,
            meta={"heval_requested": False},
        ),
        improvement=ImprovementPlan(prompt="fix unit", based_on_ok=False),
    )
    got = read_cycles(ws)
    assert len(got) == 2
    assert read_cycles(ws, limit=1)[0].cycle == 1
    block = format_history_for_prompt(got)
    assert "Recent cycles:" in block
    assert "#0 pass" in block
    assert "#1 fail" in block
