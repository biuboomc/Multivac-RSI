"""Persisted budget accounting survives a controller restart."""

from __future__ import annotations

from pathlib import Path
import json
import os

import pytest

from multivac_rsi.budget import Budget, Ledger, LedgerKind, LedgerIntegrityError
from multivac_rsi.spec import BudgetSpec


def _with_src_on_path(env):
    """Child interpreters import this checkout's src/, not whatever multivac_rsi the host may have installed.

    pyproject's ``pythonpath = ["src"]`` only reaches the pytest process itself.
    """
    src = str(Path(__file__).resolve().parents[1] / "src")
    return {**env, "PYTHONPATH": src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")}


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


def test_ledger_resume_refuses_partial_final_line(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(
        '{"ts": 1000, "kind": "note", "ref": "budget.start", '
        '"charged": false, "data": {"started_at_wall": 1000}}\n'
        '{"ts": ',
        encoding="utf-8",
    )
    with pytest.raises(LedgerIntegrityError,match='line 2'):
        Ledger(path, load_existing=True)


def test_explicit_charge_identity_survives_receipt_replay_and_restart(tmp_path):
    clocks=_Clocks()
    spec=BudgetSpec(wall_s=50,gpu_s=20,llm_tokens=100,lease_count=5)
    path=tmp_path/'ledger.jsonl'
    ledger=Ledger(path)
    budget=Budget(spec,ledger,clocks.monotonic,wall_clock=clocks.time)
    budget.charge_tokens(13,ref='model request',charge_id='request-1')
    budget.charge_tokens(13,ref='model request',charge_id='request-1')
    assert len(ledger.of_kind(LedgerKind.LLM))==1
    clocks.wall=1012
    restored=Ledger(path,load_existing=True)
    resumed=Budget.resume(spec,restored,clocks.monotonic,wall_clock=clocks.time)
    resumed.charge_tokens(13,ref='model request',charge_id='request-1')
    assert resumed.remaining().llm_tokens==87 and resumed.remaining().wall_s==38
    assert len(restored.of_kind(LedgerKind.LLM))==1
    with pytest.raises(LedgerIntegrityError,match='conflicts'):
        resumed.charge_tokens(14,ref='model request',charge_id='request-1')
    assert resumed.remaining().llm_tokens==87


def test_repeated_diagnostic_ref_is_not_a_charge_identity(tmp_path):
    ledger=Ledger(tmp_path/'ledger.jsonl')
    budget=Budget(BudgetSpec(wall_s=600,llm_tokens=100),ledger)
    budget.charge_tokens(7,ref='llm')
    budget.charge_tokens(7,ref='llm')
    assert budget.remaining().llm_tokens==86
    assert len(ledger.of_kind(LedgerKind.LLM))==2


def test_parallel_receipt_delivery_charges_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    ledger=Ledger(tmp_path/'ledger.jsonl')
    budget=Budget(BudgetSpec(wall_s=600,llm_tokens=100),ledger)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _:budget.charge_tokens(7,charge_id='stable-request'),range(32)))
    assert budget.remaining().llm_tokens==93
    assert len(ledger.of_kind(LedgerKind.LLM))==1


def test_lease_receipt_identity_prevents_double_accounting_after_restart(tmp_path):
    from multivac_rsi.compute.lease import LeaseId,LeaseReceipt,Role,LeaseState,Usage
    spec=BudgetSpec(wall_s=600,gpu_s=100,lease_count=5)
    path=tmp_path/'ledger.jsonl'
    receipt=LeaseReceipt(LeaseId('lease-fixed'),Role.TRAIN,LeaseState.RELEASED,
        queued_s=3,provisioning_s=2,held_s=4,gpu_count=2,usage=Usage(wall_s=4),infra_failure=False)
    original=Budget(spec,Ledger(path))
    original.charge_lease(receipt);original.charge_lease(receipt)
    resumed=Budget.resume(spec,Ledger(path,load_existing=True))
    resumed.charge_lease(receipt)
    assert resumed.remaining().gpu_s==92 and resumed.remaining().leases==4


def test_failed_lease_diagnostic_does_not_conflict_or_count_as_second_lease(tmp_path):
    from multivac_rsi.compute.lease import LeaseId, LeaseReceipt, Role, LeaseState, Usage
    spec = BudgetSpec(wall_s=600, gpu_s=100, lease_count=5)
    path = tmp_path / 'ledger.jsonl'
    receipt = LeaseReceipt(LeaseId('failed-lease'), Role.AGENT, LeaseState.FAILED,
        queued_s=3, provisioning_s=2, held_s=0, gpu_count=0,
        usage=Usage(), infra_failure=True)
    original = Budget(spec, Ledger(path))
    original.charge_tokens(13, charge_id='prior-request')
    original.charge_lease(receipt)
    original.ledger.record(LedgerKind.INFRA_FAILURE, ref='failed-lease',
        charged=False, note='scheduler failed before worker ready')
    before = path.read_bytes()
    resumed = Budget.resume(spec, Ledger(path, load_existing=True))
    assert path.read_bytes() == before
    assert resumed.remaining().leases == 4
    assert resumed.remaining().gpu_s == 100
    assert resumed.remaining().llm_tokens == spec.llm_tokens - 13
    resumed.charge_lease(receipt)
    assert path.read_bytes() == before


@pytest.mark.parametrize('change', [
    {'data': {'usage': {}}}, {'wall_s': 1}, {'gpu_s': 1},
    {'tokens': 1}, {'charged': True},
])
def test_non_diagnostic_failure_cannot_bypass_receipt_conflict(tmp_path, change):
    ledger = Ledger(tmp_path / 'ledger.jsonl')
    spec = BudgetSpec(wall_s=600, lease_count=5)
    Budget(spec, ledger)
    ledger.record(LedgerKind.INFRA_FAILURE, ref='failed-lease', charged=False,
        data={'queued_s': 3, 'provisioning_s': 2, 'usage': {}})
    row = {'charged': False, 'note': 'diagnostic', **change}
    ledger.record(LedgerKind.INFRA_FAILURE, ref='failed-lease', **row)
    with pytest.raises(LedgerIntegrityError, match='conflicts'):
        Budget.resume(spec, Ledger(ledger._path, load_existing=True))


@pytest.mark.parametrize('change',[
    {'tokens':-1},{'tokens':True},{'tokens':1.5},{'charged':'false'},
    {'wall_s':float('nan')},{'gpu_s':float('inf')},
    {'data':{'charge_id':''}},
])
def test_malformed_persisted_cost_is_not_silently_dropped(tmp_path,change):
    row={'ts':1000,'kind':'llm','ref':'request','tokens':3,'charged':True,**change}
    path=tmp_path/'ledger.jsonl';path.write_text(json.dumps(row)+'\n',encoding='utf-8')
    with pytest.raises(LedgerIntegrityError):Ledger(path,load_existing=True)


def test_duplicate_json_accounting_key_is_rejected(tmp_path):
    path=tmp_path/'ledger.jsonl'
    path.write_text('{"ts":1000,"kind":"llm","tokens":13,"tokens":0}\n',encoding='utf-8')
    with pytest.raises(LedgerIntegrityError):Ledger(path,load_existing=True)


def test_conflicting_duplicate_charge_in_persisted_ledger_refuses_resume(tmp_path):
    path=tmp_path/'ledger.jsonl'
    ledger=Ledger(path);spec=BudgetSpec(wall_s=600,llm_tokens=100)
    budget=Budget(spec,ledger)
    budget.charge_tokens(13,charge_id='request-1')
    ledger.record(LedgerKind.LLM,tokens=14,data={'charge_id':'request-1'})
    with pytest.raises(LedgerIntegrityError,match='conflicts'):
        Budget.resume(spec,Ledger(path,load_existing=True))


@pytest.mark.parametrize('n',[-1,True,1.5,float('nan')])
def test_invalid_new_token_charge_cannot_credit_or_change_budget(tmp_path,n):
    ledger=Ledger(tmp_path/'ledger.jsonl')
    budget=Budget(BudgetSpec(wall_s=600,llm_tokens=100),ledger)
    with pytest.raises(ValueError):budget.charge_tokens(n)
    assert budget.remaining().llm_tokens==100
    assert ledger.of_kind(LedgerKind.LLM)==[]


def test_new_controller_process_recognizes_already_recorded_request(tmp_path):
    import subprocess
    import sys
    path=tmp_path/'ledger.jsonl'
    budget=Budget(BudgetSpec(wall_s=600,llm_tokens=100),Ledger(path))
    budget.charge_tokens(13,charge_id='request-before-restart')
    program='''import json,sys
from multivac_rsi.budget import Budget,Ledger,LedgerKind
from multivac_rsi.spec import BudgetSpec
ledger=Ledger(sys.argv[1],load_existing=True)
budget=Budget.resume(BudgetSpec(wall_s=600,llm_tokens=100),ledger)
budget.charge_tokens(13,charge_id='request-before-restart')
print(json.dumps({'tokens':budget.remaining().llm_tokens,'records':len(ledger.of_kind(LedgerKind.LLM)),
    'started':ledger.of_kind(LedgerKind.NOTE)[0].data['started_at_wall']}))
'''
    result=subprocess.run([sys.executable,'-c',program,str(path)],
        capture_output=True,text=True,check=True,timeout=30,env=_with_src_on_path(os.environ))
    restored=json.loads(result.stdout)
    assert restored['tokens']==87 and restored['records']==1
    assert restored['started']==budget.ledger.of_kind(LedgerKind.NOTE)[0].data['started_at_wall']


def test_failed_fsync_requires_recovery_and_does_not_acknowledge_memory_charge(tmp_path,monkeypatch):
    import os
    path=tmp_path/'ledger.jsonl'
    spec=BudgetSpec(wall_s=600,llm_tokens=100)
    ledger=Ledger(path);budget=Budget(spec,ledger)
    original_sync=os.fsync
    def failed_sync(_descriptor):raise OSError('fixture uncertain durable write')
    monkeypatch.setattr(os,'fsync',failed_sync)
    with pytest.raises(OSError):budget.charge_tokens(13,charge_id='uncertain-write')
    assert budget.remaining().llm_tokens==100 and ledger.of_kind(LedgerKind.LLM)==[]
    with pytest.raises(LedgerIntegrityError,match='recovery required'):
        budget.charge_tokens(13,charge_id='uncertain-write')
    monkeypatch.setattr(os,'fsync',original_sync)
    resumed_ledger=Ledger(path,load_existing=True)
    resumed=Budget.resume(spec,resumed_ledger)
    resumed.charge_tokens(13,charge_id='uncertain-write')
    assert resumed.remaining().llm_tokens==87
    assert len(resumed_ledger.of_kind(LedgerKind.LLM))==1
