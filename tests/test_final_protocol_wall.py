"""A fixed final protocol that has started is not refused by the run wall.

inb-e4-epfl6-20261112c: the Agent session ended on time at run_deadline_at
(14:32:41Z, the wall less final_reserve_s 1800). The Host then waited for a
Gate evaluation already running (until 14:48:43), measured the baseline
(14:48:48-14:52:04), and started the selected candidate's four shards. Its
solver leases ran up to 1149 s, past the wall (15:02:2xZ); the checker leases
asked for afterwards were refused with "budget exhausted" by the evaluator
host, whose wall is the run's (evaluator_host/ledger.jsonl 15:04:56 and
15:11:15; final_evaluation/selected/backend_state.json "evaluation compute
refused: budget exhausted"). The wall the reserve was kept for ended the
measurement it was kept for.

So while the fixed final protocol runs, Host-requested leases are admitted past
the wall, each with a ledger note; lease counts and every other check still
apply, the Agent's compute is still refused, and the wall holds again once
finalization returns.
"""
import json

import pytest

from multivac_rsi.compute.gateway import final_protocol, final_protocol_open
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Role

PAST_WALL = "admitted past the run wall for the fixed final protocol"


def _spec():
    return LeaseSpec(role=Role.HEVAL, image="img", timeout_s=60, gpu=0)


def _past_wall(host, monkeypatch):
    budget = host.gateway.budget
    monkeypatch.setattr(budget, "elapsed_s", lambda: budget.spec.wall_s + 60.0)


def test_past_the_wall_host_compute_is_refused_outside_the_final_protocol(gpu_host, monkeypatch):
    _past_wall(gpu_host, monkeypatch)
    with pytest.raises(LeaseRejected, match="budget exhausted"):
        gpu_host.host_compute().request(_spec())


def test_a_started_final_protocol_may_finish_past_the_wall(gpu_host, monkeypatch):
    _past_wall(gpu_host, monkeypatch)
    with final_protocol("fixed final protocol"):
        assert final_protocol_open()
        lid = gpu_host.host_compute().request(_spec())
        assert gpu_host.gateway.state(lid) == LeaseState.READY
    assert not final_protocol_open()
    notes = [entry for entry in gpu_host.gateway.budget.ledger if entry.note == PAST_WALL]
    assert [entry.ref for entry in notes] == [str(lid)]
    # Closed again: the wall holds for whatever comes after finalization.
    with pytest.raises(LeaseRejected, match="budget exhausted"):
        gpu_host.host_compute().request(_spec())


def test_the_final_protocol_still_counts_leases(gpu_host, monkeypatch):
    budget = gpu_host.gateway.budget
    monkeypatch.setattr(budget, "_leases", budget.spec.lease_count)
    with final_protocol("fixed final protocol"):
        with pytest.raises(LeaseRejected, match="budget exhausted"):
            gpu_host.host_compute().request(_spec())


def test_the_final_protocol_closes_when_finalization_raises():
    with pytest.raises(RuntimeError):
        with final_protocol("fixed final protocol"):
            raise RuntimeError("finalization failed")
    assert not final_protocol_open()


def test_the_controller_runs_finalization_inside_the_final_protocol(tmp_path, monkeypatch):
    from multivac_rsi.run_config import RunConfig, run_from_config
    from multivac_rsi.task_setup import DefaultTaskSetup
    from test_run_config import setup_config, worker_settings
    path, raw = setup_config(tmp_path)
    raw['agent'].update(transport='compute_worker', worker=worker_settings())
    raw['task_setup'] = {'plugin': 'custom', 'options': {'asset': 'public'}}
    path.write_text(json.dumps(raw))
    seen = []

    class Setup(DefaultTaskSetup):
        def finalize(self, host, package, report):
            seen.append(final_protocol_open())
            return {'ok': True}

    class Entry:
        name = 'custom'
        def load(self):
            return lambda asset: Setup()
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',
                        lambda: {'multivac_rsi.task_setups': [Entry()]})

    def launch(host, spec, worker, *, stage_dir, on_ready, finalize_context=None):
        on_ready(host.host_compute(), 'lease-test')
        return {'ok': True, 'stop': 'agent'}
    monkeypatch.setattr('multivac_rsi.agent_worker.run_configured_worker', launch)
    run_from_config(RunConfig.load(path))
    assert seen == [True] and not final_protocol_open()
