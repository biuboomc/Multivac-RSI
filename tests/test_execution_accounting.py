"""Private scopes share accounting, never each other's execution authority."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import BudgetSpec
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Role
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.run_authority import RunAuthorityError


def hosts(tmp_path, **limits):
    spec = BudgetSpec(**{'wall_s':600, 'gpu_s':10000, 'llm_tokens':10000, 'lease_count':20,
                       'max_concurrent_leases':4, 'max_concurrent_gpus':2, **limits})
    task = make_task(strict=False, train_gpu=1, budget=spec)
    root = Host.create(task, FakeGpuBackend(), tmp_path/'root')
    # Child declaration cannot enlarge the parent allowance.
    child_task = replace(task, budget=replace(spec, llm_tokens=1000000, max_concurrent_gpus=4))
    child = Host.create(child_task, FakeGpuBackend(), tmp_path/'root/private', accounting_host=root)
    return root, child


def lease(host, gpu=1):
    compute = host.host_compute()
    lid = compute.request(LeaseSpec(Role.TRAIN, 'fixture', timeout_s=60, gpu=gpu))
    compute.wait(lid, timeout_s=5)
    return lid


def test_short_ready_observation_timeout_keeps_original_lease(tmp_path):
    class QueuedBackend(FakeGpuBackend):
        def status(self, handle):
            return BackendState.PENDING

    task = make_task(strict=False, train_gpu=1)
    host = Host.create(task, QueuedBackend(), tmp_path / 'queued')
    try:
        compute = host.host_compute()
        lid = compute.request(LeaseSpec(Role.TRAIN, 'fixture', timeout_s=60, gpu=1))
        with pytest.raises(TimeoutError, match='wait until=READY timed out'):
            compute.wait(lid, 'READY', timeout_s=0.02)
        assert compute.state(lid).value == 'PROVISIONING'
    finally:
        host.close()


def test_shared_receipts_tokens_deadline_and_private_lease_lookup(tmp_path):
    root, child = hosts(tmp_path)
    try:
        assert child.budget is root.budget
        assert child.budget.deadline_at_wall == root.budget.deadline_at_wall
        lid = lease(child)
        with pytest.raises(KeyError):
            root.host_compute().state(lid)
        receipt = child.host_compute().release(lid)
        before = root.budget.remaining()
        root.budget.charge_lease(receipt)
        assert root.budget.remaining().leases == before.leases == 19
        child.budget.charge_tokens(13, charge_id='private-call')
        assert root.budget.remaining().llm_tokens == 9987
        assert any(e.ref == str(lid) for e in root.ledger)
        assert not any(e.ref == str(lid) for e in child.ledger)
    finally:
        child.close(); root.close()


def test_cross_scope_gpu_ceiling_and_child_close_preserves_root_lease(tmp_path):
    root, child = hosts(tmp_path)
    try:
        one = lease(root)
        two = lease(child)
        with pytest.raises(LeaseRejected, match='shared root GPU'):
            lease(child)
        child.close()
        assert not root.host_compute().state(one).terminal
        three = lease(root)
        root.host_compute().release(three)
        assert child.gateway._live_of(two).rec.state.terminal
    finally:
        child.close(); root.close()


def test_concurrent_cross_scope_admission_never_exceeds_root(tmp_path):
    root, child = hosts(tmp_path)
    def request(host):
        try: return lease(host)
        except LeaseRejected: return None
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(request, [root, child, root, child]))
        assert sum(x is not None for x in results) == 2
    finally:
        child.close(); root.close()


def test_shared_resume_keeps_root_usage_and_refuses_unlinked_resume(tmp_path):
    root, child = hosts(tmp_path)
    task, private_task = root.task, child.task
    child.budget.charge_tokens(17, charge_id='private-call')
    deadline = root.budget.deadline_at_wall
    child.close(); root.close()
    with pytest.raises(RunAuthorityError, match='requires its accounting Host'):
        Host.create(private_task, FakeGpuBackend(), child.run_dir, resume=True)
    resumed = Host.create(task, FakeGpuBackend(), root.run_dir, resume=True)
    linked = Host.create(private_task, FakeGpuBackend(), child.run_dir, resume=True, accounting_host=resumed)
    try:
        assert linked.budget.remaining().llm_tokens == 9983
        assert linked.budget.deadline_at_wall == deadline
        linked.budget.charge_tokens(17, charge_id='private-call')
        assert resumed.budget.remaining().llm_tokens == 9983
    finally:
        linked.close(); resumed.close()


def test_root_close_drains_private_leases_and_refuses_new_scope(tmp_path):
    root, child = hosts(tmp_path)
    lid = lease(child)
    root.close()
    assert child.gateway._live_of(lid).rec.state.terminal
    assert root.budget.remaining().leases == 19
    with pytest.raises(RunAuthorityError, match='closed'):
        Host.create(child.task, FakeGpuBackend(), root.run_dir/'another', accounting_host=root)
    assert not (root.run_dir/'another').exists()


@pytest.mark.parametrize('damage', ['missing', 'different'])
def test_missing_or_changed_accounting_binding_refused_before_allocation(tmp_path, damage):
    root, child = hosts(tmp_path)
    path = child.run_dir/'control/execution_accounting.json'
    child.close()
    if damage == 'missing': path.unlink()
    else:
        binding = json.loads(path.read_text()); binding['root_authority_sha256'] = 'other'
        path.write_text(json.dumps(binding))
    backend = FakeGpuBackend()
    try:
        with pytest.raises(RunAuthorityError, match='binding'):
            Host.create(child.task, backend, child.run_dir, resume=True, accounting_host=root)
        assert not backend.units
    finally:
        root.close()


@pytest.mark.parametrize('limits,expected', [({'max_concurrent_leases':1}, 'concurrent lease'),
                                           ({'lease_count':1}, 'lease budget')])
def test_cross_scope_cpu_leases_also_use_root_allowance(tmp_path, limits, expected):
    root, child = hosts(tmp_path, **limits)
    try:
        lease(root, gpu=0)
        with pytest.raises(LeaseRejected, match=expected):
            lease(child, gpu=0)
    finally:
        child.close(); root.close()
