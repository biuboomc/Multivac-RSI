"""Host/Gateway resource ceilings (BudgetSpec) — reject, never clamp."""
from __future__ import annotations

import pytest

from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Role
from multivac_rsi.host import Host
from multivac_rsi.spec import BudgetSpec

from conftest import make_task
from fakes import FakeGpuBackend


def _spec(role=Role.TRAIN, gpu=0, timeout=60, image="img"):
    return LeaseSpec(role=role, image=image, timeout_s=timeout, gpu=gpu)


def _host(tmp_path, *, max_gpu_per_lease=1, max_concurrent_gpus=1, max_concurrent_leases=4, train_gpu=8,
          max_cpu_per_lease=None):
    """Gateway ceilings via BudgetSpec; role table allows up to train_gpu so
    the Host ceiling is what we exercise (not role.max_gpu)."""
    budget = BudgetSpec(
        wall_s=600,
        gpu_s=10_000,
        llm_tokens=100_000,
        lease_count=100,
        max_concurrent_leases=max_concurrent_leases,
        max_gpu_per_lease=max_gpu_per_lease,
        max_concurrent_gpus=max_concurrent_gpus,
        max_cpu_per_lease=max_cpu_per_lease,
    )
    task = make_task(strict=True, train_gpu=train_gpu, budget=budget)
    backend = FakeGpuBackend(max_gpu=8)
    h = Host.create(
        task,
        backend,
        tmp_path / "run",
        secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"},
    )
    return h


def test_budget_spec_defaults_are_one_and_four():
    b = BudgetSpec(wall_s=1)
    assert b.max_gpu_per_lease == 1
    assert b.max_concurrent_gpus == 4
    assert b.max_cpu_per_lease is None


def test_reject_over_max_cpu_per_lease(tmp_path):
    h = _host(tmp_path, max_cpu_per_lease=4)
    try:
        ctx = h.agent_context()
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, cpu=8))
        assert ei.value.code == "resource_limit"
        assert "max_cpu_per_lease=4 exceeded (asked cpu=8)" in ei.value.reason
        assert ei.value.retryable is False
        lid = ctx.compute.request(LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, cpu=4))
        ctx.compute.release(lid)
    finally:
        h.close()


def test_no_cpu_ceiling_by_default(tmp_path):
    h = _host(tmp_path)
    try:
        ctx = h.agent_context()
        lid = ctx.compute.request(LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, cpu=16))
        ctx.compute.release(lid)
    finally:
        h.close()


def test_reject_over_max_gpu_per_lease(tmp_path):
    h = _host(tmp_path, max_gpu_per_lease=1, max_concurrent_gpus=8)
    try:
        ctx = h.agent_context()
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.TRAIN, gpu=2))
        assert ei.value.code == "resource_limit"
        assert "max_gpu_per_lease" in ei.value.reason
        assert ei.value.retryable is False
        assert "no silent clamp" in ei.value.reason
        # gpu=1 still allowed under per-lease=1
        lid = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        ctx.compute.release(lid)
        # gpu=0 always fine
        lid0 = ctx.compute.request(_spec(Role.ENV, gpu=0))
        ctx.compute.release(lid0)
    finally:
        h.close()


def test_reject_over_max_concurrent_gpus(tmp_path):
    h = _host(tmp_path, max_gpu_per_lease=1, max_concurrent_gpus=1)
    try:
        ctx = h.agent_context()
        a = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.WORKER, gpu=1))
        assert ei.value.code == "resource_limit"
        assert "max_concurrent_gpus" in ei.value.reason
        assert ei.value.retryable is True
        assert "no silent clamp" in ei.value.reason
        assert f"existing_train={a}" in ei.value.reason
        ctx.compute.release(a)
        # After release, another gpu=1 is allowed
        b = ctx.compute.request(_spec(Role.WORKER, gpu=1))
        ctx.compute.release(b)
    finally:
        h.close()


def test_concurrent_zero_gpu_leases_do_not_consume_gpu_quota(tmp_path):
    h = _host(tmp_path, max_gpu_per_lease=1, max_concurrent_gpus=1, max_concurrent_leases=4)
    try:
        ctx = h.agent_context()
        leases = [ctx.compute.request(_spec(Role.ENV, gpu=0)) for _ in range(3)]
        # Still can take one gpu=1 while zero-gpu leases are live
        g = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        for l in leases:
            ctx.compute.release(l)
        ctx.compute.release(g)
    finally:
        h.close()


def test_max_concurrent_leases_still_enforced(tmp_path):
    h = _host(tmp_path, max_concurrent_leases=2, max_concurrent_gpus=8)
    try:
        ctx = h.agent_context()
        a = ctx.compute.request(_spec(Role.ENV, gpu=0))
        b = ctx.compute.request(_spec(Role.ENV, gpu=0))
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.ENV, gpu=0))
        assert ei.value.code == "quota"
        ctx.compute.release(a)
        ctx.compute.release(b)
    finally:
        h.close()


def test_host_heval_one_gpu_past_train_ceiling(tmp_path):
    """Two 1-GPU trains fill conc=2. Host HEVAL still gets one GPU; a third train does not."""
    h = _host(tmp_path, max_gpu_per_lease=1, max_concurrent_gpus=2, max_concurrent_leases=8)
    try:
        ctx = h.agent_context()
        trains = [ctx.compute.request(_spec(Role.TRAIN, gpu=1)) for _ in range(2)]
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        assert ei.value.code == "resource_limit"
        assert "max_concurrent_gpus=2" in ei.value.reason
        host = h.host_compute()
        heval = host.request(_spec(Role.HEVAL, gpu=1))
        with pytest.raises(LeaseRejected) as ei2:
            host.request(_spec(Role.HEVAL, gpu=1))
        assert ei2.value.code == "resource_limit"
        host.release(heval)
        for lid in trains:
            ctx.compute.release(lid)
    finally:
        h.close()


def test_reject_fifth_concurrent_gpu_under_ceiling_four(tmp_path):
    """Dean default: concurrent<=4 with per-lease=1; 5th GPU rejected."""
    h = _host(tmp_path, max_gpu_per_lease=1, max_concurrent_gpus=4, max_concurrent_leases=8)
    try:
        ctx = h.agent_context()
        held = [ctx.compute.request(_spec(Role.TRAIN, gpu=1)) for _ in range(4)]
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.WORKER, gpu=1))
        assert ei.value.code == "resource_limit"
        assert "max_concurrent_gpus" in ei.value.reason
        for lid in held:
            ctx.compute.release(lid)
    finally:
        h.close()
