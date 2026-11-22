"""Evaluation gets its own GPU allowance, so training cannot crowd out the score."""
from __future__ import annotations

import pytest

from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Role
from multivac_rsi.host import Host
from multivac_rsi.spec import BudgetSpec

from conftest import make_task
from fakes import FakeGpuBackend


def _spec(role=Role.TRAIN, gpu=0, timeout=60, image="img"):
    return LeaseSpec(role=role, image=image, timeout_s=timeout, gpu=gpu)


def _host(tmp_path, *, max_concurrent_gpus=4, max_concurrent_eval_gpus=None):
    budget = BudgetSpec(
        wall_s=600, gpu_s=10_000, llm_tokens=100_000, lease_count=100,
        max_concurrent_leases=8, max_gpu_per_lease=1,
        max_concurrent_gpus=max_concurrent_gpus,
        max_concurrent_eval_gpus=max_concurrent_eval_gpus,
    )
    task = make_task(strict=True, train_gpu=8, budget=budget)
    return Host.create(
        task, FakeGpuBackend(max_gpu=8), tmp_path / "run",
        secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"},
    )


def test_a_shared_ceiling_lets_the_score_eat_a_training_slot(tmp_path):
    """Current behaviour, kept: one allowance, so the two compete."""
    h = _host(tmp_path, max_concurrent_gpus=2)
    try:
        score = h.host_compute().request(_spec(Role.HEVAL, gpu=1))
        ctx = h.agent_context()
        first = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        assert "max_concurrent_gpus=2" in ei.value.reason
        ctx.compute.release(first)
        h.host_compute().release(score)
    finally:
        h.close()


def test_a_separate_allowance_keeps_the_score_out_of_the_training_ceiling(tmp_path):
    """The score holds a GPU and training still gets its full allowance."""
    h = _host(tmp_path, max_concurrent_gpus=2, max_concurrent_eval_gpus=1)
    try:
        score = h.host_compute().request(_spec(Role.HEVAL, gpu=1))
        ctx = h.agent_context()
        held = [ctx.compute.request(_spec(Role.TRAIN, gpu=1)) for _ in range(2)]
        for lid in held:
            ctx.compute.release(lid)
        h.host_compute().release(score)
    finally:
        h.close()


def test_a_separate_allowance_admits_a_second_score_the_overdraft_refused(tmp_path):
    """The one-past-the-ceiling exception admits one HEVAL; an allowance of 2 admits two."""
    h = _host(tmp_path, max_concurrent_gpus=2, max_concurrent_eval_gpus=2)
    try:
        host_c = h.host_compute()
        scores = [host_c.request(_spec(Role.HEVAL, gpu=1)) for _ in range(2)]
        for lid in scores:
            host_c.release(lid)
    finally:
        h.close()


def test_the_evaluation_allowance_is_a_ceiling_not_a_bypass(tmp_path):
    h = _host(tmp_path, max_concurrent_gpus=2, max_concurrent_eval_gpus=1)
    try:
        host_c = h.host_compute()
        score = host_c.request(_spec(Role.HEVAL, gpu=1))
        with pytest.raises(LeaseRejected) as ei:
            host_c.request(_spec(Role.HEVAL, gpu=1))
        assert "max_concurrent_eval_gpus=1" in ei.value.reason
        host_c.release(score)
    finally:
        h.close()


def test_separating_the_allowances_cannot_raise_the_total():
    from multivac_rsi.spec import PLATFORM_MAX_CONCURRENT_GPUS as ceiling
    with pytest.raises(ValueError) as ei:
        BudgetSpec(wall_s=600, max_concurrent_gpus=ceiling, max_concurrent_eval_gpus=1)
    assert "exceeds the platform ceiling of %d" % ceiling in str(ei.value)
    BudgetSpec(wall_s=600, max_concurrent_gpus=ceiling - 1, max_concurrent_eval_gpus=1)


def test_an_unset_allowance_changes_nothing():
    b = BudgetSpec(wall_s=1)
    assert b.max_concurrent_eval_gpus is None
    assert b.max_concurrent_gpus == 4
