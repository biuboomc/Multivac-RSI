from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # for `fakes`

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
    strict_role_table,
)

from fakes import FakeGpuBackend


def make_task(*, strict: bool, feedback=FeedbackGranularity.AGGREGATE,
              compute_mode=ComputeMode.INTERACTIVE_WORKER, train_gpu: int = 1, **kw) -> TaskSpec:
    roles = strict_role_table(train_gpu=train_gpu) if strict else dev_open_role_table(train_gpu=train_gpu)
    return TaskSpec(
        task_id="t-test", run_id="r-1", goal="test goal", domain="test",
        feedback=feedback, compute_mode=compute_mode,
        budget=kw.pop("budget", BudgetSpec(wall_s=600, gpu_s=10_000, llm_tokens=100_000, lease_count=100,
                                           max_concurrent_leases=4)),
        roles=roles, isolation_label="strict" if strict else "dev-open", **kw,
    )


@pytest.fixture
def dev_task() -> TaskSpec:
    return make_task(strict=False, train_gpu=0)


@pytest.fixture
def strict_task() -> TaskSpec:
    return make_task(strict=True, train_gpu=1)


@pytest.fixture
def local_backend(tmp_path) -> LocalProcessBackend:
    return LocalProcessBackend(tmp_path / "units")


@pytest.fixture
def fake_backend() -> FakeGpuBackend:
    return FakeGpuBackend()


@pytest.fixture
def host(dev_task, local_backend, tmp_path) -> Host:
    h = Host.create(dev_task, local_backend, tmp_path / "run")
    yield h
    h.close()


@pytest.fixture
def gpu_host(strict_task, fake_backend, tmp_path) -> Host:
    h = Host.create(strict_task, fake_backend, tmp_path / "run",
                    secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"})
    yield h
    h.close()
