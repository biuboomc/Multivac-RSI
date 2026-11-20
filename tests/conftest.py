from __future__ import annotations

import sys
import socket
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # for `fakes`

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
    strict_role_table,
)

from fakes import FakeGpuBackend
from harness_double import ENGINE as DOUBLE_ENGINE, DoubleHarness


@pytest.fixture(autouse=True, scope="session")
def _an_image_that_carries_the_agent_command(tmp_path_factory):
    """The test process stands for an agent-runner image built from this checkout.

    A runner started for a session with a gate refuses an image that has no
    ``multivac-rsi`` command (``runner.main.assert_image_carries_the_agent_command``):
    such an image predates the rename. Tests run from the source tree, where no
    console script is installed, so without this every test that starts a real
    runner would be refused for a reason it is not about. A test of the refusal
    itself sets ``PATH`` to what its image offers.
    """
    import os
    from multivac_rsi.runner.main import AGENT_COMMAND
    directory = tmp_path_factory.mktemp("image-bin")
    command = directory / AGENT_COMMAND
    command.write_text("#!/bin/sh\nexec python3 -m multivac_rsi \"$@\"\n", encoding="utf-8")
    command.chmod(0o755)
    before = os.environ.get("PATH", "")
    os.environ["PATH"] = str(directory) + os.pathsep + before
    yield
    os.environ["PATH"] = before


@pytest.fixture(autouse=True)
def _register_harness_double(monkeypatch):
    """Expose the test-only ``double`` adapter next to the real engines.

    One registration in the one registry.  It used to take three -- the
    engine table, the copy of it in ``multivac_rsi.runner``, and the set of
    engines that are seeded platform skills -- because those were separate
    statements of the same thing.
    """
    from multivac_rsi.harness_engine import harness_engine_classes

    monkeypatch.setitem(harness_engine_classes(), DOUBLE_ENGINE, DoubleHarness)


def pytest_collection_modifyitems(items):
    """The local Unix-socket gate is exercised on Linux, not Windows."""
    if hasattr(socket, "AF_UNIX"):
        return
    unix_modules = (
        "tests/test_agent_cli.py::",
        "tests/test_agent_gate_tcp.py::",
        "tests/test_connect_cli_executor.py::",
    )
    unix_cases = {
        "tests/test_agent_cpu.py::test_cpu_worker_injects_tcp_gate_not_host_home",
        "tests/test_agent_cpu.py::test_cpu_worker_refuses_home_and_unix_gate_before_lease",
        "tests/test_deploy_handover.py::test_agent_gate_rejects_deploy_request",
        "tests/test_deploy_handover.py::test_agent_gate_handover_stop_requires_initiator_eq_next_gen",
        "tests/test_eval_broker_gate.py::test_eval_cli_and_audit_kind",
        "tests/test_harness_gate_skills.py::test_harness_side_lease_connect_smoke",
    }
    mark = pytest.mark.skip(reason="requires Unix-domain AgentGate sockets")
    for item in items:
        nodeid = item.nodeid.replace("\\", "/")
        if nodeid.startswith(unix_modules) or nodeid in unix_cases:
            item.add_marker(mark)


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
