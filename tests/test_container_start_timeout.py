"""Unit tests for fail-closed container timeouts and configurable start timeout."""
from __future__ import annotations

import math

import pytest

from multivac_rsi.compute import containers as containers_mod
from multivac_rsi.compute import scp_profile
from multivac_rsi.compute.containers import (
    ContainerCommandError,
    ContainerResult,
    LeaseContainers,
    NestedContainerOps,
    container_capabilities,
)
from multivac_rsi.compute.lease import ExecResult


def _ops():
    runs: list[tuple[str, list[str], float, str | None]] = []

    def run(handle, argv, timeout_s, stdin_text):
        runs.append((handle, list(argv), timeout_s, stdin_text))
        return ExecResult(0, "", "", 0.1)

    ops = NestedContainerOps(
        run,
        lambda *_a: None,
        lambda *_a: None,
        staging_root="/tmp/rsi-nested",
    )
    return ops, runs


def test_invoke_raises_container_command_error_on_timeout_when_check_true():
    def call(capability_id, **arguments):
        return {
            "exit_code": 124,
            "stdout": "pulling layer",
            "stderr": "secret-tok-1234 timed out",
            "timed_out": True,
        }

    boxes = LeaseContainers(call, label="wcw")

    with pytest.raises(ContainerCommandError, match=r"wcw container run timed out") as start_exc:
        boxes.start("box-run", "img", cpus=1, mem_gb=1, secrets=("secret-tok-1234",))
    assert "secret-tok-1234" not in str(start_exc.value)
    assert "[REDACTED]" in str(start_exc.value)
    assert "box-run" in boxes.started
    boxes.close()
    assert not boxes.started

    with pytest.raises(ContainerCommandError, match=r"wcw container exec timed out"):
        boxes.exec("box-exec", ["sleep", "10"], check=True)

    with pytest.raises(ContainerCommandError, match=r"wcw container copy_in timed out"):
        boxes.copy_in("box-cp", "/host/src", "/in")

    with pytest.raises(ContainerCommandError, match=r"wcw container copy_out timed out"):
        boxes.copy_out("box-cp", "/out", "/host/dst")


def test_lease_cleans_up_partially_created_container_when_start_times_out():
    calls: list[tuple[str, dict]] = []

    def call(capability_id, **arguments):
        calls.append((capability_id, dict(arguments)))
        if capability_id == "compute.container.run":
            return {"exit_code": 124, "stdout": "", "stderr": "pull timed out", "timed_out": True}
        return {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}

    boxes = LeaseContainers(call, label="wcw")
    with pytest.raises(ContainerCommandError, match=r"wcw container run timed out"):
        with boxes.lease("box-lease", "img", cpus=1, mem_gb=1):
            pytest.fail("lease body must not execute when start times out")

    assert [cap for cap, _ in calls] == ["compute.container.run", "compute.container.remove"]
    assert not boxes.started


def test_invoke_returns_timed_out_result_when_check_false():
    def call(capability_id, **arguments):
        return {
            "exit_code": 124,
            "stdout": "partial secret-tok-5678",
            "stderr": "deadline hit",
            "timed_out": True,
        }

    boxes = LeaseContainers(call, label="wcw")
    exec_res = boxes.exec("box", ["true"], secrets=("secret-tok-5678",), check=False)
    assert exec_res == ContainerResult(-1, "partial [REDACTED]", "deadline hit", True)

    copy_in_res = boxes.copy_in("box", "/a", "/b", secrets=("secret-tok-5678",), check=False)
    assert copy_in_res == ContainerResult(-1, "partial [REDACTED]", "deadline hit", True)

    copy_out_res = boxes.copy_out("box", "/a", "/b", secrets=("secret-tok-5678",), check=False)
    assert copy_out_res == ContainerResult(-1, "partial [REDACTED]", "deadline hit", True)


def test_start_default_timeout_is_900_and_custom_timeout_flows_end_to_end():
    assert getattr(containers_mod, "DEFAULT_START_TIMEOUT_S", None) == 900

    sent: list[dict] = []
    boxes = LeaseContainers(lambda _cap, **arguments: sent.append(dict(arguments)) or {"exit_code": 0})

    boxes.start("box-default", "img", cpus=1, mem_gb=1)
    assert sent[-1]["timeout_s"] == 900

    run_schema = {
        item["capability_id"]: item for item in container_capabilities()
    }["compute.container.run"]["input_schema"]
    assert scp_profile.validate(run_schema, {"handle": "h", **sent[-1]}) == []
    # Existing callers omitting timeout_s remain valid.
    without_timeout = {k: v for k, v in sent[-1].items() if k != "timeout_s"}
    assert scp_profile.validate(run_schema, {"handle": "h", **without_timeout}) == []

    boxes.start("box-custom", "img", cpus=1, mem_gb=1, timeout_s=1200)
    assert sent[-1]["timeout_s"] == 1200

    with boxes.lease("box-lease", "img", cpus=1, mem_gb=1, timeout_s=1500):
        pass
    assert sent[-2]["timeout_s"] == 1500

    ops, runs = _ops()
    ops.call(
        "compute.container.run",
        {
            "handle": "h",
            "name": "box-default",
            "image": "img",
            "cpus": 1,
            "mem_gb": 1,
            "network": "default",
            "command": ["sleep", "9"],
        },
    )
    assert runs[-1][2] == 900

    ops.call(
        "compute.container.run",
        {
            "handle": "h",
            "name": "box-custom",
            "image": "img",
            "cpus": 1,
            "mem_gb": 1,
            "network": "default",
            "command": ["sleep", "9"],
            "timeout_s": 1200,
        },
    )
    assert runs[-1][2] == 1200


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1, -0.5, True, False, math.nan, math.inf, -math.inf, None, "900"],
)
def test_invalid_start_timeout_is_rejected_fail_closed(bad_timeout):
    calls: list[tuple[str, dict]] = []
    boxes = LeaseContainers(lambda cap, **arguments: calls.append((cap, dict(arguments))) or {"exit_code": 0})

    with pytest.raises(ValueError):
        boxes.start("box-bad", "img", cpus=1, mem_gb=1, timeout_s=bad_timeout)
    assert calls == []
    with pytest.raises(ValueError):
        with boxes.lease("box-bad-lease", "img", cpus=1, mem_gb=1, timeout_s=bad_timeout):
            pass
    assert all(cap != "compute.container.run" for cap, _ in calls)
    assert not boxes.started

    ops, runs = _ops()
    with pytest.raises(ValueError):
        ops.call(
            "compute.container.run",
            {
                "handle": "h",
                "name": "box-bad",
                "image": "img",
                "cpus": 1,
                "mem_gb": 1,
                "network": "default",
                "command": ["sleep", "9"],
                "timeout_s": bad_timeout,
            },
        )
    assert runs == []
