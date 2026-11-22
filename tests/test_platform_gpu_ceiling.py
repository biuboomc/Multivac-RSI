"""One run holds at most ``PLATFORM_MAX_CONCURRENT_GPUS`` GPUs at once: 8, the user's rule of 2026-11-19.

"At most eight single GPUs per run" is a platform limit on one run, not a
site value. The number lives in one constant: the budget refuses a ceiling
above it (so a task package declaring one fails the check-only launch), and
the gateway's one-scoring-GPU-past-the-ceiling allowance stops there too.
Before, the constant (4) was read only when a run split off an evaluation
allowance, and the gateway wrote its own 4.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from multivac_rsi.compute.lease import LeaseRejected, Role
from multivac_rsi.spec import PLATFORM_MAX_CONCURRENT_GPUS, BudgetSpec
from test_launch_readiness import CONFIGS, _check, _driver_key
from test_resource_limits import _host, _spec

ROOT = Path(__file__).resolve().parents[1]
LAYER_PACKAGE = ROOT / "examples/task_packages/rsi_layer"
LAYER_CONFIG = CONFIGS / "framing_fewshots_p006_labs_100.json"


def test_the_ceiling_is_eight():
    assert PLATFORM_MAX_CONCURRENT_GPUS == 8


def test_a_budget_above_the_ceiling_is_refused_and_at_it_is_not():
    assert BudgetSpec(wall_s=1, max_concurrent_gpus=8).max_concurrent_gpus == 8
    with pytest.raises(ValueError, match="max_concurrent_gpus=9 exceeds the platform ceiling of 8"):
        BudgetSpec(wall_s=1, max_concurrent_gpus=9)
    BudgetSpec(wall_s=1, max_concurrent_gpus=6, max_concurrent_eval_gpus=2)
    with pytest.raises(ValueError, match="exceeds the platform ceiling of 8"):
        BudgetSpec(wall_s=1, max_concurrent_gpus=6, max_concurrent_eval_gpus=3)


def test_no_other_source_writes_the_number():
    """The gateway and the launch check read the constant; neither writes ``min(4, ...)``."""
    for name in ("compute/gateway.py", "launch_readiness.py"):
        text = (ROOT / "src/multivac_rsi" / name).read_text(encoding="utf-8")
        assert not re.search(r"min\(\s*[0-9]+\s*,", text), name
        assert "PLATFORM_MAX_CONCURRENT_GPUS" in text, name


def test_the_scoring_allowance_stops_at_the_platform_ceiling(tmp_path):
    """At the ceiling the one-HEVAL-past-it allowance has no room; one below, it has one GPU."""
    full = _host(tmp_path / "full", max_concurrent_gpus=8, max_concurrent_leases=12)
    try:
        ctx = full.agent_context()
        trains = [ctx.compute.request(_spec(Role.TRAIN, gpu=1)) for _ in range(8)]
        with pytest.raises(LeaseRejected) as caught:
            full.host_compute().request(_spec(Role.HEVAL, gpu=1))
        assert "max_concurrent_gpus=8" in caught.value.reason
        for lid in trains:
            ctx.compute.release(lid)
    finally:
        full.close()
    below = _host(tmp_path / "below", max_concurrent_gpus=7, max_concurrent_leases=12)
    try:
        ctx = below.agent_context()
        trains = [ctx.compute.request(_spec(Role.TRAIN, gpu=1)) for _ in range(7)]
        heval = below.host_compute().request(_spec(Role.HEVAL, gpu=1))
        below.host_compute().release(heval)
        for lid in trains:
            ctx.compute.release(lid)
    finally:
        below.close()


def test_a_package_declaring_more_fails_the_check_only_launch(tmp_path, capsys, monkeypatch):
    package = tmp_path / "rsi_layer"
    shutil.copytree(LAYER_PACKAGE, package)
    spec_path = package / "task_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["budget"]["max_concurrent_gpus"] == 8  # the layer package sits at the ceiling
    spec["budget"]["max_concurrent_gpus"] = 9
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    _driver_key(monkeypatch, LAYER_CONFIG)
    code, report = _check(tmp_path, capsys, LAYER_CONFIG, {"package": str(package)})
    assert code != 0, report
    assert "platform ceiling of 8" in json.dumps(report)


def test_the_layer_package_at_the_ceiling_passes(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, LAYER_CONFIG)
    code, report = _check(tmp_path, capsys, LAYER_CONFIG)
    assert code == 0, report


def test_the_deploy_handover_counts_in_the_sum_with_the_evaluation_allowance():
    """max_concurrent_gpus=1 with max_concurrent_eval_gpus=7 looked like 8, but the gateway's deploy
    handover lets the work leases reach max(1, 2) = 2 beside 7 evaluation GPUs: 9 at once."""
    with pytest.raises(ValueError) as refused:
        BudgetSpec(wall_s=1, max_concurrent_gpus=1, max_concurrent_eval_gpus=7)
    message = str(refused.value)
    assert "(2 with the deploy handover allowance)" in message and "= 9" in message
    assert "platform ceiling of %d" % PLATFORM_MAX_CONCURRENT_GPUS in message
    BudgetSpec(wall_s=1, max_concurrent_gpus=1, max_concurrent_eval_gpus=6)
    BudgetSpec(wall_s=1, max_concurrent_gpus=2, max_concurrent_eval_gpus=6)
    # Nothing held, nothing to hand over: all eight may be evaluation's.
    BudgetSpec(wall_s=1, max_concurrent_gpus=0, max_concurrent_eval_gpus=8)
