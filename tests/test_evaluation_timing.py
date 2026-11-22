"""The two timing allowances calibrated on epfl6 are defaults, not constants.

``script_lease.EVALUATION_ALLOWANCE_S`` (3600) and ``inbound.EVALUATION_OVERHEAD_S``
(120) sized one task's evaluations and applied to every task. A run sets them
in ``task_setup.options.overrides``, a task package in its task spec's
``extra``; the run wins, and with neither the numbers are what they were.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import inbound, script_lease
from multivac_rsi.compute.lease import LeaseState
from multivac_rsi.evaluation_timing import (EVALUATION_OVERHEAD_S, SCRIPT_EVALUATION_ALLOWANCE_S,
                                       check_allowances, evaluation_overhead_s, package_extra,
                                       script_evaluation_allowance_s)
from multivac_rsi.spec import strict_role_table
from multivac_rsi.task_setups import configured

ROOT = Path(__file__).resolve().parents[1]
EPFL6 = "epfl_lut6_synthesis_configured"


def test_the_defaults_are_the_epfl6_numbers():
    assert SCRIPT_EVALUATION_ALLOWANCE_S == script_lease.EVALUATION_ALLOWANCE_S == 3600
    assert EVALUATION_OVERHEAD_S == inbound.EVALUATION_OVERHEAD_S == 120.0
    assert script_evaluation_allowance_s() == 3600 and evaluation_overhead_s({}, {}) == 120.0


def test_the_first_section_that_sets_one_wins():
    run, package = {"evaluation_overhead_s": 30}, {"evaluation_overhead_s": 600, "script_evaluation_allowance_s": 7200}
    assert evaluation_overhead_s(run, package) == 30.0
    assert evaluation_overhead_s({}, package) == 600.0
    assert script_evaluation_allowance_s(run, package) == 7200


@pytest.mark.parametrize("value", [0, -1, True, "60", None])
def test_an_allowance_that_is_not_a_positive_number_is_refused(value):
    with pytest.raises(ValueError, match="positive number of seconds"):
        check_allowances({"evaluation_overhead_s": value}, "overrides")
    with pytest.raises(ValueError, match="overrides.script_evaluation_allowance_s"):
        configured._check_limits({"script_evaluation_allowance_s": value})


def test_the_configured_setup_carries_both_into_the_task_spec():
    # _LIMITS is the list of overrides that land in TaskSpec.extra under their own name.
    assert {"evaluation_overhead_s", "script_evaluation_allowance_s"} <= set(configured._LIMITS)
    configured._check_limits({"evaluation_overhead_s": 45, "script_evaluation_allowance_s": 5400})


class Compute:
    def __init__(self):
        self.specs = []

    def request(self, spec):
        self.specs.append(spec)
        return "lease-1"

    def wait(self, lease, state, timeout):
        return LeaseState.READY

    def release(self, lease):
        return None


def lease_timeout(tmp_path, extra):
    compute = Compute()
    host = SimpleNamespace(host_compute=lambda: compute, artifacts=None, run_dir=tmp_path,
                           trajectory_journal=lambda: None,
                           task=SimpleNamespace(default_image="img@sha256:" + "0" * 64, extra=extra,
                                                roles=strict_role_table(),
                                                budget=SimpleNamespace(max_cpu_per_lease=4)))
    leases = script_lease.for_host(host)
    definition = {"name": "sweep", "cpu": 1, "mem_gb": 2, "timeout_s": 60, "max_evaluations": 3,
                  "files": {}, "entry": "main.py"}
    with leases.session("ref", definition):
        pass
    return compute.specs[0].timeout_s - (script_lease.READY_TIMEOUT_S + 2 * 60 + 300)


def test_a_script_lease_is_held_for_the_allowance_the_task_spec_carries(tmp_path):
    assert lease_timeout(tmp_path / "a", {}) == 3 * 3600
    assert lease_timeout(tmp_path / "b", {"script_evaluation_allowance_s": 5400}) == 3 * 5400


def test_the_final_evaluation_estimate_reads_the_run_then_the_package(tmp_path):
    config = json.loads((ROOT / "examples/run_configs" / f"{EPFL6}.json").read_text(encoding="utf-8"))
    config["package"] = str(ROOT / "examples/task_packages/epfl_lut6_synthesis")
    assert package_extra(config["package"]).get("evaluation_overhead_s") is None
    default = inbound.final_evaluation_need_s(config)
    candidates = len(config["task_setup"]["options"]["final"]["candidates"]) + 1
    config["task_setup"]["options"].setdefault("overrides", {})["evaluation_overhead_s"] = 420
    assert inbound.final_evaluation_need_s(config) == default + candidates * (420 - 120)

    package = tmp_path / "package"
    package.mkdir()
    (package / "manifest.json").write_text(json.dumps({"task_spec": "spec.json"}), encoding="utf-8")
    (package / "spec.json").write_text(json.dumps({"extra": {"evaluation_overhead_s": 220}}), encoding="utf-8")
    config["package"] = str(package)
    assert inbound.final_evaluation_need_s(config) == default + candidates * (420 - 120)
    del config["task_setup"]["options"]["overrides"]["evaluation_overhead_s"]
    assert inbound.final_evaluation_need_s(config) == default + candidates * (220 - 120)
    assert package_extra(tmp_path / "missing") == {}
