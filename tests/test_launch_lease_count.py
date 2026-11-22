"""The launch check counts how many leases are live at once (platform line P1, 〇.9 class 1).

The gateway refuses a lease past the run's ``max_concurrent_leases``
(``gateway.request``: "max concurrent leases (N) reached"), hours into a run.
Nothing before launch counted them: the GPU check reads the leases a
configuration declares and compares GPUs only, and a 0-GPU lease -- the AISLE
harness evaluation's session lease -- counts against the lease ceiling just
the same. With ``max_parallel_evaluations`` an evaluation plugin holds N sets
of its leases at once, beside the ones the run keeps for the whole Agent
session; the GPU side multiplies the same way.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi import launch_readiness as readiness
from multivac_rsi.launch_readiness import LaunchRefusal
from multivac_rsi.spec import BudgetSpec
from test_launch_readiness import PLAN_HARNESS, _check, _driver_key

HELD = [{"label": "the Agent's worker lease (agent.worker)", "gpu": 0, "role": "agent"},
        {"label": "the managed Driver service 'managed-vllm'", "gpu": 1, "role": "deploy"}]
SESSION_LEASE = [{"label": "the evaluated sessions' lease", "gpu": 0, "role": "env"}]


class Plugin:
    def __init__(self, parallel=None):
        if parallel is not None:
            self.max_parallel_evaluations = parallel


# ---- the lease count -----------------------------------------------------------
def test_leases_held_for_the_session_plus_each_running_evaluation_fit_the_ceiling():
    out = readiness.check_lease_demand(BudgetSpec(wall_s=10, max_concurrent_leases=4), held=HELD,
                                       evaluation=SESSION_LEASE, parallel=2)
    assert out["max_concurrent_leases"] == 4 and out["at_once"] == 4
    assert out["parallel_evaluations"] == 2
    assert [lease["lease"] for lease in out["held"]] == [lease["label"] for lease in HELD]


def test_too_many_leases_at_once_are_refused_with_what_each_part_takes():
    with pytest.raises(LaunchRefusal) as caught:
        readiness.check_lease_demand(BudgetSpec(wall_s=10, max_concurrent_leases=3), held=HELD,
                                     evaluation=SESSION_LEASE, parallel=2)
    message = caught.value.public_message
    assert "4 leases at once" in message and "max_concurrent_leases=3" in message
    assert "2 held for the whole session" in message
    assert "the Agent's worker lease (agent.worker)" in message and "'managed-vllm'" in message
    assert "2 evaluations at once (max_parallel_evaluations) x 1 lease each" in message
    assert "the evaluated sessions' lease" in message
    assert "raise it in overrides.budget" in message


def test_a_package_ceiling_on_leases_says_how_to_lift_it():
    with pytest.raises(LaunchRefusal, match="a ceiling the task package declares"):
        readiness.check_lease_demand(BudgetSpec(wall_s=10, max_concurrent_leases=2), held=HELD,
                                     evaluation=SESSION_LEASE, ceilings={"max_concurrent_leases"})


def test_an_on_demand_lease_beside_a_full_session_is_refused():
    with pytest.raises(LaunchRefusal, match="a training lease \\(trl\\) would be lease 3 of"):
        readiness.check_lease_demand(BudgetSpec(wall_s=10, max_concurrent_leases=2), held=HELD,
                                     on_demand=[("a training lease (trl)", 1)])


def test_one_evaluation_at_a_time_is_the_default():
    one = readiness.check_lease_demand(BudgetSpec(wall_s=10, max_concurrent_leases=3), held=HELD,
                                       evaluation=SESSION_LEASE)
    assert one["at_once"] == 3 and "parallel_evaluations" not in one


def test_parallel_evaluations_are_read_from_the_plugin():
    assert readiness.declared_parallel_evaluations("p", Plugin()) == 1
    assert readiness.declared_parallel_evaluations("p", None) == 1
    assert readiness.declared_parallel_evaluations("p", Plugin(3)) == 3
    for bad in (0, -1, True, 1.5, "2"):
        with pytest.raises(TypeError, match="max_parallel_evaluations"):
            readiness.declared_parallel_evaluations("p", Plugin(bad))


# ---- the GPU side, N times over ------------------------------------------------------
SERVING = [{"label": "the lease serving each candidate (serve.gpu)", "gpu": 1, "role": "deploy"}]


def test_n_evaluations_each_serving_a_candidate_need_n_times_the_gpus():
    budget = BudgetSpec(wall_s=10, max_concurrent_gpus=2)
    driver = [("the managed Driver service 'managed-vllm'", 1)]
    fits = readiness.check_gpu_demand(budget, held=driver, on_demand=[], evaluation=SERVING)
    assert "parallel_evaluations" not in fits
    with pytest.raises(LaunchRefusal) as caught:
        readiness.check_gpu_demand(budget, held=driver, on_demand=[], evaluation=SERVING, parallel=2)
    message = caught.value.public_message
    assert "2 evaluations at once (max_parallel_evaluations)" in message
    assert "need 2 GPU while" in message and "so 3 at once, over max_concurrent_gpus=2" in message
    roomy = readiness.check_gpu_demand(BudgetSpec(wall_s=10, max_concurrent_gpus=3), held=driver,
                                       on_demand=[], evaluation=SERVING, parallel=2)
    assert roomy["parallel_evaluations"] == 2


def test_the_one_lease_allowances_do_not_stretch_to_n_leases():
    """The gateway lets one 1-GPU heval lease sit one GPU past the ceiling; a second may not."""
    budget = BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=1)
    heval = [{"label": "the scoring lease", "gpu": 1, "role": "heval"}]
    readiness.check_gpu_demand(budget, held=[("driver", 1)], on_demand=[], evaluation=heval)
    with pytest.raises(LaunchRefusal, match="so 3 at once"):
        readiness.check_gpu_demand(budget, held=[("driver", 1)], on_demand=[], evaluation=heval, parallel=2)
    capped = BudgetSpec(wall_s=10, max_concurrent_gpus=2, max_concurrent_eval_gpus=1)
    readiness.check_gpu_demand(capped, held=[], on_demand=[], evaluation=heval)
    with pytest.raises(LaunchRefusal, match="max_concurrent_eval_gpus=1"):
        readiness.check_gpu_demand(capped, held=[], on_demand=[], evaluation=heval, parallel=2)


# ---- through the controller's --check-plugins --------------------------------------------
def test_the_check_reports_the_leases_a_harness_run_holds_at_once(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, PLAN_HARNESS)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 0, report
    leases = report["launch_readiness"]["leases"]
    assert [lease["role"] for lease in leases["evaluation"]] == ["env"]
    assert leases["at_once"] == len(leases["held"]) + 1


def test_parallel_harness_evaluations_past_the_lease_ceiling_refuse_the_launch(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, PLAN_HARNESS)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS,
                          {"task_setup": {"options": {"evaluation": {"options": {"max_parallel_evaluations": 2}}}}})
    assert code == 0, report
    leases = report["launch_readiness"]["leases"]
    held, ceiling = len(leases["held"]), leases["max_concurrent_leases"]
    assert leases["at_once"] == held + 2 and leases["parallel_evaluations"] == 2
    many = ceiling - held + 1  # one evaluation more than the ceiling holds
    code, report = _check(tmp_path, capsys, PLAN_HARNESS, {"task_setup": {"options": {
        "evaluation": {"options": {"max_parallel_evaluations": many}}}}})
    assert code == 2, report
    assert ("%d leases at once" % (ceiling + 1)) in report["refusal"]
    assert ("max_concurrent_leases=%d" % ceiling) in report["refusal"]
    assert ("%d evaluations at once (max_parallel_evaluations)" % many) in report["refusal"]


def test_a_score_only_run_holds_no_agent_lease(tmp_path, capsys, monkeypatch):
    """lm_eval_group_score scores its references with no Agent (``score_only`` -> ``agentless``):
    no worker lease and no Driver are held, so its one scoring lease fits ``max_concurrent_leases: 1``."""
    from test_launch_readiness import CONFIGS
    path = CONFIGS / "lm_eval_group_score.json"
    _driver_key(monkeypatch, path)
    code, report = _check(tmp_path, capsys, path)
    assert code == 0, report
    leases = report["launch_readiness"]["leases"]
    assert leases["held"] == [] and leases["at_once"] == 1 == leases["max_concurrent_leases"]
