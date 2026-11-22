"""The launch check adds up everything a configuration could hold at once, and warns past a ceiling.

The refusals (``check_gpu_demand``, ``check_lease_demand``) ask whether a run
*can* finish: the session's leases beside one more thing at a time. The
gateway sums every live lease, though, so a run whose training, inference and
evaluations overlap meets "max_concurrent_gpus exceeded" although each fits
alone. ``worst_case_demand`` adds them all up -- ``training.max_parallel``
training leases, ``inference.max_parallel`` inference leases, N evaluations --
and *warns*: overlapping is the Agent's pacing, and the gateway refuses the
lease past the ceiling when it is asked. The one dimension nothing in the
configuration bounds, the GPU leases the Agent requests itself, is named in a
warning of its own.
"""
from __future__ import annotations

import pytest

from multivac_rsi import launch_readiness as readiness
from multivac_rsi.spec import BudgetSpec
from test_launch_readiness import CONFIGS, TWO_INFERENCE, _check, _driver_key

DRIVER = [("the managed Driver service 'managed-vllm'", 1, "deploy")]
WORKER = [("the Agent's worker lease (agent.worker)", 0, "agent")]
TRAIN = {"label": "training leases (training.max_parallel)", "count": 1, "gpu": 1, "role": "train"}
INFER = {"label": "inference leases (inference.max_parallel)", "count": 1, "gpu": 1, "role": "infer"}
HEVAL = [{"label": "the scoring lease", "gpu": 1, "role": "heval"}]


def _budget(**fields):
    return BudgetSpec(wall_s=10, **fields)


# ---- the sum ---------------------------------------------------------------------
def test_everything_at_once_is_added_up_part_by_part():
    out = readiness.worst_case_demand(_budget(max_concurrent_gpus=4, max_concurrent_leases=6),
                                      held=[*WORKER, *DRIVER], groups=[TRAIN, {**INFER, "count": 2, "gpu": 0}],
                                      evaluation=HEVAL)
    assert out["gpus"] == 1 + 1 + 0 + 1 and out["leases"] == 2 + 1 + 2 + 1
    assert [part["gpu"] for part in out["parts"]] == [0, 1, 1, 0, 1]
    assert "inference leases (inference.max_parallel), 2 at a time" in [part["part"] for part in out["parts"]]
    assert "warnings" not in out


def test_past_the_gpu_ceiling_it_warns_with_each_part_and_does_not_refuse():
    out = readiness.worst_case_demand(_budget(max_concurrent_gpus=2), held=DRIVER,
                                      groups=[TRAIN, INFER])
    [warning] = out["warnings"]
    assert "at worst this configuration holds 3 GPU at once" in warning
    assert "over max_concurrent_gpus=2" in warning
    assert "the managed Driver service 'managed-vllm' (1)" in warning
    assert "training leases (training.max_parallel), 1 at a time (1)" in warning
    assert "inference leases (inference.max_parallel), 1 at a time (1)" in warning


def test_past_the_lease_ceiling_it_warns_and_zero_gpu_leases_count():
    out = readiness.worst_case_demand(_budget(max_concurrent_leases=3), held=[*WORKER, *DRIVER],
                                      groups=[TRAIN], evaluation=[{"label": "env", "gpu": 0, "role": "env"}])
    [warning] = out["warnings"]
    assert "at worst this configuration holds 4 leases at once" in warning
    assert "over max_concurrent_leases=3" in warning
    assert "the Agent's worker lease (agent.worker) (1)" in warning


def test_the_one_scoring_gpu_allowance_is_not_counted_as_headroom():
    """The gateway lets a 1-GPU heval lease past ``max_concurrent_gpus`` only when it is the
    request that would pass it; a training lease asked for after it is refused at the ceiling.
    Driver 1 + three training leases + one scoring lease is 5 at once, over 4: it warns."""
    out = readiness.worst_case_demand(_budget(max_concurrent_gpus=4, max_concurrent_leases=5), held=DRIVER,
                                      groups=[{**TRAIN, "count": 3}], evaluation=HEVAL)
    [warning] = out["warnings"]
    assert out["gpus"] == 5 and "5 GPU at once" in warning and "over max_concurrent_gpus=4:" in warning
    assert "the scoring lease (1)" in warning and "scoring GPU past it" not in warning
    two = readiness.worst_case_demand(_budget(max_concurrent_gpus=2), held=DRIVER, groups=[TRAIN],
                                      evaluation=HEVAL, parallel=2)
    [warning] = two["warnings"]
    assert "4 GPU at once" in warning and "x 2 evaluations at once (max_parallel_evaluations) (2)" in warning


def test_with_an_evaluation_allowance_evaluations_are_summed_against_it_alone():
    budget = _budget(max_concurrent_gpus=2, max_concurrent_eval_gpus=1)
    out = readiness.worst_case_demand(budget, held=DRIVER, groups=[TRAIN], evaluation=HEVAL)
    assert out["gpus"] == 2 and "warnings" not in out and out["max_concurrent_eval_gpus"] == 1
    over = readiness.worst_case_demand(budget, held=DRIVER, groups=[TRAIN], evaluation=HEVAL, parallel=2)
    [warning] = over["warnings"]
    assert "its evaluations hold 2 GPU at once" in warning and "max_concurrent_eval_gpus=1" in warning


SERVE = [{"label": "the candidate's serving lease", "gpu": 1, "role": "deploy"}]


def test_the_deploy_handover_is_counted_as_check_gpu_demand_counts_it():
    """A weights evaluation serves each candidate on a deploy lease of its own while the managed
    Driver is held. The gateway lets that second deploy in at max(max_concurrent_gpus, 2) when the
    two deploys are the only GPUs held and the run has an rsi_id -- the same rule the refusal uses."""
    budget = _budget(max_concurrent_gpus=1)
    handed = readiness.worst_case_demand(budget, held=DRIVER, evaluation=SERVE, rsi_identity=True)
    assert handed["gpus"] == 2 and "warnings" not in handed
    readiness.check_gpu_demand(budget, held=DRIVER, on_demand=(), evaluation=SERVE, rsi_identity=True)
    # No rsi_id: no handover, in the warning as in the gateway.
    keyless = readiness.worst_case_demand(budget, held=DRIVER, evaluation=SERVE)
    assert "2 GPU at once" in keyless["warnings"][0] and "over max_concurrent_gpus=1:" in keyless["warnings"][0]
    # Another GPU lease beside them: the handover does not apply, so it is over 1.
    crowded = readiness.worst_case_demand(budget, held=DRIVER, groups=[TRAIN], evaluation=SERVE,
                                          rsi_identity=True)
    assert "3 GPU at once" in crowded["warnings"][0] and "over max_concurrent_gpus=1:" in crowded["warnings"][0]
    # Training alone beside the Driver is no handover either.
    train = readiness.worst_case_demand(budget, held=DRIVER, groups=[TRAIN], rsi_identity=True)
    assert train["gpus"] == 2 and "over max_concurrent_gpus=1" in train["warnings"][0]


def test_the_agents_own_gpu_leases_are_the_unbounded_dimension_and_are_named():
    out = readiness.worst_case_demand(_budget(max_concurrent_gpus=4), held=DRIVER, groups=[TRAIN],
                                      agent_gpu_roles=["infer", "train"])
    [warning] = out["warnings"]
    assert "infer, train" in warning and "nothing in the configuration bounds" in warning
    assert "max_concurrent_gpus=4" in warning
    assert out["agent_gpu_roles"] == ["infer", "train"]
    # Nothing of the platform's own competes with them: no warning.
    alone = readiness.worst_case_demand(_budget(), held=WORKER, agent_gpu_roles=["train"])
    assert "warnings" not in alone


def test_bad_parallel_counts_are_refused():
    for bad in (0, True, 1.5):
        with pytest.raises(TypeError):
            readiness.worst_case_demand(_budget(), evaluation=HEVAL, parallel=bad)


# ---- through the controller's --check-plugins --------------------------------------------
def test_training_and_inference_are_counted_max_parallel_times(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, TWO_INFERENCE)
    code, report = _check(tmp_path, capsys, TWO_INFERENCE)
    assert code == 0, report
    worst = report["launch_readiness"]["worst_case"]
    parts = {part["part"]: part for part in worst["parts"]}
    train = parts["training leases (training.max_parallel), 1 at a time"]
    infer = parts["inference leases (inference.max_parallel), 1 at a time"]
    assert train["leases"] == 1 and infer["gpu"] == 1
    code, report = _check(tmp_path, capsys, TWO_INFERENCE, {"inference": {"max_parallel": 4}})
    assert code == 0, report  # a warning, never a refusal
    worst = report["launch_readiness"]["worst_case"]
    assert "inference leases (inference.max_parallel), 4 at a time" in [p["part"] for p in worst["parts"]]
    assert worst["gpus"] > worst["max_concurrent_gpus"]
    assert any("max_concurrent_gpus" in warning for warning in report["launch_readiness"]["warnings"])


def test_a_self_iteration_run_holds_its_managed_driver_once(tmp_path, capsys, monkeypatch):
    path = CONFIGS / "self_weights_gpqa.json"
    _driver_key(monkeypatch, path)
    code, report = _check(tmp_path, capsys, path)
    assert code == 0, report
    parts = report["launch_readiness"]["worst_case"]["parts"]
    assert len([p for p in parts if p["part"].startswith("the managed Driver service")]) == 1


def test_a_score_only_run_counts_no_managed_driver_against_its_gpus(tmp_path, capsys, monkeypatch):
    """An agentless run starts no Agent session, so no managed Driver either: the GPU check does not
    count one, as the lease check does not. With max_concurrent_gpus=0 and one GPU for evaluation,
    a Driver counted by mistake would be refused as 1 GPU over 0."""
    path = CONFIGS / "lm_eval_group_score.json"
    _driver_key(monkeypatch, path)
    import json
    managed = json.loads((CONFIGS / "self_weights_gpqa.json").read_text(encoding="utf-8"))
    transport = {**managed["agent"]["driver_transport"], "advertise_host": "controller.invalid"}
    code, report = _check(tmp_path, capsys, path, {
        "driver_service": managed["driver_service"], "agent": {"driver_transport": transport},
        "task_setup": {"options": {"overrides": {"budget": {"max_concurrent_gpus": 0,
                                                            "max_concurrent_eval_gpus": 1}}}}})
    assert code == 0, {key: report.get(key) for key in ("error", "refusal", "message")}
    gpu = report["launch_readiness"]["gpu"]
    assert gpu["held"] == [] and gpu["max_concurrent_gpus"] == 0


def test_a_score_only_run_counts_its_evaluations_only(tmp_path, capsys, monkeypatch):
    path = CONFIGS / "lm_eval_group_score.json"
    _driver_key(monkeypatch, path)
    code, report = _check(tmp_path, capsys, path)
    assert code == 0, report
    worst = report["launch_readiness"]["worst_case"]
    assert {part["role"] for part in worst["parts"]} <= {"heval", "env", "infer"}
    assert "agent_gpu_roles" not in worst
