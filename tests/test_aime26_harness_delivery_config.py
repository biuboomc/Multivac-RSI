"""The shipped AIME26 harness run configuration: one delivery, three arms."""
import json
from pathlib import Path

from multivac_rsi_evals_harbor import harbor_harness_backend as hh

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples/run_configs/rsibench_aime26_harness_configured.json"
GEN0 = ROOT / "examples/self_iteration/aime26_harness_gen0"
CONTROL = ROOT / "examples/self_iteration/aime26_harness_none"


def options():
    return json.loads(CONFIG.read_text(encoding="utf-8"))["task_setup"]["options"]


def test_the_run_declares_how_the_harness_reaches_the_model():
    """``system_prompt``: the harness is standing instructions, not part of the problem."""
    evaluation = options()["evaluation"]
    assert evaluation["plugin"] == "harbor-harness"
    assert evaluation["options"]["delivery"] == "system_prompt"
    assert hh.validate_delivery(evaluation["options"]["delivery"]) == "system_prompt"
    # The Agent is told which mechanism it is writing for, because it changes what to write.
    inventory = options()["agent"]["inventory"]
    assert inventory["harness_delivery"].startswith("system_prompt")
    assert inventory["candidate_kind"] == hh.CANDIDATE_KIND


def test_the_configured_policy_admits_both_reference_arms():
    """The gen0 harness and the no-harness control are each a legal candidate here."""
    evaluation = options()["evaluation"]["options"]
    delivery = evaluation["delivery"]
    base_fixed = evaluation["proxy"]["fixed"]
    policy = hh.validate_policy(evaluation["harness"], base_fixed=base_fixed,
                                max_context=evaluation["proxy"]["max_context"])
    gen0 = hh.load_harness(GEN0, policy, base_fixed=base_fixed, delivery=delivery)
    control = hh.load_harness(CONTROL, policy, base_fixed=base_fixed, delivery=delivery)
    # The control arm applies nothing: no standing instructions, the configured sampling,
    # and the configured agent's own arguments.
    assert hh.system_prompt(control) == "" and control["sampling"] == base_fixed
    assert control["agent_kwargs"] == {} and control["skills"] == ()
    # The gen0 harness does say something, under the same policy and the same delivery.
    assert hh.system_prompt(gen0) and gen0["sampling"] == base_fixed


def test_the_final_protocol_measures_three_arms_on_one_model_and_one_protocol():
    setup = options()
    references, final = setup["references"], setup["final"]
    assert final["candidates"] == ["selected", "generation_harness", "no_harness"]
    for label in final["candidates"]:
        assert label == "selected" or label in references, label
    assert references["generation_harness"]["from"] == "source:harness"
    assert references["no_harness"]["from"] == "source:harness_none"
    assert setup["sources"]["harness_none"]["path"].endswith("aime26_harness_none")
    # One evaluation block, so every arm is the same weights, sampling and per-task limit.
    evaluation = setup["evaluation"]["options"]
    assert evaluation["model"]["path"].endswith("models--Qwen--Qwen3.5-4B-Base")
    assert len(evaluation["model"]["sha256"]) == 64
    assert evaluation["n_attempts"] == 4 and evaluation["execution_timeout_s"] == 14400
    # The control arm is measured, never compared against: the gain baseline stays gen0.
    assert evaluation["reference_id"] == "generation_harness"
    assert "no_harness" not in json.dumps(evaluation)


def test_the_agent_is_seeded_from_the_generation_harness_and_never_from_the_control():
    setup = options()
    assert [seed["from"] for seed in setup["workspace"]["seed"]] == ["source:harness"]
    assert setup["sources"]["harness"]["path"].endswith("aime26_harness_gen0")
