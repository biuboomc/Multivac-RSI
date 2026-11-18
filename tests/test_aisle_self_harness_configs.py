"""The four AISLE harness self-improvement configurations: what each one decides on, and what it never sees."""
import json
from pathlib import Path

import pytest

from rsiplat.self_iteration import validate_harness

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {name: ROOT / "examples/run_configs" / ("aisle_%s_self_harness.json" % name)
           for name in ("color_001", "color_4targets", "color_safety", "pka_estimation")}
GEN0 = ROOT / "examples/self_iteration/aisle_harness_gen0"


def load(name):
    return json.loads(CONFIGS[name].read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_run_iterates_its_own_harness_on_its_own_served_model(name):
    config = load(name)
    section = config["self_iteration"]
    assert section["subject"] == "harness" and section["generations"] >= 2
    assert section["initial"]["model"]["path"] == "{site:base_model_qwen3_8_27b}"
    assert len(section["initial"]["model"]["sha256"]) == 64
    assert section["initial"]["harness"] == "../self_iteration/aisle_harness_gen0"
    assert section["promotion"]["mode"] == "after_final" and section["promotion"]["reference"] == "generation_harness"
    # One Driver: the managed service serves the generation model to the Agent and to the evaluated sessions.
    assert config["driver_service"]["plugin"] == "managed-vllm"
    assert config["driver_service"]["options"]["model_source"] == "{self_model}"
    assert config["agent"]["driver"]["kind"] == "local_serve"
    evaluation = config["task_setup"]["options"]["evaluation"]
    assert evaluation["plugin"] == "checked-plan-harness" and "driver" not in evaluation["options"]
    # The inference image is the one the self-lora lane verified (base plus LoRA on one H200).
    assert config["driver_service"]["options"]["image"] == "{site:gpu_vllm_qwen3_5_lora}"
    # Qwen3.8's chat template asks for XML tool calls; vLLM's qwen3_coder parser returns them as tool_calls,
    # and the managed service proves a round trip at startup.
    assert config["driver_service"]["options"]["tool_parser"] == "qwen3_coder"


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_feedback_is_practice_promotion_is_validation_and_test_decides_nothing(name):
    options = load(name)["task_setup"]["options"]
    evaluation = options["evaluation"]["options"]
    assert evaluation["agent_splits"] == ["dev", "practice"] and evaluation["feedback_split"] == "practice"
    assert evaluation["final_split"] == "validation"
    assert options["overrides"]["evaluation"]["feedback"] == "per_task"
    assert options["final"]["target"] == {"split": "validation"}
    assert options["final"]["report_targets"] == {"test": {"split": "test"}}
    assert options["final"]["candidates"] == ["selected", "generation_harness"]
    assert options["sources"]["data"]["path"].endswith("_practice")
    # The per-lease cap admits the managed vLLM lease (8 CPUs beside its card); CPU-only leases stay at 4.
    assert options["overrides"]["budget"]["max_cpu_per_lease"] == 8
    assert evaluation["session"]["cpu"] <= 4


def test_the_safety_rule_is_a_declared_constraint_of_the_run():
    config = load("color_safety")
    promotion = config["self_iteration"]["promotion"]
    assert promotion["metric"] == "safe_pass_count" and promotion["direction"] == "maximize"
    assert promotion["constraints"] == [{"metric": "violation_count", "direction": "minimize", "max_worse": 0}]
    counts = config["task_setup"]["options"]["evaluation"]["options"]["counts"]
    assert counts["violation_count"] == {"field": "safety_violations", "sum": True, "direction": "minimize"}
    assert counts["safe_pass_count"]["field"] == "passed"


@pytest.mark.parametrize("name, metric, delta", [("color_001", "mean_best_delta_e_2000", 1.0),
                                                  ("color_4targets", "mean_best_delta_e_2000", 0.6),
                                                  ("pka_estimation", "max_abs_pka_error", 0.05)])
def test_a_minimised_metric_needs_its_declared_margin(name, metric, delta):
    promotion = load(name)["self_iteration"]["promotion"]
    assert (promotion["metric"], promotion["direction"], promotion["min_delta"]) == (metric, "minimize", delta)


def test_only_pka_sends_images_and_it_says_so_on_both_sides():
    for name in CONFIGS:
        config = load(name)
        evaluation = config["task_setup"]["options"]["evaluation"]["options"]
        expect = name == "pka_estimation"
        assert evaluation.get("image_input", False) is expect
        assert config["agent"]["driver"].get("image_input", False) is expect


def test_the_shared_generation_zero_harness_is_a_valid_harness():
    validate_harness(GEN0)  # raises on anything but AGENTS.md plus skills with name/description frontmatter
    names = sorted(p.name for p in (GEN0 / "skills").iterdir())
    assert names == ["color-mixing.md", "pka-from-images.md", "plan-output.md", "safety-rules.md"]
    # Strategy lives in the harness, which the Agent may change; the session briefs only state the task.
    for package in ("aisle_color_001_openloop", "aisle_color_safety_openloop"):
        brief = (ROOT / "examples/task_packages" / package / "agent_session_brief.md").read_text(encoding="utf-8")
        assert "usually" not in brief and "aim inside" not in brief


def test_the_solver_program_pka_run_leaves_the_session_channel_out():
    config = json.loads((ROOT / "examples/run_configs/aisle_pka_estimation_static_configured.json").read_text())
    assert config["observation"]["roles"]["inner_model"] == {"channels": [], "visible": []}


def test_pka_practice_feedback_is_validity_only():
    """A practice error is an error against the held-out pKa (same indicator), so it is never fed back."""
    options = load("pka_estimation")["task_setup"]["options"]["evaluation"]["options"]
    assert options["feedback_split"] == "practice" and options["feedback_detail"] == "validity"
    for name in ("color_001", "color_4targets", "color_safety"):
        assert "feedback_detail" not in load(name)["task_setup"]["options"]["evaluation"]["options"]


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_evaluated_sessions_have_serving_capacity_and_time(name):
    """One card serves the Agent and the evaluated sessions. At concurrency 4
    with a 1800 s deadline, 5 of 8 reference sessions timed out without a plan
    (aisle-color001-smoke-20261116h). Two at a time, an hour each; the token
    allowance and thinking stay, since running out of tokens is plan behaviour
    the harness is meant to learn to avoid.

    pKa sessions get two hours (2026-11-18): with the task image in place two of
    four reference sessions of aisle-pka-smoke-20261118f still ran out the hour
    without an answer. The deadline is each package's own declaration
    (``extra.session_budget``); the request timeout follows it, and the env
    lease outlasts every wave of sessions."""
    session = load(name)["task_setup"]["options"]["evaluation"]["options"]["session"]
    assert session["concurrency"] == 2
    expected = 7200 if name == "pka_estimation" else 3600
    assert session["session_timeout_s"] == session["request_timeout_s"] == expected
    assert session["execution_timeout_s"] >= 8 // session["concurrency"] * session["session_timeout_s"]
    # pKa's held-out splits (2026-11-19): both validation sessions of
    # aisle-pka-smoke-20261118g ran out two hours, so the final evaluation's
    # splits get four; practice keeps two. Each held-out split is one wave here.
    per_split = session.get("split_session_timeout_s", {})
    assert per_split == ({"validation": 14400, "test": 14400} if name == "pka_estimation" else {})
    assert all(session["execution_timeout_s"] >= deadline for deadline in per_split.values())
    # The env lease must outlast the worst case of the final evaluation's two
    # validation sessions: when the worker's warm-up (300 s) fails it runs the
    # first session alone and then the rest, so two four-hour sessions can run
    # back to back (review of d3dcc8d6, 2026-11-19).
    from rsiplat_evals_harness_support.dsh_harness_worker import WARM_TIMEOUT_S
    for deadline in per_split.values():
        assert session["execution_timeout_s"] >= WARM_TIMEOUT_S + 2 * deadline + 1800
    assert session["environment"]["RSI_MAX_TOKENS"] == "32768"


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_evaluated_sessions_can_reach_the_metered_proxy(name):
    """Each evaluated DSH session runs in an env lease and reaches the run's
    metered Driver proxy on the control host. The packages' env role has no
    network, so every session failed with "Connection error" and no request
    reached the proxy (aisle-color001-smoke-20261116g). The checker keeps its
    own offline heval role."""
    config = load(name)
    roles = config["task_setup"]["options"]["overrides"]["roles"]
    assert roles["env"] == {"network": "open"}
    assert "heval" not in roles


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_managed_driver_lease_is_admitted(name):
    """The packages' deploy role allows no GPU and no network; the managed vLLM lease needs one card,
    a reachable port and 8 CPUs (refused at the first launch, 2026-11-16, before these overrides)."""
    config = load(name)
    overrides = config["task_setup"]["options"]["overrides"]
    assert overrides["roles"]["deploy"] == {"max_gpu": 1, "network": "open"}
    assert overrides["budget"]["max_cpu_per_lease"] >= config["driver_service"]["options"]["cpu"]
    assert overrides["budget"]["max_concurrent_gpus"] == 1


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_evaluated_sessions_have_no_web_tools_and_watched_egress(name):
    """In aisle-color001-smoke-20261117i an evaluated session tried web_fetch,
    web_search (which posts to a third-party API with the session's Driver
    credential), git clone, urllib and pip against the task's upstream
    repository. None connected only because the pod had no route out."""
    session = load(name)["task_setup"]["options"]["evaluation"]["options"]["session"]
    assert session["environment"]["RSI_DSH_WEB_TOOLS"] == "disabled"
    assert session["egress"] == "driver_only" and session["egress_violation"] == "record"


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_agent_has_no_web_tools(name):
    """The Agent is the same model on the same DSH runtime. In
    aisle-color001-smoke-20261117i it tried web_fetch, git clone, the GitHub
    API and pip against the task's upstream repository before its first
    evaluation; it could write what it found into the harness it submits."""
    assert load(name)["agent"]["env"]["RSI_DSH_WEB_TOOLS"] == "disabled"
