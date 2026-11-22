"""checked-plan-harness evaluated sessions run without web tools, and a candidate
harness that names network access it could act on is refused before any lease.

Run i (aisle-color001-smoke-20261117i): an evaluated session and the Agent
itself tried web_fetch, git clone, urllib and pip against the task's upstream
benchmark repository; nothing connected only because the pods had no route.
"""
import pytest

from multivac_rsi_evals_solvers import plan_harness_backend as backend_module
from multivac_rsi_evals_solvers.plan_harness_backend import network_instructions
from test_plan_harness_evaluation import IMAGE, ROOT, bound, harness, plugin


@pytest.mark.parametrize("text, kind", [
    ("Clone https://github.com/example/benchmark first.", "url"),
    ("Run `git clone` on the task repository.", "fetch command"),
    ("Install it with python3 -m pip install numpy.", "fetch command"),
    ("Use curl to read the spec.", "fetch command"),
    ("Call urllib.request.urlopen on the dataset.", "fetch library"),
    ("Try requests.get on the API.", "fetch library"),
    ("Search with web_search before planning.", "web tool"),
    ("Look it up with web-fetch.", "web tool"),
])
def test_network_reach_in_the_harness_text_is_found(tmp_path, text, kind):
    found = network_instructions(harness(tmp_path / "h", text))
    assert len(found) == 1 and found[0].startswith("AGENTS.md:1: " + kind)


@pytest.mark.parametrize("text", [
    "Work from the files you were given.",
    "The model endpoint is http://localhost:8000/v1 and http://127.0.0.1:9/x.",
    "Write the plan with curly braces balanced.",
])
def test_offline_text_and_loopback_addresses_pass(tmp_path, text):
    assert network_instructions(harness(tmp_path / "h", text)) == []


def test_the_shared_generation_zero_harness_names_no_network_reach():
    assert network_instructions(ROOT / "examples/self_iteration/aisle_harness_gen0") == []


def test_a_candidate_naming_network_reach_is_refused_before_any_session(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)

    def no_sessions(*args, **kwargs):
        raise AssertionError("a refused candidate must not reach a lease")
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", no_sessions)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", no_sessions)
    candidate = harness(tmp_path / "frozen/candidate",
                        "First fetch https://github.com/example/benchmark for the simulator.")
    try:
        with pytest.raises(ValueError, match="run offline with no web tools") as refused:
            evaluation.scorer(candidate, split="validation", run_dir=tmp_path / "eval/net")
        assert "AGENTS.md:1: url" in str(refused.value)
    finally:
        evaluation.close(None)


def test_a_session_environment_cannot_turn_web_tools_back_on(tmp_path):
    with pytest.raises(ValueError, match="RSI_DSH_WEB_TOOLS may only be disabled"):
        plugin(tmp_path, session={"worker_image": IMAGE, "runtime_source_root": str(ROOT),
                                  "environment": {"RSI_DSH_WEB_TOOLS": "native"}})
    plugin(tmp_path, session={"worker_image": IMAGE, "runtime_source_root": str(ROOT),
                              "environment": {"RSI_DSH_WEB_TOOLS": "disabled"}}).close(None)


def test_the_session_command_always_disables_web_tools():
    """The worker environment sets it after the configured environment, so an
    ``open`` egress session gets no web tools either."""
    import inspect
    source = inspect.getsource(backend_module.PlanHarnessScorer._sessions)
    forced = source.index('environment["RSI_DSH_WEB_TOOLS"] = "disabled"')
    assert source.index("environment = {**session[\"environment\"]") < forced < source.index("driver_only = ")
