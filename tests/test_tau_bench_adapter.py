r"""The tau-bench bridge's contract, with the library stubbed.

The real reward needs a served model playing both the agent and the simulated
user, so these cover everything that does not: the places tau-bench at commit
``59a200c6`` would be got wrong quietly, the options the bridge refuses, and one
score end to end through a stub ``tau_bench`` package on the worker's PYTHONPATH
that returns ``EnvRunResult``-shaped rows.

This bridge is a different shape from the other endpoint ones: **the environment
owns the score**. Nothing here computes or post-processes the reward, so the
tests are about carrying it faithfully and about refusing the configurations
that would waste a trajectory.

One of them guards a real upstream bug. ``tau_bench.run`` builds its checkpoint
filename with ``config.model.split('/')[-1]`` for the agent and a raw
``config.user_model`` for the user, so a ``provider/model`` user model puts a
path separator in the filename; the library only ``os.makedirs`` the log_dir
itself, so the run dies with ``FileNotFoundError`` *after* the conversation has
run and been scored. This bridge refuses the slash instead.
"""
import json
from importlib.metadata import version
from pathlib import Path
import textwrap

import pytest

from multivac_rsi_evals_frameworks.tau_bench import (BASE_VARIABLES, DISTRIBUTION, DRIVER_SHA256,
                                           DRIVER_TEMPLATE, ENVIRONMENTS, KEY_VARIABLE,
                                           STRATEGIES, TauBenchAdapter,
                                           TauBenchConfigurationError, TauBenchRuntimeError,
                                           _reward_metrics)
from multivac_rsi.evaluation_runtime import default_evaluation_registry

PINNED = {"pytest": version("pytest")}

#: A stub tau_bench whose run() returns EnvRunResult-shaped rows and records
#: what the RunConfig was handed, so a mis-built config shows as the wrong
#: number rather than as a pass.
STUB_TYPES = '''
class RunConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.kwargs = dict(kwargs)
'''

STUB_RUN = '''
import json, os, sys
from pathlib import Path


class _Result:
    def __init__(self, body):
        self._body = body

    def model_dump(self):
        return self._body


def run(config):
    mode = os.environ.get("MULTIVAC_RSI_STUB_MODE", "score")
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    Path(config.log_dir, "seen.json").write_text(json.dumps({
        "kwargs": config.kwargs,
        "key_len": len(os.environ.get("OPENAI_API_KEY", "")),
        "base_url": os.environ.get("OPENAI_BASE_URL", ""),
        "api_base": os.environ.get("OPENAI_API_BASE", ""),
        "key_in_argv": any("sekrit" in t for t in sys.argv),
    }), encoding="utf-8")
    if mode == "no_results":
        return []
    if mode == "no_reward":
        return [_Result({"task_id": 0, "trial": 0, "reward": None, "info": {}, "traj": []})]
    # The reward depends on the real config rather than being a constant: one
    # task scores 1.0 only when the agent and user models match what was asked.
    good = config.model == "a-served-model" and config.user_model == "a-served-model"
    rows = []
    start = getattr(config, "start_index", 0)
    end = getattr(config, "end_index", start + 1)
    for task in range(start, end):
        rows.append(_Result({
            "task_id": task, "trial": 0,
            "reward": 1.0 if good else 0.0,
            "info": {"r_actions": 1.0 if good else 0.0, "reward": 1.0 if good else 0.0},
            "traj": [{"role": "user"}] * 24,
        }))
    return rows
'''


@pytest.fixture
def stub_site(tmp_path):
    site = tmp_path / "stub_site"
    package = site / "tau_bench"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "types.py").write_text(textwrap.dedent(STUB_TYPES), encoding="utf-8")
    (package / "run.py").write_text(textwrap.dedent(STUB_RUN), encoding="utf-8")
    return site


def body(**extra):
    out = {"version": "0.1.0",
           "commit": "59a200c6d575d595120f1cb70fea53cef0632f6b",
           "dependencies": dict(PINNED),
           "fingerprint": "tau-bench@sha256:" + "a" * 64,
           "api_base": "https://endpoint.example/v1",
           "api_key_env": "MULTIVAC_RSI_TEST_TAUBENCH_KEY",
           "model": "a-served-model",
           "model_provider": "openai",
           "user_model": "a-served-model",
           "user_model_provider": "openai",
           "environment": "retail",
           "agent_strategy": "tool-calling",
           "user_strategy": "llm",
           "task_split": "test",
           "start_index": 0, "end_index": 1,
           "timeout_s": 300}
    out.update(extra)
    return out


def adapter(**extra):
    return TauBenchAdapter.from_target({"evaluator_runtime": body(**extra)})


def unpinned(**extra):
    """No version pin, for the runs that execute the stub."""
    runtime = body(**extra)
    runtime.pop("version")
    runtime["dependencies"] = {}
    return {"evaluator_runtime": runtime}


# ------------------------------------------------------------ the driver
def test_the_driver_is_fixed_and_has_a_recorded_digest():
    import ast
    ast.parse(DRIVER_TEMPLATE)
    assert len(DRIVER_SHA256) == 64
    assert "RunConfig(**spec)" in DRIVER_TEMPLATE


def test_the_command_is_the_driver_and_never_a_key():
    argv = list(adapter().command)
    assert argv[1:] == ["{driver}", "{spec}", "{results}"]
    assert not [t for t in argv if "key" in t.lower()]


def test_there_is_no_module_run_because_the_wheel_has_no_entry_point():
    """No console_scripts, no __main__.py, no argparse in the packaged run.py."""
    assert "-m" not in adapter().command


# ------------------------------------------------------------- refusals
@pytest.mark.parametrize("name", ["api_key", "key", "shuffle", "log_dir",
                                  "few_shot_displays_path"])
def test_the_options_this_bridge_does_not_offer_are_refused(name):
    with pytest.raises(TauBenchConfigurationError, match="not offered"):
        adapter(**{name: "x"})


def test_an_unknown_runtime_field_is_refused():
    with pytest.raises(TauBenchConfigurationError, match="unknown native tau-bench"):
        adapter(user_modell="typo")


@pytest.mark.parametrize("name", ["api_base", "api_key_env", "model", "model_provider",
                                  "user_model", "user_model_provider"])
def test_both_models_and_the_endpoint_are_required(name):
    runtime = body()
    runtime.pop(name)
    with pytest.raises(TauBenchConfigurationError, match=name):
        TauBenchAdapter.from_target({"evaluator_runtime": runtime})


@pytest.mark.parametrize("field", ["model", "user_model"])
def test_a_provider_prefix_in_a_model_name_is_refused(field):
    """litellm takes the provider separately, and for user_model a slash is a crash."""
    with pytest.raises(TauBenchConfigurationError, match="provider prefix"):
        adapter(**{field: "openai/a-served-model"})


def test_the_user_model_slash_refusal_explains_the_filename(): 
    with pytest.raises(TauBenchConfigurationError, match="checkpoint filename"):
        adapter(user_model="openai/a-served-model")


def test_an_unknown_environment_is_refused():
    with pytest.raises(TauBenchConfigurationError, match="environment must be one of"):
        adapter(environment="groceries")
    assert ENVIRONMENTS == ("retail", "airline")


def test_an_unknown_agent_strategy_is_refused():
    with pytest.raises(TauBenchConfigurationError, match="agent_strategy must be one of"):
        adapter(agent_strategy="freestyle")
    assert "tool-calling" in STRATEGIES


def test_an_unknown_task_split_or_user_strategy_is_refused():
    with pytest.raises(TauBenchConfigurationError, match="task_split"):
        adapter(task_split="holdout")
    with pytest.raises(TauBenchConfigurationError, match="user_strategy"):
        adapter(user_strategy="silent")


def test_a_missing_task_range_is_refused_because_the_default_is_every_task():
    """end_index defaults to -1: 115 multi-turn conversations for retail test."""
    runtime = body()
    runtime.pop("end_index")
    with pytest.raises(TauBenchConfigurationError, match="every task in the split"):
        TauBenchAdapter.from_target({"evaluator_runtime": runtime})


def test_task_ids_are_an_alternative_to_a_range():
    runtime = body()
    runtime.pop("end_index")
    runtime.pop("start_index")
    runtime["task_ids"] = [0, 7]
    built = TauBenchAdapter.from_target({"evaluator_runtime": runtime})
    assert built.spec["task_ids"] == (0, 7) or list(built.spec["task_ids"]) == [0, 7]


def test_a_negative_index_has_to_be_spelled_out_instead():
    with pytest.raises(TauBenchConfigurationError, match="non-negative integer"):
        adapter(end_index=-1)


def test_an_empty_range_is_refused():
    with pytest.raises(TauBenchConfigurationError, match="greater than start_index"):
        adapter(start_index=5, end_index=5)


@pytest.mark.parametrize("name", ["num_trials", "max_concurrency"])
def test_the_counts_must_be_positive(name):
    with pytest.raises(TauBenchConfigurationError, match="positive integer"):
        adapter(**{name: 0})


def test_a_negative_temperature_is_refused():
    with pytest.raises(TauBenchConfigurationError, match="non-negative"):
        adapter(temperature=-0.5)


@pytest.mark.parametrize("name", [KEY_VARIABLE] + list(BASE_VARIABLES))
def test_the_variables_this_bridge_owns_cannot_be_set_through_env(name):
    with pytest.raises(TauBenchRuntimeError, match=name):
        adapter(env={name: "x"})


# ------------------------------------------------- carrying the reward
def test_the_environments_reward_is_carried_not_recomputed():
    payload = {"results": [
        {"task_id": 0, "trial": 0, "reward": 1.0,
         "info": {"r_actions": 1.0, "r_outputs": 0.5}, "turns": 24},
        {"task_id": 1, "trial": 0, "reward": 0.0, "info": {"r_actions": 0.0}, "turns": 9},
    ]}
    found = _reward_metrics(payload, prefix="retail")
    assert found["retail.task0.trial0.reward"] == 1.0
    assert found["retail.task0.trial0.info.r_actions"] == 1.0
    assert found["retail.task0.trial0.info.r_outputs"] == 0.5
    assert found["retail.task0.trial0.turns"] == 24.0
    assert found["retail.reward_mean"] == 0.5
    assert found["retail.reward_min"] == 0.0
    assert found["retail.pass_rate"] == 0.5
    assert found["retail.tasks_scored"] == 2.0


def test_no_results_is_not_a_score():
    with pytest.raises(TauBenchRuntimeError, match="no results"):
        _reward_metrics({"results": []}, prefix="retail")


def test_a_task_with_no_finite_reward_is_not_a_score():
    payload = {"results": [{"task_id": 0, "trial": 0, "reward": None, "info": {}}]}
    with pytest.raises(TauBenchRuntimeError, match="no finite reward"):
        _reward_metrics(payload, prefix="retail")


# --------------------------------------------------------------- end to end
def test_one_reward_through_the_stub_library(stub_site, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_TAUBENCH_KEY", "sekrit-not-a-real-key")
    document = unpinned(env={"PYTHONPATH": str(stub_site)})
    built = TauBenchAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, document, run_dir=run)
    assert receipt.metrics["retail.reward_mean"] == 1.0
    assert receipt.metrics["retail.task0.trial0.info.r_actions"] == 1.0
    assert receipt.metrics["retail.task0.trial0.turns"] == 24.0
    # Both models are named in the receipt: a weaker simulated user is an
    # easier conversation, so it is part of what produced the reward.
    assert receipt.metadata["agent_model"] == {"model": "a-served-model",
                                               "provider": "openai"}
    assert receipt.metadata["user_model"]["model"] == "a-served-model"
    assert receipt.metadata["user_model"]["strategy"] == "llm"
    assert receipt.metadata["driver_sha256"] == DRIVER_SHA256
    assert "does not compute" in receipt.metadata["scored_by"]
    assert Path(receipt.artifact).is_file()


def test_the_key_and_the_endpoint_reach_the_child_environment_only(
        stub_site, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_TAUBENCH_KEY", "sekrit-not-a-real-key")
    document = unpinned(env={"PYTHONPATH": str(stub_site)})
    built = TauBenchAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    built.score(None, document, run_dir=run)
    seen = json.loads(next(run.rglob("seen.json")).read_text(encoding="utf-8"))
    assert seen["key_len"] == len("sekrit-not-a-real-key")
    assert seen["key_in_argv"] is False
    # Both, because which one litellm consults depends on the path it takes.
    assert seen["base_url"] == "https://endpoint.example/v1"
    assert seen["api_base"] == "https://endpoint.example/v1"
    for name in ("tau_bench_spec.json", "evaluation_target.json"):
        assert "sekrit-not-a-real-key" not in (run / name).read_text(encoding="utf-8")


def test_the_spec_names_the_log_dir_the_bridge_chose(stub_site, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_TAUBENCH_KEY", "sekrit-not-a-real-key")
    document = unpinned(env={"PYTHONPATH": str(stub_site)})
    built = TauBenchAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    built.score(None, document, run_dir=run)
    spec = json.loads((run / "tau_bench_spec.json").read_text(encoding="utf-8"))
    assert spec["log_dir"] == str(run / "tau_bench_results")
    assert spec["model"] == "a-served-model" and "/" not in spec["user_model"]


def test_a_missing_key_on_the_host_is_refused_before_the_library_runs(tmp_path, monkeypatch):
    monkeypatch.delenv("MULTIVAC_RSI_TEST_TAUBENCH_KEY", raising=False)
    run = tmp_path / "run"
    run.mkdir()
    document = unpinned()
    with pytest.raises(TauBenchRuntimeError, match="is not set on the Host"):
        TauBenchAdapter.from_target(document).score(None, document, run_dir=run)


@pytest.mark.parametrize("mode,match", [("no_results", "no results"),
                                        ("no_reward", "no finite reward")])
def test_the_outcomes_that_are_not_a_score(stub_site, tmp_path, monkeypatch, mode, match):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_TAUBENCH_KEY", "sekrit-not-a-real-key")
    monkeypatch.setenv("MULTIVAC_RSI_STUB_MODE", mode)
    document = unpinned(env={"PYTHONPATH": str(stub_site)})
    built = TauBenchAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(TauBenchRuntimeError, match=match):
        built.score(None, document, run_dir=run)


def test_feedback_is_filtered_by_the_policy(stub_site, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_TAUBENCH_KEY", "sekrit-not-a-real-key")
    document = unpinned(env={"PYTHONPATH": str(stub_site)})
    built = TauBenchAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, document, run_dir=run)
    assert built.project_feedback(receipt, policy={"metrics": ["retail.reward_mean"]}) == {
        "metrics": {"retail.reward_mean": 1.0}}
    assert built.receipt() is receipt


def test_the_registry_offers_tau_bench_as_both_kinds():
    names = set(default_evaluation_registry().names())
    assert {"evaluation:tau_bench", "evaluation_backend:tau_bench"} <= names


def test_the_distribution_name_is_the_one_pip_knows():
    """The project is tau-bench and the package is tau_bench."""
    assert DISTRIBUTION == "tau-bench"
