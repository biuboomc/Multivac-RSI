"""Harbor job configuration and score extraction from a run protocol."""
from types import SimpleNamespace
import pytest
pytest.importorskip("harbor")
from rsiplat.harbor_runtime.job_runner import (SCORED_EXCEPTIONS,build_job_config,extract_scores,runtime_executor,
                                               summarize_attempts)


def test_protocol_builds_registered_environment_and_agent(tmp_path):
    protocol={"dataset":{"path":str(tmp_path),"task_names":["t1"]},
              "agent":{"name":"terminus-2","model_name":"openai/candidate","kwargs":{"max_turns":200}},
              "environment":{"type":"brainbox","kwargs":{"api_base":"https://x","project":"p","credential_env":"K",
                                                          "dockerfile_images":{"a"*64:"img"}}},
              "n_attempts":4,"n_concurrent":32}
    config=build_job_config(protocol,api_base="http://127.0.0.1:1/v1",jobs_dir=tmp_path/"jobs",job_name="j")
    agent=config.agents[0]
    assert agent.name=="terminus-2" and agent.kwargs=={"max_turns":200,"api_base":"http://127.0.0.1:1/v1"}
    assert config.environment.import_path.endswith("BrainboxEnvironment") and config.environment.delete is True
    assert config.n_attempts==4 and config.datasets[0].task_names==["t1"]
    assert "api_base" not in protocol["agent"]["kwargs"]


def test_scores_count_each_errored_trial_once():
    evaluation=SimpleNamespace(metrics=[{"mean":0.25}],exception_stats={"Timeout":["a","b"],"Parse":["b"],"None":[]})
    result=SimpleNamespace(n_total_trials=4,stats=SimpleNamespace(evals={"k":evaluation}))
    scores=extract_scores(result)
    assert scores["harbor_score"]==0.25 and scores["n_errored_trials"]==2
    assert scores["errors_by_type"]=={"Timeout":2,"Parse":1}


def test_retry_policy_reruns_only_named_infrastructure_failures(tmp_path):
    protocol={"dataset":{"path":str(tmp_path)},"agent":{"name":"terminus-2","model_name":"openai/candidate"},
              "environment":{"type":"brainbox","kwargs":{"api_base":"https://x","project":"p","credential_env":"K"}},
              "n_attempts":1,"n_concurrent":1}
    assert build_job_config(protocol,api_base="a",jobs_dir=tmp_path,job_name="j").retry.max_retries==0
    config=build_job_config({**protocol,"retry":{"max_retries":3,"include_exceptions":["SandboxInternalException"],
                                                  "min_wait_sec":60}},api_base="a",jobs_dir=tmp_path,job_name="j")
    assert config.retry.max_retries==3 and config.retry.include_exceptions=={"SandboxInternalException"}
    assert config.retry.exclude_exceptions==set(SCORED_EXCEPTIONS) and "AgentTimeoutError" in SCORED_EXCEPTIONS


def test_every_attempt_before_a_trials_last_counts_as_a_retry():
    attempts=[{"trial_name":"a","exception_type":"SandboxInternalException"},{"trial_name":"b","exception_type":None},
              {"trial_name":"a","exception_type":"EnvironmentStartTimeoutError"},{"trial_name":"a","exception_type":None}]
    assert summarize_attempts(attempts)=={"n_attempts_run":4,"n_retries":2,
        "retried_by_type":{"SandboxInternalException":1,"EnvironmentStartTimeoutError":1}}


def test_the_default_executor_is_sized_by_configuration_not_the_machine(monkeypatch):
    import os
    monkeypatch.setattr(os,"cpu_count",lambda:1)
    assert runtime_executor({"n_concurrent":32})._max_workers==64
    assert runtime_executor({"n_concurrent":32,"runtime_threads":80})._max_workers==80
    for bad in (0,True,"8"):
        with pytest.raises(ValueError,match="runtime_threads"):
            runtime_executor({"n_concurrent":4,"runtime_threads":bad})


def test_agent_skill_directories_reach_the_harbor_agent_config(tmp_path):
    """``custom_agent`` harness delivery: Harbor uploads each directory and the agent discovers it."""
    skill=tmp_path/"skills/check";skill.mkdir(parents=True)
    (skill/"SKILL.md").write_text("---\nname: check\ndescription: Check once.\n---\nVerify.\n")
    protocol={"dataset":{"path":str(tmp_path)},
              "agent":{"name":"terminus-2","model_name":"openai/candidate","skills":[str(skill)]},
              "environment":{"type":"brainbox","kwargs":{"api_base":"https://x","project":"p","credential_env":"K"}},
              "n_attempts":1,"n_concurrent":1}
    config=build_job_config(protocol,api_base="a",jobs_dir=tmp_path,job_name="j")
    assert config.agents[0].skills==[str(skill)]
    # An agent that declares none keeps the field empty rather than carrying a null.
    plain=build_job_config({**protocol,"agent":{"name":"terminus-2","model_name":"openai/candidate"}},
                           api_base="a",jobs_dir=tmp_path,job_name="j")
    assert plain.agents[0].skills==[]
