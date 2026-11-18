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


def test_the_job_runner_authenticates_to_a_worker_proxy_without_writing_the_key_down(tmp_path):
    """The key the worker's proxy requires reaches the Harbor agent in memory.

    Its protocol file sits beside the scores as evidence, and the run's own
    configuration sets a placeholder api_key for the local placement, so the key
    has to arrive another way: the runner reads it from stdin and merges it into
    the agent's llm_kwargs itself.
    """
    protocol={"agent":{"name":"terminus-2","model_name":"openai/candidate",
                       "kwargs":{"llm_kwargs":{"api_key":"EMPTY"},"max_turns":5}},
              "environment":{"type":"brainbox","kwargs":{"project":"p","api_base":"https://h/v1"}},
              "dataset":{"path":str(tmp_path)},"n_attempts":1,"n_concurrent":1}
    config=build_job_config(protocol,api_base="http://10.0.0.2:8100/v1",jobs_dir=tmp_path,job_name="j",
                            access_key="s3cret-key")
    kwargs=config.agents[0].kwargs
    assert kwargs["llm_kwargs"]=={"api_key":"s3cret-key"} and kwargs["max_turns"]==5
    assert kwargs["api_base"]=="http://10.0.0.2:8100/v1"
    # Nothing was mutated in the protocol the scorer wrote to disk.
    assert protocol["agent"]["kwargs"]["llm_kwargs"]=={"api_key":"EMPTY"}
    # Without a key the local placement is unchanged: the configuration decides.
    plain=build_job_config(protocol,api_base="http://127.0.0.1:1/v1",jobs_dir=tmp_path,job_name="j")
    assert plain.agents[0].kwargs["llm_kwargs"]=={"api_key":"EMPTY"}


def test_an_empty_key_on_stdin_refuses_to_run(tmp_path,monkeypatch):
    """The runner asked for a key and got none: it would authenticate with nothing."""
    import io,json
    from rsiplat.harbor_runtime import job_runner
    protocol=tmp_path/"protocol.json";protocol.write_text(json.dumps({"agent":{}}))
    monkeypatch.setattr(job_runner.sys,"stdin",io.StringIO("\n"))
    with pytest.raises(SystemExit,match="no key arrived"):
        job_runner.main(["--protocol",str(protocol),"--api-base","a","--jobs-dir",str(tmp_path),
                         "--job-name","j","--output",str(tmp_path/"out.json"),"--access-key-stdin"])
