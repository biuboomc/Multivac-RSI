"""Harbor job configuration and score extraction from a run protocol."""
from types import SimpleNamespace
import pytest
pytest.importorskip("harbor")
from rsiplat.harbor_runtime.job_runner import build_job_config,extract_scores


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
