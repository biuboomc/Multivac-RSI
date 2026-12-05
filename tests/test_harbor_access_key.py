"""How the token proxy's access key reaches the job runner, and where it must not go.

None of this needs Harbor installed, which is the point: the module that holds
the runner's other tests is skipped wherever it is not, and a credential's
handling cannot be tested only on the machines that have a model harness.
"""
import io
import json

import pytest


def test_the_access_key_reaches_litellm_through_the_environment_not_the_configuration():
    """Harbor serializes the configuration it is given; LiteLLM reads an absent api_key from the environment."""
    from multivac_rsi_evals_harbor.harbor_runtime import job_runner
    key = "Tk9UX0FfUkVBTF9LRVlfMDAwMDAwMDA"
    agent = {"name": "terminus-2", "model_name": "openai/candidate",
             "kwargs": {"parser_name": "json", "llm_kwargs": {"api_key": "EMPTY"}}}
    environ = {}
    job_runner.deliver_access_key(key, environ)
    assert environ == {"OPENAI_API_KEY": key}
    kwargs = job_runner.agent_kwargs(agent, api_base="http://10.0.0.2:8123/v1", access_key=key)
    # Not under any name -- and the placeholder the configuration set is gone
    # too, because a truthy api_key would win over the environment in LiteLLM.
    assert key not in json.dumps(kwargs) and "llm_kwargs" not in kwargs
    assert kwargs["api_base"] == "http://10.0.0.2:8123/v1" and kwargs["parser_name"] == "json"


def test_other_llm_kwargs_survive_the_key_being_taken_out():
    from multivac_rsi_evals_harbor.harbor_runtime import job_runner
    kwargs = job_runner.agent_kwargs(
        {"model_name": "openai/candidate", "kwargs": {"llm_kwargs": {"api_key": "EMPTY", "timeout": 30}}},
        api_base="http://x/v1", access_key="Tk9UX0FfUkVBTF9LRVlfMDAwMDAwMDA")
    assert kwargs["llm_kwargs"] == {"timeout": 30}


def test_without_a_key_the_configuration_is_left_exactly_as_it_was():
    from multivac_rsi_evals_harbor.harbor_runtime import job_runner
    kwargs = job_runner.agent_kwargs(
        {"model_name": "openai/candidate", "kwargs": {"llm_kwargs": {"api_key": "EMPTY"}}},
        api_base="http://x/v1")
    assert kwargs["llm_kwargs"] == {"api_key": "EMPTY"}


def test_a_model_name_litellm_would_not_read_that_variable_for_is_refused():
    """Delivering the key through OPENAI_API_KEY only works for an openai-compatible name."""
    from multivac_rsi_evals_harbor.harbor_runtime import job_runner
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        job_runner.agent_kwargs({"model_name": "anthropic/candidate", "kwargs": {}},
                                api_base="http://x/v1", access_key="Tk9UX0FfUkVBTF9LRVlfMDAwMDAwMDA")


def test_an_empty_key_on_stdin_refuses_to_run(tmp_path,monkeypatch):
    """The runner asked for a key and got none: it would authenticate with nothing.

    Here rather than beside the runner's other tests, which are skipped wherever
    Harbor is not installed: this one needs no Harbor and must actually run.
    """
    import io,json
    from multivac_rsi_evals_harbor.harbor_runtime import job_runner
    protocol=tmp_path/"protocol.json";protocol.write_text(json.dumps({"agent":{}}))
    monkeypatch.setattr(job_runner.sys,"stdin",io.StringIO("\n"))
    with pytest.raises(SystemExit,match="no key arrived"):
        job_runner.main(["--protocol",str(protocol),"--api-base","a","--jobs-dir",str(tmp_path),
                         "--job-name","j","--output",str(tmp_path/"out.json"),"--access-key-stdin"])
