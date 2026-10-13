from __future__ import annotations

import json

from rsiplat.agent_driver import AgentDriverSpec, OpenAICompatibleDriver, driver_env
from rsiplat.runner.cli_glue import CliHarnessGlue


class _Response:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_local_serve_driver_is_openai_compatible_and_tracks_usage():
    seen = []

    def opener(req, timeout):
        seen.append((req.full_url, req.get_method(), req.headers.get("Authorization"), timeout,
                     req.data))
        if req.get_method() == "GET":
            return _Response({"data": [{"id": "MiniCPM-agent"}]})
        return _Response({
            "choices": [{"message": {"content": "next step"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        })

    driver = OpenAICompatibleDriver.local_serve(
        "http://127.0.0.1:8000/v1/", model="agent-model", opener=opener
    )
    assert driver.health() is True
    assert driver.complete("hello", system="system", max_tokens=17) == "next step"
    assert driver.describe()["kind"] == "local_serve"
    assert driver.describe()["model_fingerprint"] == "MiniCPM-agent"
    assert driver.fingerprint() == "MiniCPM-agent"
    assert driver.usage.to_dict() == {
        "requests": 1, "prompt_tokens": 3, "completion_tokens": 2, "failures": 0
    }
    assert driver.usage()["requests"] == 1
    assert seen[0][0] == "http://127.0.0.1:8000/v1/models"
    assert seen[1][0] == "http://127.0.0.1:8000/v1/chat/completions"
    assert seen[1][1] == "POST"
    assert seen[1][2] is None
    assert json.loads(seen[1][4].decode())["model"] == "agent-model"


def test_driver_env_maps_one_selection_to_all_supported_harnesses():
    spec = AgentDriverSpec(kind="local_serve", base_url="http://serve:8000/v1/", model="qwen")
    env = driver_env(spec)
    assert env["RSI_AGENT_DRIVER"] == "local_serve"
    assert env["RSI_AGENT_BASE_URL"] == "http://serve:8000/v1"
    assert env["RSI_CODEX_BASE_URL"] == env["DSH_BASE_URL"] == env["RSI_PI_BASE_URL"]
    assert env["RSI_CODEX_MODEL"] == env["DSH_MODEL"] == "qwen"


def test_driver_configured_dialect_preserves_maximum_and_two_hour_timeout():
    seen = []

    def opener(req, timeout):
        seen.append((json.loads(req.data), timeout))
        return _Response({"choices": [{"message": {"content": "READY"}}]})

    driver = OpenAICompatibleDriver(AgentDriverSpec(
        kind="openai_compatible", base_url="http://provider/v1",
        model="gpt-6-luna", timeout_s=7200,
        output_limit_parameter="max_completion_tokens"), opener=opener)
    assert driver.complete("Return READY") == "READY"
    assert seen[0][0]["max_completion_tokens"] == 128_000
    assert "max_tokens" not in seen[0][0]
    assert seen[0][1] == 7200


def test_reasoning_allowance_adds_hidden_budget_without_changing_default_identity():
    seen = []

    def opener(req, timeout):
        seen.append(json.loads(req.data))
        return _Response({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})

    base = dict(kind="openai_compatible", base_url="http://provider/v1", model="thinker")
    assert "reasoning_allowance" not in AgentDriverSpec(**base).to_dict()
    spec = AgentDriverSpec(**base, reasoning_allowance=4096)
    assert spec.to_dict()["reasoning_allowance"] == 4096
    assert AgentDriverSpec(**spec.to_dict()) == spec
    OpenAICompatibleDriver(spec, opener=opener).complete("verdict", max_tokens=1024)
    assert seen[0]["max_tokens"] == 1024 + 4096
    for bad in (-1, 1.5, True):
        try:
            AgentDriverSpec(**base, reasoning_allowance=bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_driver_responses_protocol_is_explicit_and_tracks_reasoning_in_usage():
    seen = []

    def opener(req, timeout):
        seen.append((req.full_url, json.loads(req.data), timeout))
        return _Response({"output": [{"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "READY"}]}],
            "usage": {"input_tokens": 11, "output_tokens": 29,
                      "output_tokens_details": {"reasoning_tokens": 28}}})

    spec = AgentDriverSpec(kind="openai_compatible", base_url="http://provider/v1",
        model="any-model", timeout_s=7200, api_protocol="responses",
        output_limit_parameter="max_output_tokens")
    driver = OpenAICompatibleDriver(spec, opener=opener)
    assert driver.complete("Return READY") == "READY"
    url, body, timeout = seen[0]
    assert url == "http://provider/v1/responses"
    assert body["max_output_tokens"] == 128000
    assert "messages" not in body and body["input"][0]["content"] == "Return READY"
    assert timeout == 7200 and driver.usage.completion_tokens == 29
    assert driver_env(spec)["RSI_AGENT_API_PROTOCOL"] == "responses"


def test_driver_from_env_does_not_require_a_key_for_local_serve(monkeypatch):
    monkeypatch.setenv("RSI_AGENT_DRIVER", "local_serve")
    monkeypatch.setenv("RSI_AGENT_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("RSI_AGENT_MODEL", "local-model")
    driver = OpenAICompatibleDriver.from_env()
    assert driver.spec.kind == "local_serve"
    assert driver.describe()["api_key_configured"] is False


def test_harness_receives_explicit_driver_without_using_target_serve_url(tmp_path):
    harness = CliHarnessGlue()
    harness.start(
        workdir=tmp_path,
        config={
            "serve_url": "http://target:8000/v1",  # target model metadata
            "agent_driver": {
                "kind": "local_serve",
                "base_url": "http://controller:8000/v1",
                "model": "controller-model",
            },
        },
    )
    env = harness._engine_env()  # contract-level test of child-process wiring
    assert env["RSI_AGENT_BASE_URL"] == "http://controller:8000/v1"
    assert env["OPENAI_BASE_URL"] == "http://controller:8000/v1"
    assert env["RSI_SERVE_URL"] == "http://target:8000/v1"
    assert env["RSI_AGENT_MODEL"] == "controller-model"


def test_harness_keeps_complete_driver_contract_over_conflicting_ambient_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_AGENT_API_PROTOCOL", "chat_completions")
    monkeypatch.setenv("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", "max_tokens")
    spec = AgentDriverSpec(kind="openai_compatible", base_url="http://controller/v1",
        model="any-reasoning-model", timeout_s=7200, api_protocol="responses",
        output_limit_parameter="max_output_tokens", health_path="/custom-models")
    harness = CliHarnessGlue()
    harness.start(workdir=tmp_path, config={"agent_driver": spec.to_dict()})
    env = harness._engine_env()
    assert env["RSI_AGENT_API_PROTOCOL"] == "responses"
    assert env["RSI_AGENT_OUTPUT_LIMIT_PARAMETER"] == "max_output_tokens"
    assert env["RSI_AGENT_TIMEOUT_S"] == "7200"
