"""An engine that speaks one wire protocol must not be pointed at another.

The codex CLI accepts only wire_api="responses" (see CodexHarness._wire_api),
and the driver proxy opens exactly the one operation the declared api_protocol
names (driver_proxy.py: anything else is 404 unsupported_operation). So
`harness: codex` with `api_protocol: chat_completions` is not a slow path, it
is a dead one -- and it was declared that way in two shipped configs.

ac001-val-ai4ai-double-20261107a and -c each spent 80 turns on it, both
activations closing as "no decision within 40 turns" with answered_turns 0. The
reason only became readable once an unanswered turn started reporting why
(af41b0db): `404 Not Found: unsupported_operation ...
url: http://<proxy>/v1/responses`. The upstream gateway serves /responses
perfectly well -- the proxy simply had not been told to open it.

It stayed invisible because the other config, val_epfl6_flashrsi, exists to
measure a plugin-driven loop and says so: "the Agent is declared nowhere here".
Its codex session died the same way (agent_session_end ok: False,
transport_error) while the loop scored three candidates normally. An engine
nothing depends on can be broken for a long time.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec
from multivac_rsi.harness_engine import fixed_api_protocol, harness_engine_names
from multivac_rsi.runner.engines import CodexHarness

ROOT = Path(__file__).parents[1]


def driver(protocol="responses", limit=None):
    limits = {"responses": "max_output_tokens", "messages": "max_tokens",
              "chat_completions": "max_tokens"}
    return AgentDriverSpec(kind="openai_compatible", base_url="https://example.invalid/v1",
                           model="a-model", api_key_env="RSI_DRIVER_KEY",
                           api_protocol=protocol,
                           output_limit_parameter=limit or limits[protocol])


def test_codex_declares_the_one_protocol_its_cli_accepts():
    assert fixed_api_protocol("codex") == "responses"
    assert CodexHarness.wire_api_protocol == "responses"
    assert CodexHarness._wire_api() == "responses"


def test_the_engine_is_the_single_source_of_that_fact(monkeypatch):
    """_wire_api reads the attribute rather than repeating the string."""
    monkeypatch.setattr(CodexHarness, "wire_api_protocol", "messages")
    assert CodexHarness._wire_api() == "messages"
    assert fixed_api_protocol("codex") == "messages"


def test_an_environment_variable_cannot_ask_codex_for_another_protocol(monkeypatch):
    monkeypatch.setenv("RSI_CODEX_WIRE_API", "chat")
    assert CodexHarness._wire_api() == "responses"


def test_an_engine_that_declares_nothing_accepts_any_protocol():
    for name in harness_engine_names():
        if name != "codex":
            assert fixed_api_protocol(name) is None, name
    assert fixed_api_protocol("no-such-engine") is None


def test_a_run_is_refused_before_it_starts_rather_than_404ing_every_turn():
    with pytest.raises(ValueError) as refused:
        AgentProcessSpec(harness="codex", driver=driver("chat_completions"))
    message = str(refused.value)
    assert "codex" in message and "responses" in message and "chat_completions" in message
    assert "404" in message


def test_the_matching_declaration_is_accepted():
    spec = AgentProcessSpec(harness="codex", driver=driver("responses"))
    assert spec.driver.api_protocol == "responses"


def test_an_engine_without_a_fixed_protocol_is_left_alone():
    spec = AgentProcessSpec(harness="dsh", driver=driver("chat_completions"))
    assert spec.driver.api_protocol == "chat_completions"


def declared_engines(config):
    """Every (harness, api_protocol) a config binds together.

    A driver beside no harness -- loop.driver, for instance -- is a different
    client and is not this engine's, so the pair has to come from one object.
    """
    if isinstance(config, dict):
        if "harness" in config and isinstance(config.get("driver"), dict):
            yield config["harness"], config["driver"].get("api_protocol", "chat_completions")
        for value in config.values():
            yield from declared_engines(value)
    elif isinstance(config, list):
        for value in config:
            yield from declared_engines(value)


def test_no_shipped_configuration_asks_an_engine_for_a_protocol_it_cannot_speak():
    offenders, checked = {}, 0
    for folder in ("examples/run_configs", "examples/config_fragments"):
        for path in sorted((ROOT / folder).glob("*.json")):
            try:
                config = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            for harness, protocol in declared_engines(config):
                fixed = fixed_api_protocol(harness) if isinstance(harness, str) else None
                if fixed is None:
                    continue
                checked += 1
                if protocol != fixed:
                    offenders.setdefault(path.name, []).append((harness, protocol, fixed))
    assert not offenders, offenders
    assert checked >= 8, "the codex declarations this guards should still be here"
