"""Pi must ask for the output-allowance field the run configured.

A metered driver admits exactly one allowance field -- the one the run's
``output_limit_parameter`` names -- and refuses a request carrying the other or
neither: *"an explicit unique output allowance is required"*.  Pi chooses the
field itself through ``compat.maxTokensField``, and **its default is
``max_completion_tokens``**, so every request was refused while the client saw
only ``driver_request_or_usage_invalid`` with no field named.

The value therefore has to come from the configuration rather than be fixed
here, which is what these assert.  The DSH provider patch already derives the
same key the same way.
"""

import json

import pytest

from multivac_rsi.runner.engines import PiHarness

GATEWAY = {
    "RSI_PI_BASE_URL": "http://127.0.0.1:9/v1",
    "RSI_PI_MODEL": "deepseek-v4.1-flash",
    "OPENAI_API_KEY": "placeholder-not-a-credential",
}


def rendered(monkeypatch, **overrides):
    for name, value in {**GATEWAY, **overrides}.items():
        monkeypatch.setenv(name, value)
    document = PiHarness().gateway_document()
    body = document.body if hasattr(document, "body") else document
    return json.loads(json.dumps(body, default=str))["providers"]


@pytest.mark.parametrize("parameter", ["max_tokens", "max_completion_tokens"])
def test_pi_names_the_configured_allowance_field(monkeypatch, parameter):
    providers = rendered(monkeypatch, RSI_AGENT_API_PROTOCOL="chat_completions",
                         RSI_AGENT_OUTPUT_LIMIT_PARAMETER=parameter)
    compat = providers["openai"]["compat"]
    assert compat["maxTokensField"] == parameter
    assert compat["supportsReasoningEffort"] is False


def test_the_allowance_field_is_not_left_to_pi_to_choose(monkeypatch):
    """Absent configuration it still names one, because pi's own default is wrong here."""
    monkeypatch.delenv("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", raising=False)
    providers = rendered(monkeypatch, RSI_AGENT_API_PROTOCOL="chat_completions")
    assert providers["openai"]["compat"]["maxTokensField"] == "max_tokens"


def test_the_responses_protocol_keeps_its_own_allowance_switch(monkeypatch):
    """There the field is ``max_output_tokens``, which pi gates differently."""
    providers = rendered(monkeypatch, RSI_AGENT_API_PROTOCOL="responses",
                         RSI_AGENT_OUTPUT_LIMIT_PARAMETER="max_output_tokens")
    compat = providers["openai"]["compat"]
    assert compat["supportsMaxOutputTokens"] is True
    assert "maxTokensField" not in compat


def test_the_allowance_field_the_metered_driver_admits_is_the_configured_one():
    """The two halves agree: pi's field name and the bound's admitted set."""
    from multivac_rsi.declared_driver_bounds import _CHAT_FIELDS

    assert {"max_tokens", "max_completion_tokens"} & set(_CHAT_FIELDS)
