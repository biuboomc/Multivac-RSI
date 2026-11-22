"""Host-side driver retry: transient failures are resent, bounded and on the record.

v02cpu-flashrsi-20261114a ended at task_setup on one HTTP 502 from the model
gateway: ``agent_driver._request`` had no retry at all, so two improving rounds
were lost to a single transient error.
"""
from __future__ import annotations

import io
import json
import logging
import socket
from email.message import Message
from email.utils import formatdate
from urllib.error import HTTPError, URLError

import pytest

from multivac_rsi.agent import AgentContext
from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver, driver_env
from multivac_rsi.budget import Budget, Ledger, LedgerKind
from multivac_rsi.spec import BudgetSpec

SECRET = "real-credential-value-7c1e"
OK = {"choices": [{"message": {"content": "next step"}}],
      "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def http_error(code, retry_after=None, body=b'{"error": {"message": "bad gateway"}}'):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return HTTPError("http://provider/v1/chat/completions", code, "status", headers, io.BytesIO(body))


def scripted(*outcomes):
    """An opener that answers each call with the next outcome (exception or payload)."""
    calls = []

    def opener(req, timeout):
        calls.append(req)
        outcome = outcomes[min(len(calls), len(outcomes)) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return _Response(outcome)

    opener.calls = calls
    return opener


def driver(opener, *, sleeps, **spec):
    return OpenAICompatibleDriver(AgentDriverSpec(
        kind="openai_compatible", base_url="http://provider/v1", model="m", **spec),
        api_key=SECRET, opener=opener, sleeper=sleeps.append)


def metered(opener, budget, *, sleeps, bound=100, **spec):
    return OpenAICompatibleDriver(AgentDriverSpec(
        kind="openai_compatible", base_url="http://provider/v1", model="m", **spec),
        api_key=SECRET, opener=opener, budget=budget,
        request_token_bound=lambda path, payload: bound, sleeper=sleeps.append)


def budget_of(tmp_path, tokens):
    return Budget(BudgetSpec(wall_s=600, llm_tokens=tokens), Ledger(tmp_path / "ledger.jsonl"))


def retries_in(ledger):
    return [e for e in ledger.of_kind(LedgerKind.PROVIDER_ERROR) if e.note.startswith("driver retry")]


def test_one_502_then_success_succeeds_after_one_backoff():
    sleeps = []
    opener = scripted(http_error(502), OK)
    client = driver(opener, sleeps=sleeps)
    assert client.complete("hello") == "next step"
    assert len(opener.calls) == 2
    assert sleeps == [2.0]
    assert client.usage.to_dict() == {"requests": 1, "prompt_tokens": 3, "completion_tokens": 2, "failures": 0}


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_each_transient_status_is_retried(status):
    sleeps = []
    opener = scripted(http_error(status), OK)
    assert driver(opener, sleeps=sleeps).complete("hello") == "next step"
    assert len(opener.calls) == 2


def test_persistent_502_fails_after_the_configured_attempts_with_its_own_error():
    sleeps = []
    opener = scripted(http_error(502))
    client = driver(opener, sleeps=sleeps)
    with pytest.raises(HTTPError) as raised:
        client.complete("hello")
    assert raised.value.code == 502
    assert type(raised.value) is HTTPError
    assert len(opener.calls) == 4
    assert sleeps == [2.0, 4.0, 8.0]
    assert client.usage.failures == 1 and client.usage.requests == 1


def test_backoff_is_configurable_and_capped():
    sleeps = []
    opener = scripted(http_error(503))
    client = driver(opener, sleeps=sleeps, retry_attempts=6, retry_base_delay_s=3.0, retry_max_delay_s=10.0)
    with pytest.raises(HTTPError):
        client.complete("hello")
    assert len(opener.calls) == 6
    assert sleeps == [3.0, 6.0, 10.0, 10.0, 10.0]


def test_one_attempt_disables_retry():
    sleeps = []
    opener = scripted(http_error(502), OK)
    with pytest.raises(HTTPError):
        driver(opener, sleeps=sleeps, retry_attempts=1).complete("hello")
    assert len(opener.calls) == 1 and sleeps == []


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_other_4xx_is_never_retried(status):
    sleeps = []
    opener = scripted(http_error(status), OK)
    with pytest.raises(HTTPError) as raised:
        driver(opener, sleeps=sleeps).complete("hello")
    assert raised.value.code == status
    assert len(opener.calls) == 1 and sleeps == []


def test_retry_after_seconds_is_honoured_over_a_shorter_backoff():
    sleeps = []
    opener = scripted(http_error(429, retry_after="7"), OK)
    assert driver(opener, sleeps=sleeps).complete("hello") == "next step"
    assert sleeps == [7.0]


def test_retry_after_http_date_is_honoured():
    sleeps = []
    opener = scripted(http_error(503, retry_after=formatdate(__import__("time").time() + 20, usegmt=True)), OK)
    assert driver(opener, sleeps=sleeps).complete("hello") == "next step"
    assert len(sleeps) == 1 and 15.0 <= sleeps[0] <= 21.0


def test_retry_after_beyond_the_cap_ends_the_retries():
    sleeps = []
    opener = scripted(http_error(429, retry_after="120"), OK)
    with pytest.raises(HTTPError) as raised:
        driver(opener, sleeps=sleeps).complete("hello")
    assert raised.value.code == 429
    assert len(opener.calls) == 1 and sleeps == []


@pytest.mark.parametrize("reason", [ConnectionRefusedError(111, "refused"), ConnectionResetError(104, "reset"),
                                    socket.timeout("timed out")])
def test_connect_phase_transport_failures_are_retried(reason):
    # urllib wraps errors from connecting and sending in URLError.
    sleeps = []
    opener = scripted(URLError(reason), OK)
    assert driver(opener, sleeps=sleeps).complete("hello") == "next step"
    assert len(opener.calls) == 2


@pytest.mark.parametrize("error", [socket.timeout("timed out"), ConnectionResetError(104, "reset"),
                                   URLError("no host given"), ValueError("malformed body")])
def test_failures_after_the_request_was_delivered_are_not_resent(error):
    # An unwrapped timeout/reset comes from reading the response: the provider
    # may already be generating, so a resend could bill twice.
    sleeps = []
    opener = scripted(error, OK)
    with pytest.raises(type(error)):
        driver(opener, sleeps=sleeps).complete("hello")
    assert len(opener.calls) == 1 and sleeps == []


def test_metered_retry_reserves_each_attempt_and_keeps_the_failed_one_uncertain(tmp_path):
    budget = budget_of(tmp_path, 1000)
    sleeps = []
    opener = scripted(http_error(502), OK)
    client = metered(opener, budget, sleeps=sleeps)
    assert client.complete("hello") == "next step"
    # The 502 attempt was dispatched and has no receipt: its full bound stays
    # held. The success settles its measured 5 tokens. Nothing else.
    assert budget.remaining().llm_tokens == 1000 - 100 - 5
    events = [(e.data["request_id"], e.data["state"]) for e in budget.ledger
              if e.kind in (LedgerKind.LLM_REQUEST, LedgerKind.LLM) and "request_id" in e.data]
    identities = list(dict.fromkeys(identity for identity, _ in events))
    assert len(identities) == 2
    assert [state for identity, state in events if identity == identities[0]] == ["reserved", "dispatched", "uncertain"]
    assert [state for identity, state in events if identity == identities[1]] == ["reserved", "dispatched", "settled"]
    (note,) = retries_in(budget.ledger)
    assert note.data["status_code"] == 502 and note.data["attempt"] == 1 and note.data["outcome"] == "retrying"
    assert note.charged is False


def test_metered_persistent_502_holds_one_bound_per_attempt(tmp_path):
    budget = budget_of(tmp_path, 1000)
    sleeps = []
    opener = scripted(http_error(502))
    with pytest.raises(HTTPError) as raised:
        metered(opener, budget, sleeps=sleeps).complete("hello")
    assert raised.value.code == 502
    assert len(opener.calls) == 4
    assert budget.remaining().llm_tokens == 1000 - 4 * 100


def test_metered_retry_the_budget_cannot_admit_is_not_sent_and_the_502_surfaces(tmp_path):
    budget = budget_of(tmp_path, 150)
    sleeps = []
    opener = scripted(http_error(502), OK)
    with pytest.raises(HTTPError) as raised:
        metered(opener, budget, sleeps=sleeps).complete("hello")
    assert raised.value.code == 502
    assert len(opener.calls) == 1
    assert budget.remaining().llm_tokens == 50
    assert [e.data["outcome"] for e in retries_in(budget.ledger)] == ["retrying", "budget refused the retry"]


def test_metered_400_reserves_once(tmp_path):
    budget = budget_of(tmp_path, 1000)
    opener = scripted(http_error(400), OK)
    with pytest.raises(HTTPError):
        metered(opener, budget, sleeps=[]).complete("hello")
    assert len(opener.calls) == 1
    assert budget.remaining().llm_tokens == 900
    assert retries_in(budget.ledger) == []


def test_unmetered_driver_under_an_agent_budget_records_its_retries(tmp_path, caplog):
    budget = budget_of(tmp_path, None)
    sleeps = []
    opener = scripted(http_error(502, body=SECRET.encode()), OK)
    llm = AgentContext.wrap_llm(driver(opener, sleeps=sleeps), budget)
    with caplog.at_level(logging.WARNING, logger="multivac_rsi.agent_driver"):
        assert llm.complete("hello") == "next step"
    (note,) = retries_in(budget.ledger)
    assert note.ref == "llm"
    assert note.data["status_code"] == 502 and note.data["attempts"] == 4 and note.data["delay_s"] == 2.0
    assert "attempt 1/4" in caplog.text and "HTTP 502" in caplog.text
    recorded = caplog.text + json.dumps([e.data for e in budget.ledger]) + "".join(e.note for e in budget.ledger)
    assert SECRET not in recorded
    # The recovered call is charged once, as before.
    assert len(budget.ledger.of_kind(LedgerKind.LLM)) == 1


def test_probe_is_never_retried():
    sleeps = []
    opener = scripted(http_error(502), OK)
    reading = driver(opener, sleeps=sleeps).probe()
    assert reading.status == 502 and len(opener.calls) == 1 and sleeps == []


def test_retry_policy_is_spec_and_env_configurable_without_changing_default_identity():
    default = AgentDriverSpec(base_url="http://serve/v1", model="m")
    assert not any(key.startswith("retry_") for key in default.to_dict())
    assert not any("RETRY" in key for key in driver_env(default))
    tuned = AgentDriverSpec(base_url="http://serve/v1", model="m", retry_attempts=6,
                            retry_base_delay_s=1.5, retry_max_delay_s=60.0)
    assert tuned.to_dict()["retry_attempts"] == 6
    env = driver_env(tuned)
    assert env["RSI_AGENT_RETRY_ATTEMPTS"] == "6"
    again = AgentDriverSpec.from_env(env)
    assert (again.retry_attempts, again.retry_base_delay_s, again.retry_max_delay_s) == (6, 1.5, 60.0)
    assert AgentDriverSpec(**tuned.to_dict()) == tuned
    for bad in ({"retry_attempts": 0}, {"retry_attempts": True}, {"retry_base_delay_s": -1},
                {"retry_base_delay_s": 10.0, "retry_max_delay_s": 5.0}, {"retry_max_delay_s": float("inf")}):
        with pytest.raises(ValueError):
            AgentDriverSpec(base_url="http://serve/v1", **bad)
