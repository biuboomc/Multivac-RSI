from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from multivac_rsi.agent_driver import (BILLED, COULD_NOT_BILL, NOT_PROBED, PROBE_TIMEOUT_S,
                                  AgentDriverSpec, DriverProbe, OpenAICompatibleDriver, driver_env)
from multivac_rsi.runner.engines import PiHarness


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
    harness = PiHarness()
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
    harness = PiHarness()
    harness.start(workdir=tmp_path, config={"agent_driver": spec.to_dict()})
    env = harness._engine_env()
    assert env["RSI_AGENT_API_PROTOCOL"] == "responses"
    assert env["RSI_AGENT_OUTPUT_LIMIT_PARAMETER"] == "max_output_tokens"
    assert env["RSI_AGENT_TIMEOUT_S"] == "7200"


# --- the driver pre-flight ---------------------------------------------------
#
# The injected-opener doubles above cannot express what the pre-flight reads. A
# refusal's *body* is what tells a spent key from a wrong one, and that body
# only exists once urllib has raised an ``HTTPError`` over a real socket, with
# a real status line and real headers. So these answer on a loopback port.

#: A key that exists only here. It must never appear in a reading.
PROBE_KEY = "test-only-not-a-credential"

#: new-api, direct: the signature is in ``type``; ``code`` is absent.
NEW_API_401 = {"type": "new_api_error", "message": "Invalid token"}
#: tensoris, proxied: the signature is in ``code``; ``type`` is absent.
TENSORIS_401 = {"code": "invalid_api_key", "message": "Invalid API key"}
#: A quota refusal stating the balance in a field of its own...
QUOTA_403_FIELD = {"error": {"message": "insufficient user quota", "type": "new_api_error",
                             "code": "insufficient_user_quota", "user_quota": 0.0}}
#: ...and one stating it only in prose, which is the harder of the two to read.
QUOTA_403_PROSE = {"error": {"message": "insufficient user quota: balance 0.41 remaining",
                             "code": "insufficient_user_quota"}}
#: What a listing path answers. A completion path answering this bills nothing.
LISTING = {"data": [{"id": "listed-model"}]}


class _Gateway:
    """Answers a listing path and a completion path with whatever it was given."""

    def __init__(self, *, completion, listing=(200, LISTING)):
        self.listing, self.completion = listing, completion
        self.sent: list[dict] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep pytest output clean
                pass

            def _answer(self, pair, body=b""):
                status, payload = pair
                raw = json.dumps(payload).encode("utf-8")
                gateway.sent.append({
                    "method": self.command, "path": self.path, "request": body,
                    "authorized": self.headers.get("Authorization") == f"Bearer {PROBE_KEY}",
                })
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._answer(gateway.listing)

            def do_POST(self):
                self._answer(gateway.completion,
                             self.rfile.read(int(self.headers.get("Content-Length") or 0)))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(timeout=10)
        return False

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/v1"


def _probe_spec(base_url: str, **extra) -> AgentDriverSpec:
    """A driver shaped like the shipped examples: a remote gateway, a named key
    variable, and the two-hour inference deadline every one of them carries."""
    return AgentDriverSpec(kind="openai_compatible", base_url=base_url, model="probe-model",
                           api_key_env="PROBE_KEY_ENV", timeout_s=7200.0, **extra)


@pytest.mark.parametrize("body,balance", [(QUOTA_403_FIELD, "0.0"), (QUOTA_403_PROSE, "0.41")])
def test_a_listing_answering_200_is_never_the_key_working(body, balance):
    """The measured case: /models says 200 for a key a completion refuses.

    ``health()`` returns True here, which is why it could never have closed
    this gap, and why the pre-flight bills a call instead of listing models.
    """
    with _Gateway(completion=(403, body)) as gateway:
        driver = OpenAICompatibleDriver(_probe_spec(gateway.base_url), api_key=PROBE_KEY)
        assert driver.health() is True  # the old bool, on this very endpoint
        reading = driver.probe()
        sent = list(gateway.sent)
    assert reading.outcome == COULD_NOT_BILL and reading.billed is False
    assert reading.established is True
    assert reading.status == 403
    assert reading.error_code == "insufficient_user_quota"
    assert reading.balance == balance
    assert reading.base_url == gateway.base_url and reading.path == "/chat/completions"
    assert reading.api_key_env == "PROBE_KEY_ENV"
    assert "insufficient user quota" in (reading.message or "")
    assert balance in reading.summary()
    # The credential was offered, and is in none of what comes back out.
    assert (sent[-1]["method"], sent[-1]["path"], sent[-1]["authorized"]) == (
        "POST", "/v1/chat/completions", True)
    assert PROBE_KEY not in json.dumps(reading.to_dict()) + reading.summary()


def test_a_working_key_bills_even_when_it_answers_no_text():
    """Billing is read off the answer's shape and usage, not off its text.

    A reasoning model given one token produces none, and an empty completion is
    still a completion that was charged for; ``complete()`` would have raised.
    """
    answered = (200, {"choices": [{"message": {"content": ""}}],
                      "usage": {"prompt_tokens": 4, "completion_tokens": 1}})
    with _Gateway(completion=answered) as gateway:
        driver = OpenAICompatibleDriver(_probe_spec(gateway.base_url), api_key=PROBE_KEY)
        reading = driver.probe()
        spent, sent = driver.usage.to_dict(), list(gateway.sent)
    assert reading.outcome == BILLED and reading.billed is True
    assert reading.status == 200 and reading.completion_shaped is True
    assert reading.usage == {"prompt_tokens": 4, "completion_tokens": 1}
    assert reading.base_url == gateway.base_url
    assert reading.error_code is None and reading.balance is None
    # One minimal request, and the spend is visible rather than hidden.
    assert spent == {"requests": 1, "prompt_tokens": 4, "completion_tokens": 1, "failures": 0}
    assert json.loads(sent[-1]["request"]) == {
        "model": "probe-model", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}


def test_a_completion_path_answering_a_listing_cannot_be_billed():
    """200 is not the question, and a ``data`` array is not a completion."""
    with _Gateway(completion=(200, LISTING)) as gateway:
        reading = OpenAICompatibleDriver(_probe_spec(gateway.base_url), api_key=PROBE_KEY).probe()
    assert reading.outcome == COULD_NOT_BILL and reading.billed is False
    assert reading.status == 200 and reading.completion_shaped is False
    assert "listing" in reading.reason and "not evidence" in reading.reason


@pytest.mark.parametrize("body,code,kind", [
    (NEW_API_401, None, "new_api_error"),
    (TENSORIS_401, "invalid_api_key", None),
])
def test_both_gateway_401_signatures_are_reported_distinctly(body, code, kind):
    """Two gateways serve these credentials and sign a 401 differently.

    A bare status code identifies none of the three readings a 401 has, so the
    reading keeps ``code`` and ``type`` apart, as written, beside the endpoint.
    """
    with _Gateway(completion=(401, body)) as gateway:
        reading = OpenAICompatibleDriver(_probe_spec(gateway.base_url), api_key=PROBE_KEY).probe()
    assert reading.outcome == COULD_NOT_BILL and reading.status == 401
    assert (reading.error_code, reading.error_type) == (code, kind)
    assert reading.base_url == gateway.base_url
    assert gateway.base_url in reading.summary()
    # The refusal says what would have to change rather than just "401".
    for named in ("three readings", "spent", "wrong", "PROBE_KEY_ENV"):
        assert named in reading.reason, named


def test_an_unreachable_endpoint_establishes_nothing_either_way():
    """A control host with no route to the gateway has not condemned the key.

    Workers reach it through the configured driver proxy, so this must not read
    as a refusal -- and a launch must not be blocked by it.
    """
    with _Gateway(completion=(200, LISTING)) as gateway:
        closed = gateway.base_url  # that port stops answering when the block ends
    reading = OpenAICompatibleDriver(_probe_spec(closed), api_key=PROBE_KEY).probe(timeout_s=5)
    assert reading.outcome == NOT_PROBED
    assert reading.billed is False and reading.established is False
    assert reading.status is None and reading.base_url == closed
    assert "nothing answered" in reading.reason


def test_a_driver_whose_key_never_arrived_sends_nothing_at_all():
    """An unset variable is not a wrong key, and must not be offered as one."""
    with _Gateway(completion=(200, LISTING)) as gateway:
        reading = OpenAICompatibleDriver(_probe_spec(gateway.base_url), api_key=None).probe()
        assert gateway.sent == []
    assert reading.outcome == NOT_PROBED and reading.billed is False
    assert "PROBE_KEY_ENV" in reading.reason and "credential_files" in reading.reason


def test_the_pre_flight_does_not_inherit_the_two_hour_inference_deadline():
    """Every shipped example sets timeout_s 7200. A pre-flight on that deadline
    is not a pre-flight; it is a two-hour hang in front of a launch."""
    seen = []

    def opener(req, timeout):
        seen.append(timeout)
        return _Response({"choices": [{"message": {"content": "ok"}}]})

    spec = _probe_spec("http://provider/v1")
    assert spec.timeout_s == 7200.0
    driver = OpenAICompatibleDriver(spec, api_key=PROBE_KEY, opener=opener)
    assert driver.probe().billed is True
    assert seen == [PROBE_TIMEOUT_S] and PROBE_TIMEOUT_S <= 60
    assert driver.complete("hello") == "ok"  # inference still gets its own deadline
    assert seen[1] == 7200.0


def test_three_outcomes_are_named_and_a_fourth_cannot_be_constructed():
    """Anything reading ``!= COULD_NOT_BILL`` as a pass must not meet a fourth."""
    assert sorted({BILLED, COULD_NOT_BILL, NOT_PROBED}) == ["billed", "could_not_bill", "not_probed"]
    with pytest.raises(ValueError, match="outcome"):
        DriverProbe("ok")


#: The body a real new-api gateway returned for a spent key, 2026-11-09, with
#: the request id shortened. Captured rather than invented, because the eight
#: field names `_BALANCE_FIELDS` guesses at are none of the ones it uses.
SPENT_KEY_BODY = {
    "error": {
        "code": "insufficient_user_quota",
        "message": ("Insufficient user quota, remaining quota: \uff04-0.033030 "
                    "(request id: 2026110917534308498)"),
        "param": "",
        "type": "new_api_error",
    },
}


def test_a_negative_balance_keeps_its_sign(monkeypatch):
    """An overdrawn account must not be reported as money in hand.

    Measured: this gateway states the balance only in the prose message, and
    with a greedy gap the minus sign was eaten before the capture was tried,
    so ``\uff04-0.033030`` was read as ``0.033030`` and the reason read "it
    reports 0.033030 remaining".
    """
    from multivac_rsi.agent_driver import _BALANCE_IN_TEXT, _BALANCE_FIELDS

    message = SPENT_KEY_BODY["error"]["message"]
    found = _BALANCE_IN_TEXT.search(message)
    assert found and found.group(1) == "-0.033030"
    # And the fields are not why it was found: this body uses none of them as
    # a key. Checked as keys, not as substrings -- `user_quota`, `remaining`
    # and `quota` all occur inside "insufficient_user_quota" and "remaining
    # quota", so a substring test here passes for the wrong reason.
    def keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(item) for item in value.values())) \
                if value else set(value)
        if isinstance(value, list):
            return set().union(*(keys(item) for item in value)) if value else set()
        return set()

    assert not keys(SPENT_KEY_BODY) & set(_BALANCE_FIELDS)


def test_a_responses_probe_sends_what_codex_sends_and_respects_the_output_floor():
    """v02acc-b3-20261111a: the launch probe on ``/responses`` was refused 400
    ``invalid_request_format`` while Codex billed 21 calls on the same key.

    Measured on that gateway: ``max_output_tokens`` 1 is refused (the Responses
    API floor is 16) and 16 or none is accepted. Codex sends typed message items.
    """
    import io
    from urllib.error import HTTPError
    sent = []

    def opener(req, timeout):
        body = json.loads(req.data)
        sent.append(body)
        limit = body.get("max_output_tokens")
        if limit is not None and limit < 16:
            raise HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(json.dumps(
                {"error": {"code": "invalid_request_format", "type": "invalid_request_error"}}).encode()))
        return _Response({"output": [{"type": "reasoning"}], "usage": {"input_tokens": 57, "output_tokens": 16}})

    spec = _probe_spec("http://provider/v1", api_protocol="responses", output_limit_parameter="max_output_tokens")
    reading = OpenAICompatibleDriver(spec, api_key=PROBE_KEY, opener=opener).probe()
    assert reading.outcome == BILLED and reading.path == "/responses", reading.summary()
    assert sent[-1]["input"] == [{"type": "message", "role": "user",
                                  "content": [{"type": "input_text", "text": "ping"}]}]
    assert sent[-1]["max_output_tokens"] == 16
