"""The bridge asks for the stream usage its own metering requires.

An evaluated harness reaches its model over shared-file delivery, and a
streamed OpenAI-compatible chat reply carries ``usage`` only when the request
asked for it with ``stream_options.include_usage``. OpenClaw does not ask, so
``driver_streams.finish()`` had nothing to settle on and every unit was refused
``driver stream has no complete terminal usage receipt``. Measured on WildClaw
#15-#18, 2026-11-23/24: six units refused that way, and with the server's
``--enable-force-include-usage`` instead, six refused as ``conflicting
streaming usage receipts`` -- vLLM 0.32.0's flag also turns on *continuous*
usage, which puts a different cumulative receipt on every chunk.

So the one shape that works is a request-side field, which no server switch
sets: ``stream_options: {"include_usage": true}`` and no
``continuous_usage_stats``. The bridge adds exactly that, to the same bytes it
forwards and meters.

Only this bridge does it. The TCP proxy is left alone deliberately: every
engine that uses it is accepted today, so there is no observed failure there to
fix, and leaving it out makes "the four engines' bytes do not change" a
property of the code rather than a claim needing measurement.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_driver_stream_budget import frame, gateway

from multivac_rsi import driver_file_bridge as bridge_module
from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
from multivac_rsi.driver_requests import DriverUsageUnavailable

CHAT = "/chat/completions"


def chat_spec(**changes):
    values = dict(kind="local_serve", base_url="http://127.0.0.1:8000/v1", model="qwen3-8-27b-driver",
                  api_key_env="", api_protocol="chat_completions", output_limit_parameter="max_tokens")
    values.update(changes)
    return AgentDriverSpec(**values)


class _Capture:
    """Records the exact bytes it is handed; never meters.

    ``called`` is set once per call, so a clause can wait for the call rather
    than wait for the bridge's answer and then assume the two are the same
    thing. They are not: an answer the bridge produced *instead* of calling
    the driver -- a rejected envelope is a 400 -- arrives just as promptly, and
    the assertion that then fails is "the capture is empty", which says nothing
    about why.
    """

    def __init__(self, protocol="chat_completions"):
        self.spec = SimpleNamespace(operation=CHAT, api_protocol=protocol)
        self.streamed: list[bytes] = []
        self.forwarded: list[bytes] = []
        self.called = threading.Event()

    def stream_request(self, payload, **kwargs):
        self.streamed.append(payload)
        self.called.set()
        return iter([b"data: [DONE]\n\n"])

    def forward_request(self, payload):
        self.forwarded.append(payload)
        self.called.set()
        return {"id": "reply", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def _bridge(tmp_path, driver, **options):
    parent = tmp_path / "shared"
    parent.mkdir(exist_ok=True)
    edits: list[dict] = []
    bridge = bridge_module.SharedFileDriverBridge(
        driver, api_key="scoped", scope_id="scope-1", root_parent=parent, poll_s=0.005,
        on_request_edit=lambda **fields: edits.append(fields), **options)
    return bridge, edits


def _send(bridge, body: dict | bytes, request_id=None):
    """Put one request where the bridge will claim it -- atomically.

    The bridge's serve loop scans this directory every ``poll_s`` (5 ms here),
    claims whatever looks like a request by renaming it, and parses what it
    then reads; a malformed envelope is answered 400 and never reaches the
    driver (``_handle``). A plain ``write_text`` is not atomic, so the loop can
    claim the file mid-write and read a truncated document -- and the clause
    that follows sees an answer, an empty capture, and nothing to say why. The
    real client does not write that way either: ``driver_file_bridge`` builds
    the file under a temporary name, fsyncs it and ``os.replace``s it into
    place. This does the same. The temporary name deliberately has no ``.json``
    suffix, which is what the loop filters on, so the half-written file is
    never a candidate.
    """
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    envelope = {"authorization": "Bearer scoped", "path": "/v1" + CHAT,
                "body_b64": base64.b64encode(raw).decode("ascii")}
    request_id = request_id or uuid4().hex
    temporary = bridge.requests / (request_id + ".partial")
    temporary.write_text(json.dumps(envelope), encoding="utf-8")
    os.replace(temporary, bridge.requests / (request_id + ".json"))
    return request_id, raw


#: How long a clause here is willing to wait for something that takes
#: milliseconds when the machine is idle. It is an **upper bound on patience**,
#: not a budget being asserted: nothing in this file measures how fast the
#: bridge is, and a bound that expires means the thing never happened, not that
#: it was slow. The old 5.0 s read as a deadline and made these clauses
#: sensitive to the load on the host -- measured on 2026-11-25 by the review of
#: FIX-P, on two unrelated heads: 0.05 s turns 5 and 6 of the 7 clauses red,
#: 60 s turns all 7 green on both. A clause that fails here now waits longer
#: before it does, and says what did not happen.
WAIT_S = 60.0


def _wait(predicate, timeout_s=WAIT_S):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _answer(bridge, request_id):
    """The bridge's own answer to one request, or ``None`` if it wrote none."""
    path = bridge.responses / (request_id + ".json")
    if not _wait(path.exists):
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _served(bridge, request_id, driver=None, status=200):
    """Wait for the bridge to answer, and refuse to pass on an answer it made alone.

    Every clause in this file is about what the driver was handed, so an answer
    the bridge produced without reaching the driver is not a pass -- it is the
    one failure mode that used to show up as an empty capture list two lines
    later. The status is read, and where the clause hands over its capture the
    call itself is waited for.
    """
    answer = _answer(bridge, request_id)
    assert answer is not None, (
        "the bridge wrote no answer for %s within %.0f s" % (request_id, WAIT_S))
    assert answer.get("status") == status, (
        "the bridge answered %r, which it does without reaching the driver: %r"
        % (answer.get("status"), answer))
    if driver is not None:
        assert driver.called.wait(WAIT_S), (
            "the bridge answered %r but the driver was never called" % (answer.get("status"),))
        driver.called.clear()
    return True


def _streaming_body(model="m", **extra):
    # A metered driver refuses a streaming request that does not name the
    # configured model ("streaming request must bind the selected driver
    # model"), so the end-to-end test passes the real one; the capture doubles
    # never validate and keep the short name.
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": True}
    body.update(extra)
    return body


def test_a_streaming_chat_request_that_does_not_ask_for_usage_is_given_include_usage(tmp_path):
    """The whole of fix-l: the field the metering needs, added to what is sent."""
    driver = _Capture()
    bridge, edits = _bridge(tmp_path, driver)
    with bridge:
        request_id, _ = _send(bridge, _streaming_body())
        assert _served(bridge, request_id, driver)
    assert len(driver.streamed) == 1
    sent = json.loads(driver.streamed[0])
    assert sent["stream_options"] == {"include_usage": True}
    assert "continuous_usage_stats" not in sent["stream_options"]
    # Nothing else moved.
    assert {k: v for k, v in sent.items() if k != "stream_options"} == _streaming_body()
    # One row for the request, and it says what was done.
    assert len(edits) == 1
    assert (edits[0]["added"], edits[0]["rewritten"], edits[0]["had_stream_options"]) == (True, False, False)


def test_a_request_that_already_asks_is_forwarded_byte_for_byte(tmp_path):
    """A consumer that already asks must not have its bytes rewritten at all."""
    driver = _Capture()
    bridge, edits = _bridge(tmp_path, driver)
    with bridge:
        request_id, raw = _send(bridge, _streaming_body(stream_options={"include_usage": True}))
        assert _served(bridge, request_id, driver)
    assert driver.streamed == [raw], "an asking request must be forwarded unchanged, byte for byte"
    assert edits == [], "nothing was done, so nothing is journalled"


def test_an_existing_stream_options_map_keeps_its_other_keys(tmp_path):
    """``include_usage`` is ensured; the sender's own keys are its business.

    ``continuous_usage_stats`` is never added here, and never removed either:
    a consumer that asked for continuous usage chose the receipts it will get,
    and the metering's existing rule answers for that.
    """
    driver = _Capture()
    bridge, edits = _bridge(tmp_path, driver)
    with bridge:
        first, _ = _send(bridge, _streaming_body(stream_options={"include_usage": False}))
        assert _served(bridge, first, driver)
        second, _ = _send(bridge, _streaming_body(stream_options={"continuous_usage_stats": True}))
        assert _served(bridge, second, driver)
    rewritten = json.loads(driver.streamed[0])["stream_options"]
    kept = json.loads(driver.streamed[1])["stream_options"]
    assert rewritten == {"include_usage": True}
    assert kept == {"continuous_usage_stats": True, "include_usage": True}
    assert [(e["added"], e["rewritten"]) for e in edits] == [(False, True), (True, False)]


def test_a_non_streaming_chat_request_is_untouched(tmp_path):
    """Non-streaming replies carry their own usage object; there is nothing to ask for."""
    driver = _Capture()
    bridge, edits = _bridge(tmp_path, driver)
    with bridge:
        request_id, raw = _send(bridge, {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                         "max_tokens": 4})
        assert _served(bridge, request_id, driver)
    assert driver.forwarded == [raw] and driver.streamed == [] and edits == []


@pytest.mark.parametrize("protocol", ["messages", "responses"])
def test_only_chat_completions_is_edited(tmp_path, protocol):
    """``stream_options`` is a chat field; the other protocols carry their own usage."""
    driver = _Capture(protocol=protocol)
    bridge, edits = _bridge(tmp_path, driver)
    with bridge:
        request_id, raw = _send(bridge, _streaming_body())
        assert _served(bridge, request_id, driver)
    assert driver.streamed == [raw] and edits == []


def test_the_bridge_meters_a_stream_that_only_answers_when_asked(tmp_path, monkeypatch):
    """End to end, against an upstream that behaves as vLLM does.

    The stub emits a terminal usage chunk only when the request asked for one,
    which is what an OpenAI-compatible server does and what made every WildClaw
    unit unscoreable. Two things are pinned here that a unit test of the edit
    alone cannot pin: the metering settles (so the bytes the edit produced are
    the bytes the driver sent and bounded), and the ledger's ``ref`` is the
    digest of the **edited** payload -- there is no second, unedited copy that
    the accounting could be keyed on.
    """
    gate, budget, _ = gateway(tmp_path, 4000)
    driver = OpenAICompatibleDriver(chat_spec(), budget=budget,
                                    request_token_bound=lambda path, raw: 60)
    seen: list[bytes] = []

    def upstream(path, raw):
        seen.append(raw)
        request = json.loads(raw)
        asked = (request.get("stream_options") or {}).get("include_usage") is True
        body = frame({"id": "chat1", "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
        if asked:
            body += frame({"id": "chat1", "choices": [],
                           "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}})
        return iter([body + b"data: [DONE]\n\n"])

    monkeypatch.setattr(driver, "_send_stream_request", upstream)

    bridge, edits = _bridge(tmp_path, driver)
    with bridge:
        request_id, raw = _send(bridge, _streaming_body(model=chat_spec().model))
        assert _served(bridge, request_id)
        reply = json.loads((bridge.responses / (request_id + ".json")).read_text(encoding="utf-8"))

    assert reply["status"] == 200, reply
    assert len(edits) == 1 and edits[0]["added"] is True
    # The edit is what went upstream, and it is not the consumer's bytes.
    assert len(seen) == 1 and seen[0] != raw
    assert json.loads(seen[0])["stream_options"] == {"include_usage": True}
    # The metering settled on the stub's single terminal receipt.
    from multivac_rsi.budget import LedgerKind
    rows = budget.ledger.of_kind(LedgerKind.LLM)
    assert len(rows) == 1 and rows[0].tokens == 25, rows
    # And the accounting is keyed on the edited bytes, not on a shadow copy.
    expected = hashlib.sha256(CHAT.encode() + bytes([0]) + seen[0]).hexdigest()
    assert rows[0].ref == "driver-request:" + expected

    # The control: the same stub, handed the consumer's own un-edited bytes,
    # is exactly the refusal #15-#18 died of.
    with pytest.raises(DriverUsageUnavailable) as error:
        list(driver.stream_request(raw, reject_unresolved=True))
    assert "terminal usage receipt" in str(error.value)


def test_an_envelope_the_bridge_cannot_read_is_answered_without_reaching_the_driver(tmp_path):
    """Why the send above is atomic, pinned as behaviour rather than asserted in a comment.

    The serve loop claims anything named like a request and parses what it
    reads; a document it cannot read is answered 400
    (``driver_request_or_usage_invalid``) and the driver is never called. That
    is correct -- bytes the bridge cannot authorize or decode must not reach an
    upstream -- and it is also exactly what a half-written request file looks
    like, which is how a non-atomic ``write_text`` in this file's own helper
    turned into four clauses failing on an empty capture list, on two heads,
    with nothing in the output to say the envelope had been rejected.

    So: a truncated envelope, written under the name the loop claims, and the
    two facts that follow from it.
    """
    driver = _Capture()
    bridge, edits = _bridge(tmp_path, driver)
    with bridge:
        request_id = uuid4().hex
        whole = json.dumps({"authorization": "Bearer scoped", "path": "/v1" + CHAT,
                            "body_b64": base64.b64encode(json.dumps(_streaming_body()).encode()).decode("ascii")})
        (bridge.requests / (request_id + ".json")).write_text(whole[:len(whole) // 2], encoding="utf-8")
        answer = _answer(bridge, request_id)
    assert answer is not None, "the bridge answers a request it cannot read, rather than dropping it"
    assert answer["status"] == 400, answer
    assert answer["code"] == "driver_request_or_usage_invalid", answer
    assert (driver.forwarded, driver.streamed, edits) == ([], [], []), (
        "nothing the bridge could not read may reach the driver")
    assert not driver.called.is_set(), "and the capture was never called at all"
