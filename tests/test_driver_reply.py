"""Reply facts: what an ``llm`` ledger row records and what an empty answer is named from.

The shapes here are the ones observed on 2026-11-15, rebuilding rsihub
``mutate``'s ask on tasr26 (deepseek-v4.1-flash through the site gateway,
chat completions) from that run's own records. Shapes only: lengths stand in
for text, and no reply text from that run appears in this file.

* tasr26 at ``max_tokens`` 24384 (8000 + reasoning_allowance 16384), three of
  three asks and the shortened retry: ``finish_reason: "length"``, message
  ``{role, reasoning_content: <~100k chars>, content: ""}``, usage
  ``completion_tokens == reasoning_tokens == 24384``, ``text_tokens: 0``.
* tasr26 at 65344: ``finish_reason: "stop"``, content 1093 chars,
  ``reasoning_tokens`` 3692 / 4360.
* epfl6 at 24384: ``finish_reason: "stop"``, ``reasoning_tokens`` 12338.
"""

from __future__ import annotations

import json

import pytest

from multivac_rsi.agent import AgentContext
from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
from multivac_rsi.budget import Budget, Ledger, LedgerKind
from multivac_rsi.driver_reply import (checked_facts, empty_reply_cause, reply_facts,
                                  reply_text, usage_facts)
from multivac_rsi.driver_requests import BudgetedDriverRequests, openai_usage_tokens
from multivac_rsi.loop_operations.part_edit import PartEditRefused, last_reply, require_text
from multivac_rsi.spec import BudgetSpec

#: Stands in for reasoning text; a row or refusal containing it leaked text.
REASONING_MARK = "REASONING-TEXT-MUST-NOT-LEAK "


def tasr26_exhausted(limit=24384):
    """The tasr26 mutate reply at 8000 + 16384: all reasoning, no answer."""
    return {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "logprobs": None, "finish_reason": "length",
                         "message": {"role": "assistant",
                                     "reasoning_content": REASONING_MARK * 40,
                                     "content": ""}}],
            "usage": {"completion_tokens": limit,
                      "completion_tokens_details": {"reasoning_tokens": limit,
                                                    "text_tokens": 0},
                      "prompt_tokens": 1063,
                      "prompt_tokens_details": {"cached_tokens": 512, "text_tokens": 1063},
                      "total_tokens": 1063 + limit}}


def tasr26_answered():
    """The same ask at 65344: it stopped, with reasoning and an answer."""
    return {"choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant",
                                     "reasoning_content": REASONING_MARK,
                                     "content": "x" * 1093}}],
            "usage": {"completion_tokens": 4008,
                      "completion_tokens_details": {"reasoning_tokens": 3692,
                                                    "text_tokens": 315},
                      "prompt_tokens": 1063, "total_tokens": 5071}}


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def driver(payload, allowance=16384):
    spec = AgentDriverSpec(kind="openai_compatible", base_url="http://provider/v1",
                           model="m", reasoning_allowance=allowance)
    return OpenAICompatibleDriver(spec, opener=lambda req, timeout: _Response(payload))


# ------------------------------------------------------------- the facts

def test_the_tasr26_reply_reads_as_reasoning_that_used_the_whole_limit():
    facts = reply_facts(tasr26_exhausted(), protocol="chat_completions")
    assert facts == {"prompt_tokens": 1063, "completion_tokens": 24384,
                     "reasoning_tokens": 24384, "finish_reason": "length",
                     "content_empty": True, "content_shape": "string",
                     "reasoning_returned": True}


def test_an_answered_reply_is_not_empty_and_keeps_its_counts():
    facts = reply_facts(tasr26_answered(), protocol="chat_completions")
    assert facts["finish_reason"] == "stop" and facts["content_empty"] is False
    assert (facts["completion_tokens"], facts["reasoning_tokens"]) == (4008, 3692)


def test_reasoning_tokens_are_left_out_when_the_provider_did_not_report_them():
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
             "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
    assert "reasoning_tokens" not in reply_facts(reply, protocol="chat_completions")


def test_content_given_as_text_parts_is_text():
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}]}
    assert reply_text(reply, protocol="chat_completions") == "ab"
    assert reply_facts(reply, protocol="chat_completions")["content_shape"] == "parts"
    assert driver(reply).complete("p") == "ab"


def test_other_protocols_name_their_own_stop_reasons():
    messages = {"content": [{"type": "thinking", "thinking": "t"}], "stop_reason": "max_tokens",
                "usage": {"input_tokens": 5, "output_tokens": 9}}
    facts = reply_facts(messages, protocol="messages")
    assert (facts["finish_reason"], facts["content_empty"], facts["reasoning_returned"]) == (
        "max_tokens", True, True)
    assert reply_text(messages, protocol="messages") == ""
    responses = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                 "output": [{"type": "reasoning"}],
                 "usage": {"input_tokens": 5, "output_tokens": 9,
                           "output_tokens_details": {"reasoning_tokens": 9}}}
    facts = reply_facts(responses, protocol="responses")
    assert (facts["finish_reason"], facts["reasoning_tokens"], facts["content_empty"]) == (
        "max_output_tokens", 9, True)


def test_facts_never_carry_text_and_reject_what_is_not_a_count():
    facts = reply_facts(tasr26_exhausted(), protocol="chat_completions")
    assert REASONING_MARK.strip() not in json.dumps(facts)
    assert checked_facts({"prompt_tokens": -1, "completion_tokens": "9", "content_empty": 1,
                          "finish_reason": "x" * 65, "text": "leak"}) == {}
    assert usage_facts(tasr26_exhausted()["usage"]) == {
        "prompt_tokens": 1063, "completion_tokens": 24384, "reasoning_tokens": 24384}


# ------------------------------------------------------- the driver keeps them

def test_complete_returns_the_empty_answer_and_keeps_what_the_reply_said():
    d = driver(tasr26_exhausted())
    assert d.complete("p", max_tokens=8000) == ""
    facts = d.last_reply()
    assert facts["output_limit"] == 24384 and facts["reasoning_allowance"] == 16384
    assert facts["finish_reason"] == "length" and facts["reasoning_tokens"] == 24384


# ------------------------------------------------------- the ledger row

def test_an_llm_row_records_the_providers_counts_not_a_length_estimate(tmp_path):
    budget = Budget(BudgetSpec(wall_s=600), Ledger(tmp_path / "ledger.jsonl"))
    model = AgentContext.wrap_llm(driver(tasr26_exhausted()), budget)
    assert model.complete("p" * 4000, max_tokens=8000) == ""
    (row,) = budget.ledger.of_kind(LedgerKind.LLM)
    assert row.tokens == 1063 + 24384, "the row charged an estimate, not the provider's usage"
    assert row.data["tokens_from"] == "provider_usage"
    assert row.data["reply"] == {
        "prompt_tokens": 1063, "completion_tokens": 24384, "reasoning_tokens": 24384,
        "finish_reason": "length", "content_empty": True, "content_shape": "string",
        "reasoning_returned": True, "output_limit": 24384, "reasoning_allowance": 16384}
    assert REASONING_MARK.strip() not in (tmp_path / "ledger.jsonl").read_text()
    assert model.last_reply()["finish_reason"] == "length"


def test_a_handle_without_reply_facts_still_says_its_tokens_were_estimated(tmp_path):
    class Plain:
        def complete(self, prompt, *, system=None, max_tokens=1):
            return "answer"

    budget = Budget(BudgetSpec(wall_s=600), Ledger(tmp_path / "ledger.jsonl"))
    AgentContext.wrap_llm(Plain(), budget).complete("p" * 40)
    (row,) = budget.ledger.of_kind(LedgerKind.LLM)
    assert row.data == {"tokens_from": "length_estimate"}


def test_a_metered_settlement_carries_the_facts_and_survives_resume(tmp_path):
    path = tmp_path / "ledger.jsonl"
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=100_000), Ledger(path))
    BudgetedDriverRequests(budget).execute(
        operation="/chat/completions", payload=b"{}", token_bound=30_000,
        send=tasr26_exhausted,
        usage=lambda r: openai_usage_tokens(r, protocol="chat_completions"),
        reply=lambda r: reply_facts(r, protocol="chat_completions"))
    (row,) = budget.ledger.of_kind(LedgerKind.LLM)
    assert row.data["reply"]["finish_reason"] == "length"
    assert row.data["reply"]["content_empty"] is True
    resumed = Budget.resume(BudgetSpec(wall_s=600, llm_tokens=100_000),
                            Ledger(path, load_existing=True))
    assert resumed.remaining().llm_tokens == 100_000 - (1063 + 24384)


def test_a_reply_reader_that_fails_does_not_fail_a_billed_request(tmp_path):
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=100_000), Ledger(tmp_path / "l.jsonl"))

    def broken(_):
        raise KeyError("shape")

    BudgetedDriverRequests(budget).execute(
        operation="/chat/completions", payload=b"{}", token_bound=30_000,
        send=tasr26_exhausted,
        usage=lambda r: openai_usage_tokens(r, protocol="chat_completions"), reply=broken)
    (row,) = budget.ledger.of_kind(LedgerKind.LLM)
    assert "reply" not in row.data


# ------------------------------------------------------- the refusal

def exhausted_facts(allowance=16384):
    facts = reply_facts(tasr26_exhausted(), protocol="chat_completions")
    facts.update(output_limit=8000 + allowance)
    if allowance:
        facts["reasoning_allowance"] = allowance
    return facts


def test_a_declared_allowance_that_ran_out_is_told_to_grow_not_to_be_declared():
    cause = empty_reply_cause(exhausted_facts())
    assert "reasoning_tokens=24384" in cause and "16384" in cause
    assert "raise it" in cause
    assert "declare loop.driver" not in cause.lower()


def test_an_undeclared_allowance_that_ran_out_is_told_to_be_declared():
    facts = exhausted_facts(allowance=0)
    assert "declare loop.driver.reasoning_allowance" in empty_reply_cause(facts)


@pytest.mark.parametrize("finish, says", [
    ("content_filter", "content filter"),
    ("tool_calls", "tool call"),
    ("stop", "finished normally"),
])
def test_other_causes_are_named_as_themselves(finish, says):
    facts = {"finish_reason": finish, "prompt_tokens": 10, "completion_tokens": 3,
             "content_empty": True, "reasoning_returned": finish == "stop"}
    cause = empty_reply_cause(facts)
    assert says in cause
    assert "reasoning_allowance" not in cause


def test_a_length_stop_that_was_not_reasoning_names_max_tokens():
    facts = {"finish_reason": "length", "completion_tokens": 8000, "reasoning_tokens": 0,
             "content_empty": True}
    cause = empty_reply_cause(facts)
    assert "max_tokens" in cause and "reasoning_allowance" not in cause


def test_with_no_facts_the_cause_is_said_to_be_unknown():
    with pytest.raises(PartEditRefused) as refusal:
        require_text("", "the replacement of igp.py")
    assert "not known" in str(refusal.value)
    assert "reasoning_allowance" not in str(refusal.value)


def test_require_text_names_the_cause_the_handle_observed(tmp_path):
    budget = Budget(BudgetSpec(wall_s=600), Ledger(tmp_path / "ledger.jsonl"))
    model = AgentContext.wrap_llm(driver(tasr26_exhausted()), budget)
    answer = model.complete("p", max_tokens=8000)
    with pytest.raises(PartEditRefused) as refusal:
        require_text(answer, "the replacement of igp.py", reply=last_reply(model))
    message = str(refusal.value)
    assert "finish_reason=length" in message and "raise it" in message
    assert REASONING_MARK.strip() not in message
