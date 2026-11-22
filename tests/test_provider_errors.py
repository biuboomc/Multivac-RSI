from __future__ import annotations

import pytest

from multivac_rsi.agent import AgentContext
from multivac_rsi.budget import Budget, Ledger, LedgerKind
from multivac_rsi.provider_errors import (
    ProviderRetryExhausted,
    classify_provider_error,
    retry_provider_call,
)
from multivac_rsi.spec import BudgetSpec


@pytest.mark.parametrize(
    ("text", "category", "retryable"),
    [
        ("HTTP status: 429 rate limit", "rate_limited", True),
        ("status=503 upstream unavailable", "upstream", True),
        ("status_code=400 invalid request", "request", False),
        ("connection timed out", "transient", True),
    ],
)
def test_provider_failure_classification(text, category, retryable):
    failure = classify_provider_error(text)
    assert failure.category == category
    assert failure.retryable is retryable


def test_metered_llm_records_redacted_provider_error(tmp_path):
    class Failing:
        def complete(self, prompt, *, system=None, max_tokens=2048):
            raise RuntimeError("status=429 sk-secret-token rate limit")

    ledger = Ledger(tmp_path / "ledger.jsonl")
    budget = Budget(BudgetSpec(wall_s=60, llm_tokens=100), ledger)
    llm = AgentContext.wrap_llm(Failing(), budget)
    assert llm is not None
    with pytest.raises(RuntimeError):
        llm.complete("hello")
    rows = ledger.of_kind(LedgerKind.PROVIDER_ERROR)
    assert len(rows) == 1
    assert rows[0].data["category"] == "rate_limited"
    assert "sk-secret" not in rows[0].data["message"]


def test_retry_helper_only_retries_idempotent_transient_operation():
    calls = []
    sleeps = []

    def operation():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("status=503 upstream unavailable")
        return "ok"

    result, receipt = retry_provider_call(
        operation,
        max_attempts=3,
        base_delay_s=1,
        sleeper=sleeps.append,
    )
    assert result == "ok"
    assert receipt.attempts == 3
    assert sleeps == [1, 2]


def test_retry_helper_does_not_retry_bad_request():
    calls = []

    def operation():
        calls.append(1)
        raise RuntimeError("status=400 invalid request")

    with pytest.raises(ProviderRetryExhausted) as exc:
        retry_provider_call(operation, max_attempts=3, base_delay_s=0)
    assert len(calls) == 1
    assert exc.value.receipt.attempts == 1
