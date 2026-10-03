from __future__ import annotations

import pytest

from rsiplat.agent import AgentContext
from rsiplat.budget import Budget, Ledger, LedgerKind
from rsiplat.provider_errors import classify_provider_error
from rsiplat.spec import BudgetSpec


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
