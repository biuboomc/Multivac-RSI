"""Several model sessions in one run, told apart in one budget.

Every charge an algorithm's model handle made was recorded against the literal
ref ``"llm"``. That is enough while a run has one caller and not enough the
moment it has several: a multi-agent algorithm's claim is about what each of
its sessions did, and a ledger that says ``"llm"`` four hundred times cannot
answer it.

What must not change is the budget. ``_model_handle``'s own words: an
algorithm's spend lands on the same budget as an agent's "rather than beside
it", so "an operation cannot buy itself more inference by being an algorithm
instead of an agent" -- and now, by opening more sessions.
"""
from __future__ import annotations

import pytest

from multivac_rsi.agent import AgentContext
from multivac_rsi.budget import Budget, Ledger, LedgerKind
from multivac_rsi.spec import BudgetSpec


class Echo:
    """A model that answers with a fixed string, so charges are predictable."""

    def __init__(self, answer="ok"):
        self.answer = answer
        self.calls = []

    def complete(self, prompt, *, system=None, max_tokens=2048):
        self.calls.append(prompt)
        return self.answer


def metered(tmp_path, inner=None, *, llm_tokens=10_000):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=llm_tokens), ledger)
    return AgentContext.wrap_llm(inner or Echo(), budget), budget, ledger


def refs(ledger, kind=LedgerKind.LLM):
    return [row.ref for row in ledger.of_kind(kind)]


# --------------------------------------------------------- telling them apart

def test_each_charge_says_which_session_made_it(tmp_path):
    llm, _budget, ledger = metered(tmp_path)
    proposer, critic = llm.session("proposer"), llm.session("critic")
    proposer.complete("propose a solver")
    critic.complete("find the flaw")
    critic.complete("find another")

    assert refs(ledger) == ["llm/proposer", "llm/critic", "llm/critic"]


def test_the_plain_handle_is_unchanged(tmp_path):
    """Every run before this: one caller, charges recorded against "llm"."""
    llm, _budget, ledger = metered(tmp_path)
    llm.complete("one caller")
    assert refs(ledger) == ["llm"]


def test_sessions_spend_one_budget_and_not_one_each(tmp_path):
    """The point of sharing it: more sessions is not more inference."""
    llm, budget, ledger = metered(tmp_path)
    one, two = llm.session("one"), llm.session("two")
    assert one._budget is budget and two._budget is budget and llm._budget is budget

    one.complete("x" * 400)
    two.complete("y" * 400)
    rows = ledger.of_kind(LedgerKind.LLM)
    assert [row.ref for row in rows] == ["llm/one", "llm/two"]
    # Both charges are on the one ledger, and they add up there: a session is a
    # name for spend, never a second allowance.
    assert sum(row.tokens for row in rows) == rows[0].tokens + rows[1].tokens
    assert all(row.tokens > 0 for row in rows)


def test_a_session_of_a_session_keeps_the_whole_path(tmp_path):
    """A nested orchestration reads as a path, so the ledger still says who."""
    llm, _budget, ledger = metered(tmp_path)
    llm.session("debate").session("red").complete("argue")
    assert refs(ledger) == ["llm/debate/red"]


# ------------------------------------------------------------- the name rules

@pytest.mark.parametrize("name", ["", "   ", "a/b"])
def test_a_session_is_named_and_the_name_carries_no_separator(tmp_path, name):
    """``/`` separates the path, so a name containing one makes two sessions'
    refs ambiguous."""
    llm, _budget, _ledger = metered(tmp_path)
    with pytest.raises(ValueError, match="a model session is named"):
        llm.session(name)


# ---------------------------------------------- the path that charges elsewhere

def test_a_driver_metered_session_says_so_instead_of_looking_free(tmp_path):
    """When the driver owns the request budget the tokens are charged there, so
    a name on this side would head a column with nothing under it. Recorded
    once, as the session opens."""
    ledger = Ledger(tmp_path / "ledger.jsonl")
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=10_000), ledger)
    inner = Echo()
    inner.request_budget_owner = budget
    llm = AgentContext.wrap_llm(inner, budget)

    session = llm.session("proposer")
    session.complete("propose")
    session.complete("again")

    # Nothing is charged here, so nothing would have said this session exists.
    assert refs(ledger) == []
    notes = [row for row in ledger.of_kind(LedgerKind.NOTE) if row.ref == "llm/proposer"]
    assert len(notes) == 1, "said once at the opening, not once per call"
    assert notes[0].data == {"session": "proposer", "attributed_here": False}
    assert "charged by the driver" in notes[0].note


def test_a_provider_error_names_the_session_that_hit_it(tmp_path):
    class Failing:
        def complete(self, prompt, *, system=None, max_tokens=2048):
            raise RuntimeError("status=429 rate limit")

    llm, _budget, ledger = metered(tmp_path, Failing())
    with pytest.raises(RuntimeError):
        llm.session("critic").complete("x")
    rows = ledger.of_kind(LedgerKind.PROVIDER_ERROR)
    assert [row.ref for row in rows] == ["llm/critic"]
