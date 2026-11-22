"""A configured loop operation can reach a model, on the run's own budget.

An algorithm that proposes a candidate has to call a model.  RSIHub's
``mutate`` does, FlashRSI's ``evolve`` does.  Before this, a configured loop
was handed ``evaluate``, the workspace, the ledger and the objects and **no way
to reach a model at all**, so the only operations it could carry were the ones
that read and record -- the mechanism was complete except for the handle an
algorithm needs most.

And the host had none to lend: on the configured path the Agent reaches its
model through its harness, so ``host.agent_driver`` is unset for exactly the
runs that would declare an algorithm.  That is why the loop declares its own
driver, in the same shape ``monitor_driver`` and ``judge_provider`` already use.

What is asserted is not the handle's presence.  It is that the call is charged
to the run's own budget through the same wrapping the Agent's handle gets, so
an operation cannot buy itself more inference by being an algorithm instead of
an agent.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.budget import Budget, BudgetSpec, Ledger, LedgerKind
from multivac_rsi.loop_host import NoModelConfigured, loop_services
from multivac_rsi.loop_runner import LoopRunError
from multivac_rsi.run_config import RunConfig, run_from_config
from test_loop_host import AGENT_REPORT, launch_config


class CountingDriver:
    """Answers, and counts what it was asked, without reaching a network."""

    def __init__(self, answer="improved"):
        self.answer = answer
        self.prompts = []

    def complete(self, prompt, *, system=None, max_tokens=256):
        self.prompts.append({"prompt": prompt, "system": system,
                             "max_tokens": max_tokens})
        return self.answer


def _budget(tmp_path):
    return Budget(BudgetSpec(wall_s=600, llm_tokens=100_000),
                  Ledger(tmp_path / "ledger.jsonl"))


def _host(driver, *, budget=None):
    """The smallest host shape ``loop_services`` reads, with a bound broker."""
    broker = SimpleNamespace(
        evaluation_target={"candidate_kind": "answers"},
        object_ledger=None,
        improvement_objects=(),
        workroot=Path("."),
        performed_levels=lambda: ("gate",),
        submit_attempt=lambda req, requester=None: {"accepted": True},
    )
    return SimpleNamespace(evaluation_session=lambda: broker, run_dir=Path("."),
                           agent_driver=driver, llm=None, budget=budget)


def test_the_model_handle_answers_and_passes_the_call_through(tmp_path):
    driver = CountingDriver("a candidate")
    services = loop_services(_host(driver, budget=_budget(tmp_path)))
    assert "model" in services
    assert services["model"].complete("propose a change", system="be brief",
                                      max_tokens=64) == "a candidate"
    assert driver.prompts == [{"prompt": "propose a change",
                               "system": "be brief", "max_tokens": 64}]


def test_the_call_is_charged_to_the_runs_own_ledger(tmp_path):
    """The same wrapping the Agent's handle gets, so the spend lands here."""
    budget = _budget(tmp_path)
    services = loop_services(_host(CountingDriver(), budget=budget))
    assert budget.ledger.of_kind(LedgerKind.LLM) == []
    services["model"].complete("x" * 400, max_tokens=16)
    charged = budget.ledger.of_kind(LedgerKind.LLM)
    assert len(charged) == 1, "an algorithm's model call was not metered"
    assert charged[0].tokens > 0


def test_a_declared_driver_is_built_and_used_over_the_hosts(tmp_path, monkeypatch):
    """The loop's own declaration is what its operations call."""
    monkeypatch.setenv("RSI_DRIVER_KEY", "a-test-key")
    declared = {"kind": "openai_compatible", "base_url": "http://127.0.0.1:9/v1",
                "model": "a-model", "api_key_env": "RSI_DRIVER_KEY"}
    services = loop_services(_host(CountingDriver("host driver"),
                                   budget=_budget(tmp_path)), driver=declared)
    handle = services["model"]
    assert not isinstance(handle, NoModelConfigured)
    # Built from the declaration, not borrowed from the host.
    assert handle._inner.spec.base_url == "http://127.0.0.1:9/v1"
    assert handle._inner.spec.model == "a-model"
    # And it carries the credential: a driver built without one sends no
    # Authorization header at all, which an endpoint answers 401.
    assert handle._inner.describe()["api_key_configured"] is True


def test_a_declared_driver_whose_variable_is_unset_is_refused_by_name(tmp_path, monkeypatch):
    """401 reads as a rejected key; an absent one should not look like that.

    This is what the first real configured-loop run hit. The declaration named
    RSI_DRIVER_KEY, nothing resolved it, ``_auth_headers`` returned {} and the
    endpoint answered 401 -- so the record said the key was refused when the
    request had carried none. The same key, passed explicitly, answered 200.
    """
    monkeypatch.delenv("RSI_DRIVER_KEY", raising=False)
    services = loop_services(_host(None, budget=_budget(tmp_path)), driver={
        "kind": "openai_compatible", "base_url": "http://127.0.0.1:9/v1",
        "model": "a-model", "api_key_env": "RSI_DRIVER_KEY"})
    handle = services["model"]
    assert isinstance(handle, NoModelConfigured)
    with pytest.raises(LoopRunError, match="RSI_DRIVER_KEY and that variable is unset"):
        handle.complete("anything")


def test_without_a_driver_the_handle_refuses_by_name(tmp_path):
    """Falsy and self-describing, rather than a ``None`` that fails elsewhere."""
    services = loop_services(_host(None, budget=_budget(tmp_path)))
    handle = services["model"]
    assert isinstance(handle, NoModelConfigured)
    assert not handle
    with pytest.raises(LoopRunError, match="configured no driver"):
        handle.complete("anything")


def test_without_a_budget_an_unmetered_model_is_not_handed_out(tmp_path):
    services = loop_services(_host(CountingDriver(), budget=None))
    with pytest.raises(LoopRunError, match="metered"):
        services["model"].complete("anything")


def test_an_invalid_declared_driver_is_refused_when_the_config_loads(tmp_path, monkeypatch):
    """Before the run spends anything, not at the step that calls it."""
    with pytest.raises(ValueError, match="base_url"):
        launch_config(tmp_path, monkeypatch, {
            "loop": {"schema_version": "multivac_rsi.loop_structure.v1",
                     "driver": {"kind": "openai_compatible", "model": "m"},
                     "positions": {"change": [
                         {"name": "noop", "plugin": "noop = package:ops.py:noop"}]}}})


def test_the_declared_driver_survives_the_config_round_trip(tmp_path, monkeypatch):
    declared = {"kind": "openai_compatible", "base_url": "http://127.0.0.1:9/v1",
                "model": "a-model", "api_key_env": "RSI_DRIVER_KEY"}
    config = launch_config(tmp_path, monkeypatch, {
        "loop": {"schema_version": "multivac_rsi.loop_structure.v1",
                 "driver": dict(declared),
                 "positions": {"change": [
                     {"name": "noop", "plugin": "noop = package:ops.py:noop"}]}}})
    assert config.loop_driver() == declared
    # And it is not mistaken for part of the structure.
    assert "driver" not in config.loop_structure().to_dict()
    path = Path(config.source_path)
    path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    assert RunConfig.load(path).loop_driver() == declared


MODEL_OPS = '''
def mutate(call):
    text = call["model"].complete("propose a change", max_tokens=32)
    (call["workspace"] / "cand.txt").write_text(text, encoding="utf-8")
    return {"candidate": "cand.txt", "answered": text}
'''


def test_a_declared_operation_reaches_the_model_on_the_main_path(tmp_path, monkeypatch):
    """End to end: a configured lap whose operation calls the loop's model."""
    monkeypatch.setenv("RSI_DRIVER_KEY", "a-test-key")
    config = launch_config(tmp_path, monkeypatch, {
        "loop": {"schema_version": "multivac_rsi.loop_structure.v1",
                 "driver": {"kind": "openai_compatible",
                            "base_url": "http://127.0.0.1:9/v1",
                            "model": "a-model", "api_key_env": "RSI_DRIVER_KEY"},
                 "positions": {"change": [
                     {"name": "mutate",
                      "plugin": "mutate = package:model_ops.py:mutate",
                      "outputs": ["candidate"]}]}}})
    (tmp_path / "package" / "model_ops.py").write_text(MODEL_OPS, encoding="utf-8")

    # The declared endpoint is unreachable on purpose: what is asserted is that
    # the operation got a model handle and called it, which a refusal to build
    # one would not reach at all.
    monkeypatch.setattr("multivac_rsi.agent_driver.OpenAICompatibleDriver.complete",
                        lambda self, prompt, **kw: "improved")
    report = run_from_config(config)
    assert {key: report.get(key) for key in AGENT_REPORT} == AGENT_REPORT
    rows = [json.loads(line) for line in
            (config.run_dir / "loop/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    mutated = [row for row in rows if row.get("operation") == "mutate"]
    assert mutated, "the declared operation did not run"
    # A step row records which names were produced, not their contents, so the
    # proof the model was reached is the candidate the operation wrote.
    assert mutated[0]["outputs"] == ["candidate"]
    written = [path for path in Path(config.run_dir).rglob("cand.txt")]
    assert written, "the operation produced no candidate on disk"
    assert written[0].read_text(encoding="utf-8") == "improved"
