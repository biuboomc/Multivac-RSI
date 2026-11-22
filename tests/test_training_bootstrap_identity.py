"""A retained training plan is readable only under the bootstrap that wrote it.

``TrainingPlan.executor_sha256`` is the sha256 of ``TRAINING_BOOTSTRAP``, the
one framework-independent program every training adapter's unit runs. So any
edit to that program -- however small, and whichever adapter it was made for --
changes the digest for *every* adapter, and ``TrainingPlan.from_dict`` then
refuses every plan retained before the edit with "retained training executor
differs".

That is the designed behaviour: the digest exists so that a plan is never
replayed under a program it was not checked against. These tests are here to
name the consequence, which is operational rather than theoretical. After a
bootstrap edit, retained plans of active and terminal jobs of every adapter
stop being readable, on both research-recovery paths. A run resumed from its
own launch snapshot is unaffected, because the snapshot carries the bootstrap
of its own moment and is self-consistent.

The 2026-11-19 edit that prompted these tests split ``expand`` into ``expand``
and ``expand_env``, so that substituting a binding inside a string happens only
in environment values. ``docs/DELIVERY_STATE.md`` carries the operator's note.
"""
import hashlib

import pytest

from test_python_method_training import method_task  # noqa: F401  (fixture)

from multivac_rsi.training import TRAINING_BOOTSTRAP, TrainingPlan
from multivac_rsi.training_runtime import training_adapter_from_config


@pytest.fixture
def retained(method_task):  # noqa: F811
    """One real plan, as a retained record holds it."""
    host, model, bundle, cfg = method_task
    adapter = training_adapter_from_config(cfg)
    plan = adapter.prepare(model=model, data=host.artifacts.add_path(bundle),
                           recipe={"steps": 2}, artifacts=host.artifacts)
    return plan.to_dict()


def test_the_executor_digest_is_the_bootstrap_itself(retained):
    assert retained["executor_sha256"] == hashlib.sha256(TRAINING_BOOTSTRAP.encode()).hexdigest()


def test_a_plan_retained_under_this_bootstrap_still_reads(retained):
    """The negative tests mean nothing unless the matching digest round-trips."""
    assert TrainingPlan.from_dict(retained).executor_sha256 == retained["executor_sha256"]


def test_a_plan_retained_under_an_earlier_bootstrap_is_refused(retained):
    """What every adapter's retained plans do after the program is edited."""
    with pytest.raises(ValueError, match="retained training executor differs"):
        TrainingPlan.from_dict({**retained, "executor_sha256": "0" * 64})


@pytest.mark.parametrize("adapter", ["trl", "ms_swift", "self_lora", "pinned_program"])
def test_the_refusal_is_not_particular_to_the_adapter_the_edit_was_for(retained, adapter):
    """One program, one digest: a TRL-motivated edit invalidates ms-swift's plans too.

    This is why a bootstrap edit cannot be scoped to one adapter. There is one
    bootstrap, and giving TRL a second one would end the property that every
    adapter's unit runs the same checked program -- which is the premise that
    makes this digest mean anything.
    """
    with pytest.raises(ValueError, match="retained training executor differs"):
        TrainingPlan.from_dict({**retained, "adapter": adapter, "executor_sha256": "0" * 64})


def test_the_delivery_state_document_names_this_consequence():
    """An operator who hits the refusal has somewhere to read what happened."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs/DELIVERY_STATE.md").read_text(
        encoding="utf-8")
    assert "executor_sha256" in text
    assert "retained training executor differs" in text


def test_the_bootstrap_is_a_program_that_parses():
    """A digest taken over text that does not compile would be checked and still fail.

    The edit this test file was written for put a comment inside the bootstrap
    literal, where an escape is interpreted once more than it looks: a ``\\n``
    in that comment became a real newline and left the program with an
    unterminated string. Nothing else in the suite reads the bootstrap as code.
    """
    import ast

    ast.parse(TRAINING_BOOTSTRAP)
