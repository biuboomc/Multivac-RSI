"""A run served a model service by a layer above it: the configuration half.

``v02/fix-r-shared-driver-service`` landed the judgement -- which stacks *may*
share one service -- and nothing that performs it. Measured on ``bd8e43b0``
before this file existed: switching ``shared_with_lower_layers`` on for either
acceptance OSWorld configuration was refused, both times with

    the layer's lower run: a generation model is served by the managed Driver
    service

from ``self_iteration.check_driver``, which asked that a self-iterating run
hold the service *itself*. Every lower run worth sharing with is exactly that
kind of run, so the switch could not be turned on anywhere, and the two layers
went on holding one card each for one model.

This file pins the rewritten invariant -- **a holder, mine or one a layer above
declared for me** -- and the one fragment both sides of it use: the layer that
starts a run below it puts ``driver_service: None`` and a ``served_driver``
block into the overlay it already carves that run's budget in, and the check
applies the same fragment to the same document. Checking a run "as the layer
will start it" is then one object, not two code paths agreeing by inspection.
"""
import json

import pytest

from multivac_rsi.run_config import (SERVED_DRIVER_SCHEMA, RunConfig, served_driver_block,
                                     served_driver_overlay, served_from_descriptor)
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.driver_services.contract import (SERVED_MODEL_OPTIONS, normalized_served_options,
                                                   served_model_descriptor)
from test_run_config import setup_config, worker_settings
from test_shared_driver_service import SERVICE, _config, _self_iterating_service, _stack
from test_layer_over_self_iteration import _seed


def _harness_chain(room, seed):
    """Acceptance #6's lower run, reduced to what decides what it serves.

    A run that iterates on its own harness over one generation, whose
    generation has a *model* -- the base it evaluates on -- and whose driver
    service serves exactly that model (``{self_model}``, bound by the loader to
    the resolved generation). This is the shape that could not be shared.
    """
    room.mkdir(parents=True, exist_ok=True)
    path, raw = setup_config(room)
    raw["agent"] = {**raw["agent"], "transport": "compute_worker", "worker": worker_settings(),
                    "harness_profile": str(seed)}
    raw["compute"] = {"backend": "rjob", "options": {"job_prefix": "x"}}
    model = room / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    raw["self_iteration"] = {
        "subject": "harness", "generations": 1, "promotion": {"mode": "never"},
        "initial": {"model": {"path": str(model), "sha256": "0" * 64},
                    "harness": {"path": str(seed), "scope": "target_agent", "runtime": "osworld"}}}
    raw["driver_service"] = {"plugin": "managed-vllm", "options": {"model_source": "{self_model}"}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path, model


def _served_stack(tmp_path):
    """A sharing holder over that lower run: both ask for the one model."""
    seed = _seed(tmp_path / "seed")
    lower, model = _harness_chain(tmp_path / "lower", seed)
    top = _config(tmp_path / "top", lower=lower,
                  service={"plugin": "managed-vllm", "options": {"model_source": str(model)},
                           "shared_with_lower_layers": True})
    return RunConfig.load(top), lower


# ------------------------------------------------------- the invariant, rewritten

def test_a_self_iterating_run_may_be_served_by_the_layer_above_it(tmp_path):
    """The refusal measured on bd8e43b0 is gone, and the run is checked through.

    This is acceptance #6: both layers ask for the same base model, the layer
    above holds the service, and the run below -- which iterates on its own
    harness over one generation -- is served by it instead of deploying a
    second card for the same weights.
    """
    config, _lower = _served_stack(tmp_path)
    findings: dict = {}
    config._check_lower_run(findings)
    receipt = findings["layers"]
    assert receipt["lower"]["checked"] == "check_plugins"
    assert receipt["driver_service"]["lower_run"] == "served by the service held for this layer"


def test_a_generation_model_with_no_holder_anywhere_is_still_refused(tmp_path):
    """Neither its own service nor one above: the invariant that stays.

    The wording names both ways to satisfy it, because an operator who reads
    "held by this run" alone cannot tell that the other way exists.
    """
    seed = _seed(tmp_path / "seed")
    path = _self_iterating_service(tmp_path, seed, name="alone")
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["driver_service"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="held by this run"):
        RunConfig.load(path).check_plugins()


def test_being_served_is_what_satisfies_the_invariant_not_the_strip(tmp_path):
    """The block taken out and nothing put in its place is still a refusal.

    Otherwise "the layer takes the service block out" would read as a way to
    get a self-iterating run past the check, which is the opposite of what it
    is for.
    """
    seed = _seed(tmp_path / "seed")
    path = _self_iterating_service(tmp_path, seed, name="alone")
    with pytest.raises(ValueError, match="held by this run"):
        RunConfig.load(path, overlay=[{"driver_service": None}]).check_plugins()


# ------------------------------------------------------------------ the fragment

def test_the_check_models_the_run_with_the_fragment_a_launch_applies(tmp_path):
    """One fragment: the block the check puts in is the block a launch puts in."""
    config, lower = _served_stack(tmp_path)
    offer = config._service_for_lower_runs(None)
    assert offer is not None and len(offer) == 1
    block = served_driver_block(served_from_descriptor(sorted(offer)[0]))
    served = RunConfig.load(lower, overlay=served_driver_overlay(block))
    assert not served.driver_service
    assert served.served_driver["schema_version"] == SERVED_DRIVER_SCHEMA
    # What the two configurations were compared on, and nothing invented
    # beside it: a check knows no endpoint, because no service is running.
    assert "endpoint" not in served.served_driver and "served" not in served.served_driver
    assert normalized_served_options(served.served_driver["declared"]) == dict(
        zip(SERVED_MODEL_OPTIONS, sorted(offer)[0]))
    # And the document the loader hands back is the one the holder wrote. It
    # travels in an overlay, which is a merge patch, so a null in it would
    # delete its own key: the block is written without them.
    assert thaw_json(served.served_driver) == block
    assert not any(value is None for value in served.served_driver["declared"].values())
    # And the run says so about itself, at any depth, with no appeal to who
    # wrapped it: it serves nothing of its own.
    assert served.served_models() == frozenset()


def test_the_descriptor_and_the_declaration_are_inverse(tmp_path):
    """``served_from_descriptor`` is the descriptor's inverse, not a second reading."""
    options = {"model_source": "/models/base-27b", "base_revision": "r1"}
    descriptor = served_model_descriptor(options)
    assert served_model_descriptor(served_from_descriptor(descriptor)) == descriptor


def test_a_launch_adds_what_it_knows_and_the_shape_does_not_change(tmp_path):
    """The same builder, with the three things only a running service has."""
    block = served_driver_block({"model_source": "/models/base-27b"},
                                endpoint={"base_url": "http://127.0.0.1:1/v1", "service_binding": "b"},
                                served={"lease_id": "lease-1", "weight_dir": "/models/base-27b"},
                                holder={"run_dir": "/runs/top", "child_id": "l002-abc"})
    assert set(block) == {"schema_version", "declared", "endpoint", "served", "holder"}
    seed = _seed(tmp_path / "seed")
    path = _self_iterating_service(tmp_path, seed, name="lower")
    served = RunConfig.load(path, overlay=served_driver_overlay(block))
    assert served.served_driver["served"]["lease_id"] == "lease-1"
    assert served.served_driver["holder"]["child_id"] == "l002-abc"


# --------------------------------------------------------------------- refusals

def test_a_run_cannot_both_hold_a_service_and_be_served_one(tmp_path):
    """One Agent Driver has one endpoint; two services make that a race."""
    path = _config(tmp_path / "both", service=SERVICE)
    block = served_driver_block({"model_source": "/models/base-27b"})
    with pytest.raises(ValueError, match="not both"):
        RunConfig.load(path, overlay=[{"served_driver": block}])


def test_the_served_block_is_refused_without_the_schema_it_claims(tmp_path):
    path = _config(tmp_path / "x")
    with pytest.raises(ValueError, match="schema_version must be"):
        RunConfig.load(path, overlay=[{"served_driver": {"declared": {}}}])


def test_the_served_block_refuses_a_field_nobody_reads(tmp_path):
    path = _config(tmp_path / "x")
    block = {**served_driver_block({}), "reload": True}
    with pytest.raises(ValueError, match="served_driver has unknown fields: reload"):
        RunConfig.load(path, overlay=[{"served_driver": block}])


def test_the_declaration_holds_served_model_options_and_nothing_else(tmp_path):
    """It is the comparison's own vocabulary, so a key outside it is a mistake."""
    path = _config(tmp_path / "x")
    block = served_driver_block({"model_source": "/m", "gpu": 1})
    with pytest.raises(ValueError, match="served_driver.declared has unknown fields: gpu"):
        RunConfig.load(path, overlay=[{"served_driver": block}])


# ------------------------------------------- a run that shares nothing is untouched

def test_a_run_that_is_not_served_serializes_exactly_as_before(tmp_path):
    """Requirement: default off is byte-identical.

    ``to_dict()`` is what a run writes into ``control/run_config.json`` and
    what resume compares a retained run against, so the field must not appear
    in a run that nobody serves.
    """
    config = _stack(tmp_path, shared=False, lower_service=SERVICE)
    assert config.served_driver == {}
    assert "served_driver" not in config.to_dict()
    held = _stack(tmp_path / "shared", shared=True, lower_service=SERVICE)
    assert "served_driver" not in held.to_dict()
