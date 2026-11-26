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
import ast
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec
import threading

import pathlib
import re
from http.server import BaseHTTPRequestHandler, HTTPServer

from multivac_rsi import child_runs
from multivac_rsi.child_runs import (ChildControlServer, ChildRunError, ChildRunService,
                                     apply_overlays)
from multivac_rsi.managed_driver import (SERVED_RECORD, InheritedService, attach_served_driver,
                                         listed_models, reach_endpoint, refuse_reload_while_serving,
                                         release_shared_service, shared_driver_offer)

from multivac_rsi.run_config import (SERVED_DRIVER_SCHEMA, RunConfig, served_driver_block,
                                     served_driver_overlay, served_from_descriptor)
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.driver_services.contract import (SERVED_MODEL_OPTIONS, normalized_served_options,
                                                   served_model_descriptor)
from test_run_config import setup_config, worker_settings
from test_shared_driver_service import SERVICE, _config, _self_iterating_service, _stack
from test_layer_over_self_iteration import _seed
from test_child_runs import _bound_service, _harness, parent  # noqa: F401 (a pytest fixture)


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


# ------------------------------------------------ what a holder hands down

def _spec():
    """An Agent spec with its own budgeted transport, as a configured run has."""
    return AgentProcessSpec("dsh", AgentDriverSpec(kind="local_serve", base_url="http://managed-driver.invalid/v1",
                                                  model="qwen3-8-27b-driver", timeout_s=7200),
                            env={"RSI_MAX_TOKENS": "128000"},
                            driver_transport={"kind": "budgeted_proxy", "bounds_plugin": "proof",
                                              "options": {"receipt": "mine"}})


class _Service:
    """A prepared managed service, reduced to the reading that is relayed."""

    def __init__(self, weight_dir="/models/base-27b", adapter_dir=None):
        self.reading = {"lease_id": "lease-1", "weight_dir": weight_dir, "adapter_dir": adapter_dir,
                        "serve_url": "http://10.0.0.7:8000/v1", "served_model_name": "qwen3-8-27b-driver",
                        "adapter_rank": None, "adapter_serving": "native", "merged_tree_sha256": None}

    def served_model(self):
        return dict(self.reading)


class _Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


def _host(tmp_path):
    (tmp_path / "control").mkdir(exist_ok=True)
    journal = _Journal()
    return SimpleNamespace(run_dir=tmp_path, trajectory_journal=lambda: journal), journal


def test_a_holder_hands_down_what_it_prepared_and_what_is_served(tmp_path):
    """The declaration it was compared on, and the evidence only a launch has."""
    bound = _spec()
    offer = shared_driver_offer({"model_source": "/models/base-27b", "gpu": 1}, bound, _Service(),
                                holder_run_dir=tmp_path)
    # Exactly the vocabulary the two configurations were compared in, and
    # nothing written as null, because an overlay is a merge patch: the
    # service's other options say how it is deployed, not what it serves.
    assert offer["declared"] == {"model_source": "/models/base-27b", "adapter_serving": "native"}
    assert normalized_served_options(offer["declared"]) == {
        "model_source": "/models/base-27b", "adapter_source": None,
        "adapter_serving": "native", "base_revision": None}
    assert offer["endpoint"]["base_url"] == bound.driver.base_url
    # The bounds of the model being served: the same model, so the same token
    # costs, and the run below meters its own requests with them.
    assert offer["endpoint"]["bounds_options"] == {"receipt": "mine"}
    assert offer["served"]["weight_dir"] == "/models/base-27b"
    assert offer["holder"]["run_dir"] == str(tmp_path)


def test_a_served_run_keeps_its_own_meter_and_gains_no_binding(tmp_path):
    """It is served an endpoint, not a lease: no binding, no guard, own budget.

    ``register_driver_service`` requires a Host-owned deployment lease in this
    run's own gateway, and the lease is in the holder's -- so a second binding
    for one lease is not something a run below can make, and this is what it
    does instead.
    """
    host, _journal = _host(tmp_path)
    block = served_driver_block(
        {"model_source": "/models/base-27b"},
        endpoint={"base_url": "http://10.0.0.7:8000/v1", "bounds_options": {"receipt": "theirs"}},
        served=_Service().served_model(), holder={"run_dir": "/runs/top"})
    bound, service = attach_served_driver(host, block, _spec(), reach=_reach)
    assert _reached and _reached[-1][0].normalized_base_url == "http://10.0.0.7:8000/v1"
    # The name the holder's service registered, so a mismatch at the endpoint is
    # the endpoint having moved and not two configurations naming one model
    # differently.
    assert _reached[-1][1] == "qwen3-8-27b-driver"
    assert bound.driver.base_url == "http://10.0.0.7:8000/v1"
    assert bound.driver.model == "qwen3-8-27b-driver" and bound.driver.timeout_s == 7200
    assert "service_binding" not in bound.driver_transport
    assert "service_identity" not in bound.driver_transport
    # Its own transport, its own meter -- only the endpoint and the bounds of
    # the served model come from above.
    assert bound.driver_transport["kind"] == "budgeted_proxy"
    assert bound.driver_transport["options"] == {"receipt": "theirs"}
    record = json.loads((tmp_path / SERVED_RECORD).read_text(encoding="utf-8"))
    assert record["served"]["lease_id"] == "lease-1"
    assert record["holder"]["run_dir"] == "/runs/top"
    assert service.served_model()["weight_dir"] == "/models/base-27b"


def test_a_served_run_never_releases_the_holders_lease(tmp_path):
    host, journal = _host(tmp_path)
    InheritedService(_Service().served_model()).close(host)
    assert [event for event, _ in journal.events] == ["served_driver_release_declined"]
    assert journal.events[0][1]["lease_id"] == "lease-1"


def test_a_block_with_no_running_service_behind_it_is_refused(tmp_path):
    """A configuration that was checked and never launched carries no endpoint."""
    host, _journal = _host(tmp_path)
    with pytest.raises(ValueError, match="names no running service"):
        attach_served_driver(host, served_driver_block({"model_source": "/m"}), _spec(), reach=_reach)


# ------------------------------------- the comparison that must survive sharing

def _adapter_state(base="/models/base-27b", adapter="/runs/lower/adapter-002"):
    """A generation that is base plus the adapter the run is training."""
    return {"generation": {"index": 1, "id": "gen1",
                           "weights": {"form": "adapter", "base": {"path": base, "revision": "r1"},
                                       "adapter": {"path": adapter, "sha256": "a" * 64}}}}


def test_a_shared_base_service_cannot_stand_in_for_trained_weights(tmp_path, monkeypatch):
    """E-3: the refusal the rewritten invariant moves, rather than removes.

    ``check_driver`` no longer asks that a self-iterating run hold the service
    itself -- but what is served still has to be this generation's weights, and
    that is asked of the running service. A base-only service handed down from
    above is exactly the stand-in this refuses.
    """
    from multivac_rsi import self_iteration
    host, _journal = _host(tmp_path)
    with pytest.raises(ValueError, match="must serve the generation adapter"):
        self_iteration.attach_driver(host, InheritedService(_Service().served_model()), _adapter_state())


def test_a_service_from_above_that_serves_this_generation_is_recorded_as_its_own(tmp_path):
    """And when it does serve these weights, the generation records it.

    The deploy lease recorded is the holder's, which is true: that lease is
    what served this generation.
    """
    from multivac_rsi import self_iteration
    host, journal = _host(tmp_path)
    calls = []
    host.generations = SimpleNamespace(
        bind_deploy_lease=lambda gid, lease: calls.append(("lease", gid, lease)),
        set_serve_url=lambda gid, url: calls.append(("url", gid, url)),
        mark_served=lambda gid: calls.append(("served", gid)),
        attach_harness=lambda gid: calls.append(("harness", gid)))
    served = _Service(adapter_dir="/runs/lower/adapter-002").served_model()
    self_iteration.attach_driver(host, InheritedService(served), _adapter_state())
    assert ("lease", "gen1", "lease-1") in calls and ("served", "gen1") in calls
    assert [event for event, _ in journal.events] == ["self_iteration_driver_attached"]


# ----------------------------------------------------- the one hop that hands it

def test_a_child_of_a_holder_starts_with_the_service_block_taken_out(tmp_path, parent):
    """The hand-down is in the overlay that already carves the child's budget."""
    offer = shared_driver_offer({"model_source": "/models/base-27b"}, _spec(), _Service(),
                                holder_run_dir=parent.run_dir)
    parent.shared_driver = offer
    service = _bound_service(parent, tmp_path, "served")
    child = service.start(purpose="layer", harness=_harness(tmp_path / "h", "score=0.3"))
    service.wait(child, 30)
    overlays = json.loads((parent.run_dir / "children" / child / "overlay.json").read_text())
    # Its own patch, last: patches do not compose, so a null merged into the
    # platform patch would have removed nothing and left the run below holding
    # its own service.
    assert overlays[-1]["driver_service"] is None
    assert overlays[-1]["served_driver"]["served"]["lease_id"] == "lease-1"
    assert overlays[-1]["served_driver"]["declared"]["model_source"] == "/models/base-27b"
    # Beside the carve of its budget, in the one list a start applies, so a
    # start cannot apply one without the other.
    assert overlays[-2]["task_setup"]["options"]["overrides"]["budget"]
    events = [event for event in (json.loads(line) for line
                                  in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines())
              if event["event"] == "child_run_started"]
    assert [event["served_driver_lease"] for event in events] == ["lease-1"]
    # Which deployment, never where it is.
    assert not any("10.0.0.7" in json.dumps(event) for event in events)
    service.close()


def test_a_child_of_a_run_that_shares_nothing_is_started_exactly_as_before(tmp_path, parent):
    service = _bound_service(parent, tmp_path, "plain")
    child = service.start(purpose="layer", harness=_harness(tmp_path / "h2", "score=0.3"))
    service.wait(child, 30)
    overlays = json.loads((parent.run_dir / "children" / child / "overlay.json").read_text())
    assert not any("driver_service" in item or "served_driver" in item for item in overlays)
    # Not even a null in the receipt: every row of a run that shares nothing
    # stays the row it was.
    events = [event for event in (json.loads(line) for line
                                  in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines())
              if event["event"] == "child_run_started"]
    assert events and not any("served_driver_lease" in event for event in events)
    service.close()


# -------------------------------------------- the service's lifetime, not its shape

#: ``(driver, expect_model)`` the liveness dial was asked about, where a test
#: is not about the dial itself.
_reached = []


def _reach(driver, *, expect_model=None):
    _reached.append((driver, expect_model))


def _block(**over):
    block = served_driver_block(
        {"model_source": "/models/base-27b"},
        endpoint={"base_url": "http://10.0.0.7:8000/v1", "bounds_options": {}},
        served=_Service().served_model(), holder={"run_dir": "/runs/top"})
    block.update(over)
    return block


def test_a_served_run_refuses_to_start_on_an_endpoint_that_is_gone(tmp_path):
    """The deployment was swept, and this run would be charged for a session with no model."""
    host, _journal = _host(tmp_path)

    def gone(driver, *, expect_model=None):
        raise ValueError("the model service held for this run by a layer above it does not answer on"
                         " its health path (URLError: /models)")

    with pytest.raises(ValueError, match="does not answer on its health path"):
        attach_served_driver(host, _block(), _spec(), reach=gone)
    # Nothing was recorded as served, because nothing is.
    assert not (tmp_path / SERVED_RECORD).exists()
    assert not hasattr(host, "_managed_driver_spec")


def test_the_liveness_refusal_names_the_path_and_not_the_address():
    """A refusal reaches a launch summary and retained evidence; an address is a site fact."""
    driver = AgentDriverSpec(kind="local_serve", base_url="http://127.0.0.1:9/v1", model="m",
                             timeout_s=5, health_path="/models")
    with pytest.raises(ValueError) as refused:
        reach_endpoint(driver, timeout_s=2.0)
    message = str(refused.value)
    assert "health path (" in message and "/models" in message
    assert "127.0.0.1" not in message


# ------------------------------------------------------- releasing what others use

class _Consumer:
    def __init__(self, children):
        self.children, self.closed = list(children), False

    def running_served_children(self):
        return list(self.children)

    def close(self):
        self.closed = True
        self.children = []


class _Held:
    def __init__(self, order):
        self.order = order

    def close(self, host):
        self.order.append("service")


def test_a_holder_stops_the_runs_it_serves_before_it_releases_the_service(tmp_path):
    """E-5: the release leaves a witness of the order it found.

    Both endings reach the one teardown that releases the service -- an
    operator's finish and an operator's stop -- and in a healthy teardown the
    children are already stopped and waited for by then, so the row reads
    empty. A row that does not is the ordering having broken.
    """
    host, journal = _host(tmp_path)
    order = []
    consumer = _Consumer(["l002-abc"])
    host.shared_driver_consumers = [consumer]
    release_shared_service(host, _Held(order))
    assert consumer.closed and order == ["service"]
    assert journal.events[0][0] == "shared_service_released"
    assert journal.events[0][1]["still_running"] == ["l002-abc"]


def test_the_healthy_teardown_leaves_the_witness_empty(tmp_path):
    host, journal = _host(tmp_path)
    order = []
    host.shared_driver_consumers = [_Consumer([])]
    release_shared_service(host, _Held(order))
    assert order == ["service"]
    assert journal.events == [("shared_service_released", {"still_running": []})]


def test_a_run_that_never_shared_releases_exactly_as_before(tmp_path):
    """Not even a row: a run that shares nothing keeps the evidence it had."""
    host, journal = _host(tmp_path)
    order = []
    release_shared_service(host, _Held(order))
    assert order == ["service"] and journal.events == []


def test_the_witness_can_never_mask_the_failure_the_teardown_is_carrying(tmp_path):
    """It runs in the outermost finally, which has no except above it.

    Measured on this tree: ``run_config`` releases the service inside nested
    ``finally`` blocks with no ``except`` among them, so anything raised here
    would replace the exception already propagating -- an assertion added to
    protect a shared service would eat another fault's diagnosis. So the
    witness swallows its own failure, names it, and the card is still freed.
    """
    host, journal = _host(tmp_path)
    order = []

    class _Broken:
        def running_served_children(self):
            raise RuntimeError("the child record is unreadable")

    host.shared_driver_consumers = [_Broken()]
    release_shared_service(host, _Held(order))
    assert order == ["service"], "the service is released even so"
    assert journal.events == [("shared_service_release_witness_failed", {"error": "RuntimeError"})]


# ------------------------------------------- an offer that no longer serves that model

def test_an_offer_that_went_stale_is_not_handed_to_a_new_run(tmp_path, parent):
    """Sharing and reloading one service are exclusive in this batch, by refusal.

    An in-run reload (the pKa lane's #7b) moves what a service serves. A run
    started on the offer made before it would be told one model and given
    another, so the first start after a reload is refused by name until the
    offer is re-made and re-compared.
    """
    parent.shared_driver = shared_driver_offer({"model_source": "/models/base-27b"}, _spec(), _Service(),
                                               holder_run_dir=parent.run_dir)
    parent.shared_driver_service = _Service(adapter_dir="/runs/top/adapter-003")
    service = _bound_service(parent, tmp_path, "stale")
    with pytest.raises(ChildRunError, match="no longer serves what it was offered as"):
        service.start(purpose="layer", harness=_harness(tmp_path / "h3", "score=0.3"))
    service.close()


def test_a_served_child_is_recorded_where_the_release_will_look_for_it(tmp_path, parent):
    """What the start is responsible for: the record, and the consumer.

    Not the liveness at this point -- the fake child in these fixtures exits as
    soon as it starts, so the reaper may already have ended it and reading
    ``running_served_children`` here would test the scheduler. The reader has a
    test of its own below.
    """
    offer = shared_driver_offer({"model_source": "/models/base-27b"}, _spec(), _Service(),
                                holder_run_dir=parent.run_dir)
    parent.shared_driver = offer
    parent.shared_driver_service = _Service()
    service = _bound_service(parent, tmp_path, "recorded")
    child = service.start(purpose="layer", harness=_harness(tmp_path / "h4", "score=0.3"))
    assert child in service._served
    assert parent.shared_driver_consumers == [service]
    service.wait(child, 30)
    # Ended, so the release has nothing to stop.
    assert service.running_served_children() == []
    service.close()


def test_the_release_only_looks_at_served_children_that_are_still_running():
    """The reader, with the two states fixed instead of raced.

    A child this service started without a shared service is not its business
    here, and one that has ended cannot lose a model it is no longer asking.
    Read off a stand-in rather than a live service: a real one would need a
    reaper thread and processes to poll, which is the race this avoids.
    """
    reader = SimpleNamespace(
        _lock=threading.RLock(), _served={"l001-served", "l002-ended"},
        _children={"l001-served": SimpleNamespace(id="l001-served", state="running"),
                   "l002-ended": SimpleNamespace(id="l002-ended", state="ended"),
                   "l003-plain": SimpleNamespace(id="l003-plain", state="running")})
    assert ChildRunService.running_served_children(reader) == ["l001-served"]


# ------------------------------------- one formula, and both places it reads from

def test_what_the_run_below_is_served_reads_the_same_from_either_source(tmp_path):
    """E-1, the stronger half: a check has a parameter, a running run has a document.

    ``_service_for_lower_runs`` is one formula at any depth, but it is fed from
    two places -- the recursion argument a check threads down, and the
    ``served_driver`` block a started run carries. Two input sources for one
    formula is where "the same path at any depth" breaks first, so the two
    answers are compared here rather than assumed equal.
    """
    config, lower = _served_stack(tmp_path)
    offer = config._service_for_lower_runs(None)
    block = served_driver_block(served_from_descriptor(sorted(offer)[0]))
    served = RunConfig.load(lower, overlay=served_driver_overlay(block))
    # The document, with no argument at all: what this run passes on to the run
    # below it once it is the one running.
    from_document = served._service_for_lower_runs(None)
    # The recursion, as the check threads it down one hop.
    from_recursion = served._service_for_lower_runs(offer)
    assert from_document == from_recursion == offer


# --------------------------------------------------- the holder's process going away

def test_a_served_run_ends_when_the_run_holding_its_service_is_gone(tmp_path, monkeypatch):
    """E-6: load-bearing in a way it was not before this fix.

    A run that holds its own service loses only its parent's observation when
    that parent dies; a run served from above loses the model it is using. The
    watch that ends it already existed -- this pins it, because sharing is what
    makes it the difference between a stopped run and a run asking a dead
    endpoint questions.
    """
    killed = []
    journal = _Journal()
    monkeypatch.setattr(child_runs.os, "getppid", lambda: 999_999)
    monkeypatch.setattr(child_runs.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    host = SimpleNamespace(run_dir=tmp_path, trajectory_journal=lambda: journal,
                           gateway=SimpleNamespace(parent_ssh=False))
    server = ChildControlServer(host, {"child_id": "l002-abc", "purpose": "layer",
                                       "socket": str(tmp_path / "control.sock"), "parent_pid": 4242,
                                       "ssh": False}, workdir="/workspace", poll_s=0.01)
    server._watch_parent()
    assert [event for event, _ in journal.events] == ["child_parent_lost"]
    assert killed and killed[0][0] == child_runs.os.getpid()


# ------------------------------- the one thing a served run can check for itself

class _Listing(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler's own spelling
        body = self.server.body
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _endpoint(body: bytes):
    """A local endpoint that answers the Driver's health path with ``body``."""
    server = HTTPServer(("127.0.0.1", 0), _Listing)
    server.body = body
    threading.Thread(target=server.serve_forever, daemon=True).start()
    driver = AgentDriverSpec(kind="local_serve", model="qwen3-8-27b-driver", timeout_s=5,
                             base_url="http://127.0.0.1:%d/v1" % server.server_address[1])
    return server, driver


def test_an_endpoint_that_no_longer_lists_the_offered_model_stops_the_launch(tmp_path):
    """The staleness a served run has no other way to see.

    It holds no lease, so it has no binding, no service guard and no identity
    observer: the proof that these are its generation's weights is the holder's
    reading, relayed. This does not re-measure that -- it asks the endpoint what
    it says it serves, which is enough to catch the endpoint having been pointed
    somewhere else since the offer was made.
    """
    server, driver = _endpoint(json.dumps({"data": [{"id": "some-other-model"}]}).encode())
    try:
        with pytest.raises(ValueError, match="no longer lists the model it was offered as"):
            reach_endpoint(driver, timeout_s=5.0, expect_model="qwen3-8-27b-driver")
        # And the offered model being there is not a refusal.
        server.body = json.dumps({"data": [{"id": "qwen3-8-27b-driver"}]}).encode()
        reach_endpoint(driver, timeout_s=5.0, expect_model="qwen3-8-27b-driver")
    finally:
        server.shutdown()


def test_a_listing_it_cannot_read_is_not_a_disagreement(tmp_path):
    """The endpoint answered; a body we cannot parse is not evidence of anything.

    Refusing on it would make this a dependency on a listing shape no engine
    promised.
    """
    server, driver = _endpoint(b"not json at all")
    try:
        reach_endpoint(driver, timeout_s=5.0, expect_model="qwen3-8-27b-driver")
    finally:
        server.shutdown()


@pytest.mark.parametrize("body, ids", [
    (b'{"data": [{"id": "a"}, {"id": "b"}]}', ["a", "b"]),
    (b'{"data": []}', []),
    (b'{"object": "list"}', []),
    (b'[]', []),
    (b'', []),
    (b'{"data": [{"name": "a"}]}', []),
])
def test_listed_models_reads_ids_and_nothing_else(body, ids):
    assert listed_models(body) == ids


# ----------------------------------- the reload this whole arrangement depends on

def test_a_holder_refuses_to_reload_while_a_run_below_is_using_the_service(tmp_path):
    """The half that can refuse: in the holder's process, children in hand.

    Unlike the release, this is not inside a ``finally`` and there is something
    to refuse -- the service is still needed by a run that cannot notice it
    changing underneath.
    """
    host, _journal = _host(tmp_path)
    host.shared_driver_consumers = [_Consumer(["l002-abc"])]
    with pytest.raises(ValueError, match="cannot be reloaded while they are using it") as refused:
        refuse_reload_while_serving(host)
    # Which runs, by id, so an operator reading the refusal knows what is waiting.
    assert "l002-abc" in str(refused.value)
    # Nothing being served, nothing to refuse.
    host.shared_driver_consumers = [_Consumer([])]
    refuse_reload_while_serving(host)
    del host.shared_driver_consumers
    refuse_reload_while_serving(host)


#: What makes a function a reload of a *model service* rather than of whatever
#: else a program reloads. Measured: the package holds one other ``def reload``
#: -- ``runs.py``, a console re-reading its own facts -- and none of these words
#: appears in it.
SERVICE_WORDS = ("stop_model_service", "launch_model_service", "serve_pid_path",
                 "prepare_managed_driver", "served_model", "driver_service")


def _candidate_modules(root):
    """The modules that can hold a site, parsed once each.

    A file whose text has neither ``def reload`` nor ``stop_model_service(``
    cannot hold either kind of site, so it is never parsed: without this the
    guard walked every module in the package and took a minute by itself, which
    is how a merge-time check becomes one somebody turns off.
    """
    for path in sorted(root.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):  # pragma: no cover
            continue
        if "def reload" not in text and "stop_model_service(" not in text:
            continue
        try:
            yield path, text, ast.parse(text)
        except (SyntaxError, ValueError):  # pragma: no cover
            continue


def _reload_sites(root):
    """Every function in the package that reloads a model service, however named.

    Three ways in. The first is the original scope; the other two exist because
    a substring over a whole file is only as narrow as the text it reads, which
    is the same lesson the process-number guard already carries:

    * named ``reload``/``reload_*`` inside ``driver_services/`` or
      ``managed_driver.py``;
    * named ``reload``/``reload_*`` anywhere in the package, when its own body
      names a model service. ``runs.py`` has a ``reload`` that names none, and
      a guard that fires on it would be turned off rather than fixed;
    * calling ``stop_model_service(`` anywhere but at its own definition. A
      reload need not be called one. ``Host.stop_model_service`` arrived with
      the note that its caller "lands with the per-layer reload change", so the
      most likely shape is orchestration that stops the server and prepares one
      again -- named anything, sitting anywhere.

    Not a proof of absence. Every way in reads text, so a reload bound through
    a variable (``reload = _do_reload``) has no ``FunctionDef`` to find, a call
    written ``host.stop_model_service (lease)`` does not match the third, and
    ``getattr(host, "stop_model_service")(...)`` matches nothing at all. This
    makes the shapes that have actually been written red; it does not make
    every possible one red.

    One false positive, in the safe direction: ``get_source_segment`` includes
    the ``def`` line, so any function whose *name* ends in
    ``stop_model_service`` -- a private wrapper, say -- matches the third way
    in. That is why ``host.py``'s own definition is excluded by name, and the
    rest is left as it is on purpose: a wrapper around that call should ask the
    same question the caller would. It is not a bug to be fixed away.
    """
    for path, text, tree in _candidate_modules(root):
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            named = node.name == "reload" or node.name.startswith("reload_")
            if not named and "stop_model_service(" not in text:
                continue
            body = ast.get_source_segment(text, node) or ""
            inside = path.name == "managed_driver.py" or path.parent.name == "driver_services"
            stops = "stop_model_service(" in body and not (
                path.name == "host.py" and node.name == "stop_model_service")
            if (named and (inside or any(word in body for word in SERVICE_WORDS))) or stops:
                yield path, node, body


def _calls(node, name: str) -> bool:
    """Does this function *call* that name -- not import it, not mention it.

    A function's own body is the narrowest text available, and even that is too
    wide for a substring: ``refuse_reload_while_serving`` is defined in one of
    the files being read, so its own definition, or a bare import of it,
    satisfies a substring test while changing nothing about what runs.
    """
    for inner in ast.walk(node):
        if not isinstance(inner, ast.Call):
            continue
        func = inner.func
        if isinstance(func, ast.Name) and func.id == name:
            return True
        if isinstance(func, ast.Attribute) and func.attr == name:
            return True
    return False


def test_a_reload_cannot_land_without_asking_whether_the_service_is_shared():
    """The dependency, enforced at merge time rather than remembered.

    No model service has a reload today -- measured, and pinned here, because
    the whole relay rests on it: the offer carries one reading of what the
    service serves, and a reload moves that without anything below being able
    to see it. The day a reload lands, this says what it has to call.

    Checked against the real thing rather than only against mutations: the
    reload on the pKa lane (``815715b1``, not merged) defines
    ``ManagedModelService.reload`` in ``driver_services/contract.py`` and calls
    ``host.stop_model_service`` from it, so both the first and the third way in
    reach it.
    """
    import multivac_rsi
    root = pathlib.Path(multivac_rsi.__file__).parent
    sites = list(_reload_sites(root))
    for path, node, _body in sites:
        assert _calls(node, "refuse_reload_while_serving"), (
            "%s:%s reloads a model service and does not ask whether that service is held for runs"
            " below this one; a reload leaves the reading relayed to them stale and they cannot"
            " see it" % (path.name, node.name))
    if not sites:
        # The premise, and the exclusion that keeps the predicate usable: the
        # one other ``def reload`` in the package is a console's, and if a real
        # one ever takes that shape the exclusion must be found by this line
        # rather than by a run.
        named = {"%s:%s" % (path.name, node.name)
                 for path, _text, tree in _candidate_modules(root)
                 for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and (node.name == "reload" or node.name.startswith("reload_"))}
        assert named == {"runs.py:reload"}, named


# ------------------------------- the document the child's controller will parse

def test_the_child_parses_a_configuration_with_no_service_of_its_own(tmp_path, parent):
    """Pinned on the result, not on the shape of the overlay list.

    The trap this closes is silent: ``merge_overlay`` is RFC 7396, so a null in
    a patch removes a key from the *configuration* it is applied to -- merged
    into another patch it deletes a key that patch does not have, and the run
    below would start its own service, take a second card, and nothing would
    say why. So this applies the overlays the start actually wrote, in order, to
    the source document, and reads the result.
    """
    offer = shared_driver_offer({"model_source": "/models/base-27b"}, _spec(), _Service(),
                                holder_run_dir=parent.run_dir)
    parent.shared_driver = offer
    service = _bound_service(parent, tmp_path, "parsed")
    child = service.start(purpose="layer", harness=_harness(tmp_path / "h5", "score=0.3"))
    service.wait(child, 30)
    overlays = json.loads((parent.run_dir / "children" / child / "overlay.json").read_text())
    source = json.loads(pathlib.Path(service.source_path).read_text(encoding="utf-8"))
    document = apply_overlays(source, overlays)
    assert "driver_service" not in document
    assert document["served_driver"]["served"]["lease_id"] == "lease-1"
    service.close()


# ------------------------------------------------ the cards the stack really takes

def _deploy_leases(config):
    """The deployment leases this configuration's own check counts for itself."""
    return [lease for lease in config._session_leases({}) if lease[2] == "deploy"]


def test_the_one_card_is_counted_once_over_the_whole_stack(tmp_path):
    """E-8: not twice, and not nobody -- the three readings together.

    The run that holds the deployment counts its card where the service is
    configured; the run served by it counts none, because it takes none; and
    the same configuration launched alone counts its own again. Both halves
    matter: if both layers counted it the sum would be two and a stack that
    fits would be refused, and if neither did the sum would be zero and a card
    really held would be invisible to every budget check. The sum is one, which
    with the per-round target service the lower run's evaluation deploys is the
    two cards the smoke is allowed.

    No code of its own: a deployment lease is appended only under
    ``if self.driver_service`` (run_config._session_leases), so a run whose
    block was taken out stops counting it by itself. This is the guard that
    says so, since nothing else would notice if that stopped being true.
    """
    config, lower = _served_stack(tmp_path)
    assert len(_deploy_leases(config)) == 1
    alone = RunConfig.load(lower)
    assert len(_deploy_leases(alone)) == 1, "launched alone it holds its own service"
    offer = served_driver_block(served_from_descriptor(sorted(config._service_for_lower_runs(None))[0]))
    served = RunConfig.load(lower, overlay=served_driver_overlay(offer))
    assert _deploy_leases(served) == []
    # The Agent's own worker lease is untouched: it is not the service.
    assert any(lease[2] != "deploy" for lease in served._session_leases({}))


def _served(tmp_path):
    """Acceptance #6's lower run as the layer above will start it."""
    config, lower = _served_stack(tmp_path)
    offer = served_driver_block(served_from_descriptor(sorted(config._service_for_lower_runs(None))[0]))
    return RunConfig.load(lower, overlay=served_driver_overlay(offer))


def test_the_readiness_receipt_says_why_a_served_run_checked_no_service_paths(tmp_path):
    """A reason that reads like "nothing here" is how a gap comes to look like a pass.

    All three reasons together, because they are not interchangeable: no test
    in the tree read this item at all before, and "this run configures no
    managed Driver" is true of a served run while being the wrong true thing to
    say about it.
    """
    served = _served(tmp_path)
    item = served._service_paths_not_checked(False)
    assert item["checked"] is False
    assert "held for it by a layer above it" in item["reason"]
    # The run that holds one: its paths are checked, so there is no reason to give.
    holder, _lower = _served_stack(tmp_path / "again")
    assert holder._service_paths_not_checked(False) is None
    assert holder._service_paths_not_checked(True)["reason"].startswith("an agentless run")
    # And a run with no service either way.
    plain = RunConfig.load(_config(tmp_path / "plain"))
    assert plain._service_paths_not_checked(False)["reason"] == "this run configures no managed Driver"


def test_a_served_run_is_never_asked_for_paths_it_does_not_configure(tmp_path):
    """The wiring: a readiness pass asks that question and skips the check.

    Tolerant of the pass refusing for its own reasons -- it collects every
    refusal and raises them joined -- because what this is about is that none
    of them is about a service this run does not configure.
    """
    from multivac_rsi.launch_readiness import LaunchRefusal
    from multivac_rsi.task_package import load_task_package
    served = _served(tmp_path)
    try:
        findings = served.launch_readiness(load_task_package(served.package), {}, setup=None, environ={})
    except LaunchRefusal as refused:
        assert "driver_service.options" not in refused.public_message, refused.public_message
    else:
        item = findings["driver_service_paths"]
        assert item["checked"] is False and "held for it by a layer above it" in item["reason"]
