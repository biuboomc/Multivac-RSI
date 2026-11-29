"""Harness evaluation inside a run served its Driver by a layer above it.

pkasmoke08-20261129c: the upper run held one Driver and shared it
(``driver_service.shared_with_lower_layers``); its lower run was served that
endpoint (``managed_driver.attach_served_driver``) and its Agent ran on it --
but every ``generation_harness`` reference evaluation failed within a second,
595 times, with "harness evaluation requires the bound managed Driver
service". The scorer looked for a service binding, which a served run never
has: binding one means holding the lease, and the lease is the holder's.

These tests start from the real configuration (smoke_08's lower run, with the
overlay the layer applies when it starts it), the real holder offer
(``shared_driver_offer``) and the real attach, against an endpoint that
answers on a local port, and ask the scorer what its evaluated sessions call.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from multivac_rsi import managed_driver
from multivac_rsi.agent_process import AgentProcessSpec
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import LeaseState
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.driver_services.contract import SERVICE_BINDING
from multivac_rsi.run_config import RunConfig
from multivac_rsi_evals_rsibench.rsibench_gpqa_harness import GpqaHarnessScorer
from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
from multivac_rsi_evals_solvers.plan_harness_backend import (SERVED_MODEL_MISMATCH, DriverAdmissionRefused,
                                                             PlanHarnessScorer)
from test_pka_layer2_clocks import CONFIGS, _lower_as_started, site_patch

SMOKE_08 = CONFIGS / "smoke_08_pka_layer2_qwen27b_dsh.json"


class _Listing(BaseHTTPRequestHandler):
    model = ""

    def do_GET(self):  # noqa: N802 (http.server's name)
        body = json.dumps({"object": "list", "data": [{"id": self.model}]}).encode()
        self.send_response(200 if self.path.endswith("/models") else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@contextmanager
def _holder_endpoint(model):
    """A model listing on a local port: the holder's service, as far as a run below can see it."""
    handler = type("Listing", (_Listing,), {"model": model})
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d/v1" % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


class _Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


class _HolderService:
    """What the holder's prepared service reports it serves, and its own request limits."""

    def __init__(self, model, max_concurrent_requests=1, request_queue_wait_s=600.0):
        self.model = model
        self.max_concurrent_requests = max_concurrent_requests
        self.request_queue_wait_s = request_queue_wait_s

    def served_model(self):
        return {"lease_id": "lease-holder", "weight_dir": "/models/base-27b", "adapter_dir": None,
                "serve_url": "http://holder.invalid:8000/v1", "served_model_name": self.model,
                "adapter_rank": None, "adapter_serving": "native", "merged_tree_sha256": None}


def _smoke_08():
    """The upper run and its lower run as the layer starts it."""
    raw = json.loads(SMOKE_08.read_text(encoding="utf-8"))
    upper = RunConfig.load(SMOKE_08, overlay=site_patch(SMOKE_08))
    settings = thaw_json(upper.task_setup_options)["evaluation"]["options"]
    lower = _lower_as_started(raw, settings)
    assert upper.shares_driver_service
    assert lower.get("driver_service") is None and lower.get("served_driver")
    return upper, lower


def _harness_service(lower):
    """The service name the lower run's harness evaluation asks for: configured, or the plugin's own default."""
    evaluation = lower["task_setup"]["options"]["evaluation"]
    assert evaluation["plugin"] == "checked-plan-harness"
    configured = evaluation["options"].get("service")
    default = inspect.signature(PlanHarnessEvaluation.__init__).parameters["service"].default
    return configured or default


def _reviewed_receipt(tmp_path, base_url, model):
    """The bounds options a holder's deploy hands its consumers (driver_services.contract)."""
    evidence = tmp_path / "evidence.json"
    evidence.write_text('{"contract_fixture_only": true}', encoding="utf-8")
    artifact = {"path": str(evidence.resolve()), "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}
    receipt = tmp_path / "reviewed_receipt.json"
    receipt.write_text(json.dumps({"schema_version": "multivac_rsi.vllm_context_bound.v1", "base_url": base_url,
                                   "model": model, "max_model_len": 262144,
                                   "single_sequence_prompt_limit_verified": True,
                                   "completion_limit_verified": True,
                                   # The 27B Driver declares image_input; its deploy proves it.
                                   "input_modalities": ["text", "image"],
                                   "implementation": artifact, "negative_test": artifact}), encoding="utf-8")
    return {"receipt": str(receipt), "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}


def _served_lower(tmp_path, base_url):
    """The lower run's Host after the attach a served launch makes (run_config's served branch)."""
    upper, lower = _smoke_08()
    lower_spec = AgentProcessSpec.from_mapping(lower["agent"])
    upper_spec = AgentProcessSpec.from_mapping(thaw_json(upper.agent))
    holder_bound = replace(upper_spec, driver=replace(upper_spec.driver, base_url=base_url),
                           driver_transport={**dict(upper_spec.driver_transport),
                                             "service_binding": SERVICE_BINDING,
                                             "options": _reviewed_receipt(tmp_path, base_url,
                                                                          lower_spec.driver.model)})
    declared = thaw_json(upper.driver_service)["options"]
    holder = _HolderService(lower_spec.driver.model, declared.get("max_concurrent_requests", 1),
                            declared.get("request_queue_wait_s") or 600.0)
    offer = managed_driver.shared_driver_offer(declared, holder_bound, holder, holder_run_dir=tmp_path / "upper")
    (tmp_path / "control").mkdir()
    journal = _Journal()
    host = SimpleNamespace(run_dir=tmp_path, trajectory_journal=lambda: journal,
                           gateway=SimpleNamespace(_live={}), budget=SimpleNamespace())
    bound, _service = managed_driver.attach_served_driver(host, offer, lower_spec)
    return host, bound, _harness_service(lower)


def _plan_scorer(host, service):
    scorer = PlanHarnessScorer.__new__(PlanHarnessScorer)
    scorer.host, scorer.session = host, {"service": service}
    return scorer


def _gpqa_scorer(host, service):
    scorer = GpqaHarnessScorer.__new__(GpqaHarnessScorer)
    scorer.host, scorer.service = host, service
    return scorer


def test_a_served_lower_runs_harness_evaluation_on_the_served_endpoint_through_its_own_meter(tmp_path):
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, bound, service = _served_lower(tmp_path, base_url)
        assert service == SERVICE_BINDING
        assert getattr(host, "_driver_service_bindings", {}) == {}
        driver, transport = _plan_scorer(host, service)._driver_spec()
    # The holder's endpoint and bounds, the lower run's own budgeted proxy.
    assert driver.normalized_base_url == base_url
    assert driver.model == "qwen3-8-27b-driver"
    assert transport == dict(bound.driver_transport)
    assert transport["kind"] == "budgeted_proxy" and transport["bounds_plugin"]
    assert transport["advertise_host"] and "service_binding" not in transport
    assert transport["options"] == dict(bound.driver_transport["options"])


def test_gpqa_harness_evaluation_takes_the_same_served_path(tmp_path):
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, bound, service = _served_lower(tmp_path, base_url)
        driver, transport = _gpqa_scorer(host, service)._managed_transport()
    assert driver.normalized_base_url == base_url
    assert transport == dict(bound.driver_transport)


def test_both_plugins_ask_one_platform_accessor(tmp_path, monkeypatch):
    seen = []
    real = managed_driver.evaluation_driver

    def spy(host, name, **options):
        seen.append(name)
        return real(host, name, **options)

    monkeypatch.setattr(managed_driver, "evaluation_driver", spy)
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, _bound, service = _served_lower(tmp_path, base_url)
        _plan_scorer(host, service)._driver_spec()
        _gpqa_scorer(host, service)._managed_transport()
    assert seen == [service, service]


def test_a_holder_that_is_gone_fails_the_evaluation_as_unreachable(tmp_path):
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, _bound, service = _served_lower(tmp_path, base_url)
    # The endpoint is closed now: the deployment was swept after the attach.
    with pytest.raises(BackendError, match="layer above") as caught:
        _plan_scorer(host, service)._driver_spec()
    assert "requires the bound" not in str(caught.value)
    with pytest.raises(RuntimeError, match="layer above"):
        _gpqa_scorer(host, service)._managed_transport()


def test_a_holder_now_serving_another_model_fails_the_evaluation(tmp_path):
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, _bound, service = _served_lower(tmp_path, base_url)
    with _holder_endpoint("something-else") as moved:
        host._managed_driver_spec = replace(
            host._managed_driver_spec, driver=replace(host._managed_driver_spec.driver, base_url=moved))
        with pytest.raises(BackendError, match="no longer lists") as caught:
            _plan_scorer(host, service)._driver_spec()
        # Not an outage: the holder may not reload while serving, so asking again finds the same.
        assert isinstance(caught.value, DriverAdmissionRefused) and caught.value.code == SERVED_MODEL_MISMATCH


def test_a_served_transport_without_a_meter_is_still_refused(tmp_path):
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, _bound, service = _served_lower(tmp_path, base_url)
        spec = host._managed_driver_spec
        host._managed_driver_spec = replace(spec, driver_transport={
            k: v for k, v in spec.driver_transport.items() if k != "advertise_host"})
        with pytest.raises(BackendError, match="unmetered|advertise_host|budgeted_proxy"):
            _plan_scorer(host, service)._driver_spec()
        # An unmetered kind cannot even be held: the spec refuses it when built.
        with pytest.raises(ValueError, match="budgeted_proxy"):
            replace(spec, driver_transport={**dict(spec.driver_transport), "kind": "direct"})


def test_a_served_run_asked_for_another_service_name_is_refused(tmp_path):
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, _bound, _service = _served_lower(tmp_path, base_url)
        with pytest.raises(BackendError, match="requires the bound managed Driver service"):
            _plan_scorer(host, "some-other-service")._driver_spec()


def test_a_run_with_neither_binding_nor_holder_is_refused_as_before(tmp_path):
    host = SimpleNamespace(run_dir=tmp_path, gateway=SimpleNamespace(_live={}))
    with pytest.raises(BackendError, match="requires the bound managed Driver service"):
        _plan_scorer(host, SERVICE_BINDING)._driver_spec()


# -- the holder's own path, unchanged -----------------------------------------------------

def _holding(tmp_path, state):
    spec = AgentProcessSpec.from_mapping(_smoke_08()[1]["agent"])
    transport = {**dict(spec.driver_transport), "service_binding": SERVICE_BINDING}
    binding = SimpleNamespace(lease_id="lease-own", base_url="http://own.invalid/v1", model=spec.driver.model)
    return SimpleNamespace(
        run_dir=tmp_path, _driver_service_bindings={SERVICE_BINDING: binding},
        gateway=SimpleNamespace(_live={"lease-own": SimpleNamespace(rec=SimpleNamespace(state=state))}),
        _managed_driver_spec=replace(spec, driver_transport=transport))


def test_a_run_holding_its_service_evaluates_on_its_bound_transport(tmp_path):
    host = _holding(tmp_path, LeaseState.RUNNING)
    driver, transport = _plan_scorer(host, SERVICE_BINDING)._driver_spec()
    assert transport["service_binding"] == SERVICE_BINDING and driver is host._managed_driver_spec.driver


def test_a_run_whose_own_service_stopped_is_refused_as_before(tmp_path):
    host = _holding(tmp_path, LeaseState.RELEASED if hasattr(LeaseState, "RELEASED") else list(LeaseState)[-1])
    with pytest.raises(BackendError, match="managed Driver service is not running"):
        _plan_scorer(host, SERVICE_BINDING)._driver_spec()
    with pytest.raises(RuntimeError, match="managed Driver service is not running"):
        _gpqa_scorer(host, SERVICE_BINDING)._managed_transport()


# -- the reviewer's points: what decides "served", the limit, a holder that dies --------------------

def test_an_unshared_run_that_lost_its_binding_is_still_refused(tmp_path):
    """The transport's shape is the same as a served run's; the evidence is not there."""
    spec = AgentProcessSpec.from_mapping(_smoke_08()[1]["agent"])
    host = SimpleNamespace(run_dir=tmp_path, gateway=SimpleNamespace(_live={}), _managed_driver_spec=spec)
    assert spec.driver_transport["kind"] == "budgeted_proxy" and spec.driver_transport["advertise_host"]
    with pytest.raises(BackendError, match="requires the bound managed Driver service"):
        _plan_scorer(host, SERVICE_BINDING)._driver_spec()
    with pytest.raises(ValueError, match="requires the bound managed Driver service"):
        _gpqa_scorer(host, SERVICE_BINDING)._managed_transport()


def test_a_served_run_is_held_to_the_holders_own_request_limit(tmp_path):
    upper, _lower = _smoke_08()
    declared = thaw_json(upper.driver_service)["options"]
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, bound, _service = _served_lower(tmp_path, base_url)
    slots = host._served_driver["slots"]
    assert slots.limit == declared["max_concurrent_requests"] > 1
    [limited] = [fields for event, fields in host.trajectory_journal().events if event == "served_driver_limited"]
    # This run's requests only: the holder's own are limited apart, at the same number.
    assert limited["counts"] == "this_run"
    assert limited["max_concurrent_requests"] == slots.limit and limited["lease_id"] == "lease-holder"
    # Every client this run builds for the served endpoint takes a slot; another endpoint does not.
    assert managed_driver.served_slots(host, bound.driver) is slots
    elsewhere = replace(bound.driver, base_url="http://elsewhere.invalid/v1")
    assert managed_driver.served_slots(host, elsewhere) is None


def test_the_served_limit_waits_and_then_refuses_with_retry_after():
    from multivac_rsi.driver_service import DriverServiceBusy
    slots = managed_driver.ServedSlots(2, 0.2)
    with slots.request(bounded=True), slots.request(bounded=True):
        assert slots.in_flight == 2
        with pytest.raises(DriverServiceBusy) as caught:
            with slots.request(bounded=True):
                pass
        assert caught.value.retry_after_s == pytest.approx(0.2)
    assert slots.in_flight == 0 and slots.peak == 2
    released = threading.Event()

    def hold():
        with slots.request():
            released.wait(5)

    holders = [threading.Thread(target=hold) for _ in range(2)]
    for thread in holders:
        thread.start()
    while slots.in_flight < 2:
        time.sleep(0.01)
    threading.Timer(0.3, released.set).start()
    with slots.request():  # unbounded: waits for a slot, never refused
        pass
    for thread in holders:
        thread.join()


def test_the_models_client_for_the_served_endpoint_takes_a_slot(tmp_path):
    from multivac_rsi.driver_transport import configured_model_client
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, bound, _service = _served_lower(tmp_path, base_url)
        slots = host._served_driver["slots"]
        with configured_model_client(host, bound.driver, bound.driver_transport, purpose="probe") as client:
            with client._request_context():
                assert slots.in_flight == 1
        assert slots.in_flight == 0


def test_a_holder_that_dies_during_the_sessions_fails_the_evaluation_as_infrastructure(tmp_path):
    """Sessions whose Driver went away write no plan and would be scored at the penalty;
    the evaluation must fail instead, before any checker runs."""
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, _bound, service = _served_lower(tmp_path, base_url)
        scorer = _plan_scorer(host, service)
        scorer.session = {"service": service, "image_input": False}
        sessions = scorer._session_driver()
        worker_driver, _environment, _credential = sessions.__enter__()
        assert worker_driver["model"] == "qwen3-8-27b-driver"
    # The holder is gone now, with the sessions' context still open.
    with pytest.raises(BackendError, match="layer above"):
        sessions.__exit__(None, None, None)


def test_the_receipt_says_which_lease_served_the_sessions(tmp_path):
    with _holder_endpoint("qwen3-8-27b-driver") as base_url:
        host, _bound, service = _served_lower(tmp_path, base_url)
    source = managed_driver.evaluation_driver_source(host, service)
    assert source == {"service": SERVICE_BINDING, "served_by": "lease-holder",
                      "served_model_name": "qwen3-8-27b-driver", "weight_dir": "/models/base-27b"}
    held = _holding(tmp_path / "held", LeaseState.RUNNING)
    assert managed_driver.evaluation_driver_source(held, SERVICE_BINDING)["bound_lease"] == "lease-own"
