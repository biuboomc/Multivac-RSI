"""Trusted deployment plugins bind services; research and task policy stay intact."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import is_dataclass, replace
import json
import os
from pathlib import Path
import threading
import time

from multivac_rsi.driver_service import DriverServiceGuard

#: Beside ``control/managed_driver.json``, written by a run that was served one
#: instead of holding one. A separate file on purpose: the holder's is compared
#: byte for byte by resume, and a run that holds a service must serialize
#: exactly as it did before this one existed.
SERVED_RECORD = "control/served_driver.json"
SERVED_RECORD_SCHEMA = "multivac_rsi.served_driver_record.v1"


def served_reading(service) -> dict:
    """What a running service serves, in the form an offer records it.

    One function at both ends -- the offer is built from it, and the staleness
    check in ``ChildRunService.start`` compares the live service against it --
    because built separately they drifted the first time they met: an offer is
    written without nulls (an overlay is a merge patch, where a null deletes
    the key it lands on) while ``served_model()`` carries them, so a hand-down
    with no reload anywhere read as a service that had changed.
    """
    return {key: value for key, value in dict(service.served_model()).items() if value is not None}


def shared_driver_offer(declared: Mapping, spec, service, *, holder_run_dir) -> dict:
    """What a run holding a shared service hands to each run it starts.

    Built from the *bound* spec and the *prepared* service, not from the
    configuration: the endpoint exists only after ``prepare``, and what is
    actually served is evidence rather than a declaration -- which is what lets
    the run below refuse a service that serves something else
    (:func:`multivac_rsi.self_iteration.attach_driver` compares the weight
    directories, whoever read them).

    ``bounds_options`` travels with it because the bounds describe the model
    being served -- the same model, so the same token costs -- and the run
    below meters its own requests against its own carved budget with them.
    """
    from multivac_rsi.run_config import served_driver_block
    from multivac_rsi.driver_services.contract import normalized_served_options
    transport = dict(spec.driver_transport)
    return served_driver_block(
        normalized_served_options(declared),
        endpoint={"base_url": spec.driver.base_url, "bounds_options": dict(transport.get("options") or {}),
                  # The holder's own limit on its requests to this service, so
                  # the run below is held to the same number on its side
                  # (:class:`ServedSlots`) instead of to none at all.
                  "max_concurrent_requests": getattr(service, "max_concurrent_requests", None),
                  "request_queue_wait_s": getattr(service, "request_queue_wait_s", None)},
        served=served_reading(service),
        holder={"run_dir": str(holder_run_dir)})


class ServedSlots:
    """The limit on a served run's requests in flight to the service a layer above holds.

    A run that holds its service is limited by its binding
    (``DriverServiceGuard.request``: ``max_concurrent_requests``, and the
    bounded wait that ends in a 429 with Retry-After). A served run has no
    binding -- the lease is the holder's -- and nothing else limited it: its
    Agent and every evaluated session (``session.concurrency`` each) went to the
    holder's server unbounded, beside the holder's own Agent (review of the
    served-harness-evaluation design). This is the same limit, on this run's
    side, at the holder's own number: one per served run, shared by everything
    this run sends there (``driver_transport.configured_model_client``).

    It is not a share of the holder's limit. The holder's own requests are
    limited by its binding, each served run's by its own slots, each at the
    full ``max_concurrent_requests``; so the server can see N from the holder
    plus N from every served run at once (2N with one served lower run). A
    smoke pre-registers its peak against that, and the ``served_driver_limited``
    row says it (``counts: this_run``).
    """

    def __init__(self, limit, queue_wait_s, journal=None):
        if type(limit) is not int or limit < 1:
            raise ValueError("a served run's request limit must be a positive integer")
        self.limit, self.queue_wait_s, self._journal = limit, float(queue_wait_s), journal
        self._slots = threading.Condition()
        self.in_flight = 0
        self.peak = 0

    @contextmanager
    def request(self, *, bounded=False):
        """Hold one slot for one request; ``bounded`` waits at most the queue wait, as the guard's does."""
        from multivac_rsi.driver_service import DriverServiceBusy
        with self._slots:
            deadline = time.monotonic() + self.queue_wait_s if bounded else None
            while self.in_flight >= self.limit:
                if deadline is None:
                    self._slots.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DriverServiceBusy(
                        "every slot this run may use on the service a layer above holds is taken (%d at once)"
                        " and waiting longer than %.1fs would outlast the client" % (self.limit, self.queue_wait_s),
                        retry_after_s=self.queue_wait_s)
                self._slots.wait(remaining)
            self.in_flight += 1
            peaked = self.in_flight > self.peak
            self.peak = max(self.peak, self.in_flight)
        if peaked and self._journal is not None:
            # A new high, so the peak a smoke pre-registers can be read off the
            # journal: at most ``limit`` rows a run.
            self._journal.append("served_driver_peak", in_flight=self.peak, limit=self.limit)
        try:
            yield
        finally:
            with self._slots:
                self.in_flight -= 1
                self._slots.notify_all()


def served_slots(host, driver):
    """The served run's limit when ``driver`` is the endpoint it was served, else None.

    Only from what :func:`attach_served_driver` set: a transport's shape says
    nothing about whether a run was served.
    """
    served = getattr(host, "_served_driver", None)
    managed = getattr(host, "_managed_driver_spec", None)
    if not served or managed is None or driver.normalized_base_url != managed.driver.normalized_base_url:
        return None
    return served.get("slots")


class InheritedService:
    """The service a layer above holds, as the run below it may read it.

    Only ``served_model()``, and it is the *holder's* reading relayed through
    the overlay the holder wrote. A run below cannot observe that deployment
    itself: ``register_driver_service`` requires a Host-owned deployment lease
    in **this** run's gateway, and the lease is in the holder's -- so there is
    no binding here, no service guard, and no process-identity probe. Measured
    rather than assumed: that requirement is why this class relays evidence
    instead of registering a second binding for one lease.

    What the relay is *for* is the comparison in
    :func:`multivac_rsi.self_iteration.attach_driver`: weights that are not
    this generation's are refused whoever read them, so a shared base service
    cannot stand in for weights a run below is training.
    """

    def __init__(self, served: Mapping):
        self._served = dict(served)

    def served_model(self):
        return dict(self._served)

    def close(self, host):
        """The lease belongs to the holder, so a served run never releases it."""
        host.trajectory_journal().append("served_driver_release_declined",
                                         lease_id=str(self._served.get("lease_id")))


def listed_models(body: bytes) -> list:
    """The model ids an OpenAI-compatible listing reports, or none it can read.

    Tolerant on purpose: a body this cannot parse is not evidence of anything,
    and the question it serves ("is the offered model still the one being
    served") is only answerable when the ids are actually there.
    """
    try:
        listing = json.loads(body)
        rows = listing.get("data") if isinstance(listing, Mapping) else None
        return [str(row["id"]) for row in (rows or []) if isinstance(row, Mapping) and row.get("id")]
    except (ValueError, TypeError, AttributeError):
        return []


class ServedModelMismatch(ValueError):
    """The served endpoint answers and lists models, and not the one this run was offered.

    Not an outage: a holder may not reload while a run is served
    (:func:`refuse_reload_while_serving`), so asking again finds the same
    listing. A ``ValueError`` like every refusal :func:`reach_endpoint` makes,
    so a launch still stops on it; a harness evaluation records it under its
    own failure code instead of as a service that is down.
    """


def reach_endpoint(driver, timeout_s: float = 30.0, *, expect_model: str | None = None) -> None:
    """Dial a served endpoint once, so a dead or changed one stops a launch.

    The holder proves its own service with one request before the Agent starts
    (``prepare_managed_driver`` through the service guard). A served run has no
    guard to do that -- the lease is not its own -- and would otherwise learn
    that the deployment is gone on its first turn, inside a session it has
    already been charged for. This is that one request: the Driver's own health
    path, no proxy (an endpoint inside the cluster is never reached through the
    control shell's download proxy), and no retry, because the holder has
    already waited out readiness.

    The same listing answers the one question a served run *can* ask about what
    is there. What proves the service serves this run's weights is the holder's
    reading, relayed in the offer, and a served run cannot re-measure it: no
    lease, so no binding, no service guard and no identity observer. It can
    still ask the endpoint what it says it serves. Refused only on a positive
    mismatch -- the ids are there and the offered one is not -- because a
    listing that cannot be read is not a disagreement, and this must not become
    a dependency on a listing shape no engine promised. It proves nothing about
    weight directories; it catches the endpoint having been pointed at
    something else since the offer was made.
    """
    import urllib.error
    import urllib.request
    url = driver.normalized_base_url + driver.health_path
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout_s) as answer:
            if answer.status >= 400:
                raise ValueError("status %d" % answer.status)
            body = answer.read(1 << 16)
    except Exception as error:
        # Named, and without the address: a refusal reaches a launch summary
        # and retained evidence, and the address is a site fact.
        raise ValueError("the model service held for this run by a layer above it does not answer on"
                         " its health path (%s: %s); the deployment it was offered is gone, so this"
                         " run would be charged for a session with no model"
                         % (type(error).__name__, driver.health_path)) from None
    # The listing comparison below rests on ``health_path`` being a path that
    # answers with a model listing. It is ``/models`` by default and no shipped
    # configuration overrides it, so the comparison does bite in production; a
    # site that pointed it at a path which answers something else would turn it
    # off silently, and nothing pins that coupling.
    listed = listed_models(body) if expect_model else []
    if listed and expect_model not in listed:
        raise ServedModelMismatch("the model service held for this run by a layer above it answers, but no longer"
                         " lists the model it was offered as (%s): the reading relayed with the offer is"
                         " stale, and nothing below the holder can re-measure it" % expect_model)


def attach_served_driver(host, served: Mapping, spec, *, reach=reach_endpoint):
    """Point this run's Agent Driver at the service a layer above it holds.

    The Driver keeps its own budgeted transport -- this run meters its own
    requests against its own budget, as it did when it held the service -- and
    takes the holder's endpoint and bounds. It gains no ``service_binding``,
    because binding one would mean holding the lease
    (:class:`InheritedService` says why), so ``reach`` stands in for the
    liveness a service guard would have checked.
    """
    endpoint = dict(served.get("endpoint") or {})
    evidence = dict(served.get("served") or {})
    base_url = endpoint.get("base_url")
    if not base_url or not evidence.get("lease_id") or not evidence.get("weight_dir"):
        raise ValueError("served_driver names no running service: a configuration that was checked and"
                         " never launched carries the declaration without the endpoint and the"
                         " served-model evidence")
    driver = replace(spec.driver, base_url=base_url)
    transport = {**dict(spec.driver_transport),
                 "options": dict(endpoint.get("bounds_options") or {})}
    bound_spec = replace(spec, driver=driver, driver_transport=transport)
    # The name the holder's service registered, which is the Driver's own model
    # name (the contract sets ``served_name`` from it), so a mismatch here is
    # the endpoint having moved and not the two naming one model differently.
    reach(driver, expect_model=evidence.get("served_model_name") or driver.model)
    host._managed_driver_spec = bound_spec
    # What ``evaluation_driver`` asks: this run was served, and by what. Not a
    # binding -- the lease is the holder's -- so nothing keyed by a service name.
    # Set here and nowhere else: whether a run is served is decided from this
    # evidence, never from the shape of its transport.
    from multivac_rsi.driver_service import DEFAULT_QUEUE_WAIT_S
    limit = endpoint.get("max_concurrent_requests")
    wait = endpoint.get("request_queue_wait_s")
    slots = ServedSlots(int(limit) if limit else 1, float(wait) if wait else DEFAULT_QUEUE_WAIT_S,
                        journal=host.trajectory_journal())
    host._served_driver = {"served": dict(evidence), "holder": dict(served.get("holder") or {}),
                           "slots": slots}
    host.trajectory_journal().append("served_driver_limited", lease_id=str(evidence.get("lease_id")),
                                     max_concurrent_requests=slots.limit, counts="this_run",
                                     request_queue_wait_s=slots.queue_wait_s)
    path = host.run_dir / SERVED_RECORD
    with path.open("x", encoding="utf-8") as output:
        json.dump({"schema_version": SERVED_RECORD_SCHEMA, "driver": driver.to_dict(),
                   "transport": transport, "served": evidence,
                   "holder": dict(served.get("holder") or {})}, output, indent=2)
        output.write("\n")
    return bound_spec, InheritedService(evidence)


class ManagedDriverUnavailable(RuntimeError):
    """The run's managed Driver exists but cannot be reached now: infrastructure, not configuration."""


#: Evaluated sessions are metered exactly as the Agent is, or not sent at all.
UNMETERED = ("harness evaluation on the managed Driver needs the run's metered Driver transport; "
             "evaluated sessions are never sent to the service unmetered")


def evaluation_driver(host, name, *, reach=reach_endpoint):
    """The Driver a harness evaluation's sessions call, and the transport that meters them.

    The run's managed Driver as its Agent reaches it, in one of two shapes:

    * **held** -- this run bound the service (``_driver_service_bindings[name]``)
      and its lease must still be running in this run's gateway; the transport
      names that binding, so every request passes the service guard.
    * **served** -- a layer above holds it and this run was attached to it
      (:func:`attach_served_driver`). There is no binding and no lease here, so
      liveness is the one request a served run can make (:func:`reach_endpoint`,
      the same the attach made) and the transport is the run's own budgeted
      proxy with no ``service_binding``: the sessions are charged to this run's
      budget, as its Agent's requests are. pkasmoke08-20261129c refused all of
      them, 595 times, because only the first shape was known here.

    Both harness-evaluation plugins ask this one function, so the two cannot
    drift. A configuration refusal is a ``ValueError``; a service that exists
    and does not answer is :class:`ManagedDriverUnavailable`.
    """
    from multivac_rsi.compute.lease import LeaseState
    from multivac_rsi.driver_services.contract import SERVICE_BINDING
    from multivac_rsi.driver_transport import validate_transport
    managed = getattr(host, "_managed_driver_spec", None)
    transport = dict(getattr(managed, "driver_transport", None) or {})
    binding = (getattr(host, "_driver_service_bindings", None) or {}).get(name)
    served = getattr(host, "_served_driver", None)
    if binding is not None:
        live = host.gateway._live.get(binding.lease_id)
        if live is None or live.rec.state not in {LeaseState.READY, LeaseState.RUNNING}:
            raise ManagedDriverUnavailable("managed Driver service is not running")
        if managed is None or transport.get("service_binding") != name:
            raise ValueError(UNMETERED)
    elif served is not None and name == SERVICE_BINDING and managed is not None:
        try:
            transport = validate_transport(transport)
        except ValueError:
            raise ValueError(UNMETERED) from None
        if not transport or transport.get("service_binding"):
            raise ValueError(UNMETERED)
        try:
            reach(managed.driver,
                  expect_model=served["served"].get("served_model_name") or managed.driver.model)
        except ServedModelMismatch:
            raise
        except ValueError as error:
            raise ManagedDriverUnavailable(str(error)) from None
    else:
        raise ValueError("harness evaluation requires the bound managed Driver service, or one a layer "
                         "above serves this run (" + str(name) + ")")
    if not transport.get("advertise_host"):
        raise ValueError("the managed Driver transport has no advertise_host for evaluation workers")
    return managed.driver, transport


def evaluation_driver_source(host, name) -> dict:
    """What an evaluation's receipt says served its sessions: this run's bound lease, or the holder's.

    A served run observes no process identity (it holds no lease), so it says
    which lease served it rather than leaving the field empty.
    """
    binding = (getattr(host, "_driver_service_bindings", None) or {}).get(name)
    if binding is not None:
        return {"service": name, "bound_lease": str(binding.lease_id)}
    served = getattr(host, "_served_driver", None) or {}
    evidence = served.get("served") or {}
    return {"service": name, "served_by": str(evidence.get("lease_id")),
            "served_model_name": evidence.get("served_model_name"), "weight_dir": evidence.get("weight_dir")}


def release_shared_service(host, service) -> None:
    """Release a service this run held for the runs below it, served runs first.

    Nothing it served should still be running by here, and that is an
    *ordering* rather than an invariant: a run's teardown closes the evaluation
    that owns its child-run service first, and ``ChildRunService.close`` stops
    the children and waits out a child already in its own finalization, before
    the service is released. A later change to that teardown would break the
    ordering without a word, and a run below would lose its model in the middle
    of a question -- so the release leaves a witness of the order it found: one
    row naming the served children still running, which in a healthy teardown
    is empty. A consumer that does still hold children is closed through that
    same call, because stopping a run is better than pulling the endpoint out
    from under it.

    **Nothing here may raise.** This runs inside the outermost ``finally`` of
    the controller (``run_config`` releases the service there, and those layers
    have only ``finally`` and no ``except``), so an exception would replace the
    failure the teardown is already carrying: an assertion added to protect a
    shared service would eat another fault's diagnosis. The witness is a
    record, therefore, and not a refusal -- by here there is nothing left to
    refuse, the run is ending either way. The refusal that does exist is at the
    other end, where a service is handed to a new run
    (``ChildRunService.start``).

    Both endings reach here: an operator's finish and an operator's stop leave
    the controller through the one teardown that releases the service. The card
    is freed either way -- a deployment held for nobody is the cost this whole
    fix exists to remove.
    """
    consumers = tuple(getattr(host, "shared_driver_consumers", ()))
    if consumers:
        try:
            still_running = []
            for consumer in consumers:
                children = consumer.running_served_children()
                if children:
                    still_running.extend(children)
                    consumer.close()
            host.trajectory_journal().append("shared_service_released",
                                             still_running=sorted(still_running))
        except Exception as error:
            # Named, and swallowed: see the paragraph above.
            try:
                host.trajectory_journal().append("shared_service_release_witness_failed",
                                                 error=type(error).__name__)
            except Exception:
                pass
    service.close(host)


def _active_service_inflight(host) -> int:
    gateway = getattr(host, "gateway", None)
    live_map = getattr(gateway, "_live", None)
    if not isinstance(live_map, dict):
        return 0
    total = 0
    seen = set()
    bindings = getattr(host, "_driver_service_bindings", None) or {}
    lease_ids = [b.lease_id for b in bindings.values() if getattr(b, "lease_id", None) is not None]
    shared_svc = getattr(host, "shared_driver_service", None)
    if shared_svc is not None and getattr(shared_svc, "lease", None) is not None:
        lease_ids.append(shared_svc.lease)
    for lid in lease_ids:
        if lid in seen:
            continue
        seen.add(lid)
        live = live_map.get(lid)
        if live is None:
            continue
        with live.lock:
            total += len(live.service_inflight)
    return total


def refuse_reload_while_serving(host, *, quiescent_shared: bool = False) -> None:
    """Refuse to reload a service while runs below this one are served by it.

    The twin of :func:`release_shared_service`, and the half that *can* refuse.
    A reload happens in the holder's own process, with the list of runs it
    serves in its hand, and not inside a ``finally`` -- so unlike the release
    it is both observable and refusable.

    When ``quiescent_shared=False`` (default), any running served child refuses
    the reload. When ``quiescent_shared=True``, a reload is allowed ONLY when
    ``service_inflight == 0`` on the holder and every running served child is
    explicitly verified quiescent at a round boundary (``boundary.state == "held"``
    and ``active_evaluations == 0``).
    """
    consumers = tuple(getattr(host, "shared_driver_consumers", ()))
    served: list[tuple[object, str]] = []
    for consumer in consumers:
        for child_id in consumer.running_served_children():
            served.append((consumer, child_id))
    if not served:
        return
    children = [child_id for _consumer, child_id in served]
    if not quiescent_shared:
        raise ValueError("this model service is held for %d run(s) below this one (%s) and cannot be"
                         " reloaded while they are using it: what proves it serves their own weights is"
                         " the reading relayed when it was handed to them, and a reload would leave that"
                         " reading stale with nothing below able to notice"
                         % (len(children), ", ".join(sorted(children))))
    inflight = _active_service_inflight(host)
    if inflight > 0:
        raise ValueError("shared model service is not quiescent: %d in-flight request(s) remain" % inflight)
    for consumer, child_id in served:
        try:
            status = consumer.control(child_id).call("status")
        except Exception as error:
            raise ValueError("cannot verify quiescent boundary for served child %s (%s)"
                             % (child_id, type(error).__name__)) from error
        layer = status.get("layer") if isinstance(status, Mapping) else None
        boundary = layer.get("boundary") if isinstance(layer, Mapping) else None
        if not isinstance(boundary, Mapping) or boundary.get("state") != "held":
            raise ValueError("served child %s is not quiescent at a held round boundary" % child_id)
        active = layer.get("active_evaluations") if isinstance(layer, Mapping) else None
        if type(active) is not int or active != 0:
            raise ValueError("served child %s is not quiescent: active_evaluations=%r" % (child_id, active))


def refresh_served_driver(host, offer: Mapping) -> None:
    """Update a served child run's cached reading and on-disk SERVED_RECORD after reload."""
    endpoint = dict(offer.get("endpoint") or {})
    evidence = dict(offer.get("served") or {})
    base_url = endpoint.get("base_url")
    served = getattr(host, "_served_driver", None)
    if isinstance(served, dict):
        served["served"] = dict(evidence)
        if isinstance(offer.get("holder"), Mapping):
            served["holder"] = dict(offer["holder"])
    if hasattr(host, "shared_driver"):
        host.shared_driver = dict(offer)
    managed = getattr(host, "_managed_driver_spec", None)
    if managed is not None:
        driver = getattr(managed, "driver", None)
        if driver is not None and isinstance(base_url, str) and base_url:
            if is_dataclass(driver):
                driver = replace(driver, base_url=base_url)
            else:
                driver.base_url = base_url
        transport = {**dict(getattr(managed, "driver_transport", None) or {}),
                     "options": dict(endpoint.get("bounds_options") or {})}
        if is_dataclass(managed):
            managed = replace(managed, driver=driver, driver_transport=transport)
        else:
            managed.driver = driver
            managed.driver_transport = transport
        host._managed_driver_spec = managed
    run_dir = getattr(host, "run_dir", None)
    if run_dir is not None:
        record_path = Path(run_dir) / SERVED_RECORD
        if record_path.is_file():
            try:
                existing = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
            if not isinstance(existing, dict):
                existing = {}
            driver_dict = existing.get("driver")
            if (managed is not None and getattr(managed, "driver", None) is not None
                    and callable(getattr(managed.driver, "to_dict", None))):
                driver_dict = managed.driver.to_dict()
            elif isinstance(driver_dict, dict):
                driver_dict = dict(driver_dict)
                if isinstance(base_url, str) and base_url:
                    driver_dict["base_url"] = base_url
            transport_dict = (
                dict(managed.driver_transport)
                if managed is not None and getattr(managed, "driver_transport", None) is not None
                else existing.get("transport")
            )
            holder_dict = (
                dict(offer["holder"])
                if isinstance(offer.get("holder"), Mapping)
                else (dict(served.get("holder") or {})
                      if isinstance(served, dict)
                      else dict(existing.get("holder") or {}))
            )
            updated = {
                "schema_version": existing.get("schema_version") or SERVED_RECORD_SCHEMA,
                "driver": driver_dict,
                "transport": transport_dict,
                "served": dict(evidence),
                "holder": holder_dict,
            }
            tmp_path = record_path.with_name(f"{record_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            tmp_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, record_path)
    journal_fn = getattr(host, "trajectory_journal", None)
    if callable(journal_fn):
        journal_fn().append("served_driver_refreshed",
                            lease_id=str(evidence.get("lease_id") or ""),
                            adapter_dir=evidence.get("adapter_dir"),
                            adapter_rank=evidence.get("adapter_rank"),
                            served_model_name=evidence.get("served_model_name"))


def sync_managed_driver_to_selection(host, candidate: Mapping | None, *,
                                     allow_quiescent_shared: bool = False) -> dict | None:
    """Reload a ``follows_selection`` managed Driver if ``candidate`` selects new adapter weights.

    Fails closed BEFORE stopping the server if a weight candidate is not an
    adapter (``form != "adapter"``) or if its ``base_revision`` does not match
    the service's declared ``base_revision``. After reload, refreshes
    ``host._managed_driver_spec`` and ``host.shared_driver`` atomically.
    """
    service = getattr(host, "_managed_driver_service", None) or getattr(host, "shared_driver_service", None)
    if service is None:
        return None
    if not getattr(host, "_driver_service_follows_selection", False) and not getattr(service, "follows_selection", False):
        return None
    if candidate is None:
        return None
    form = candidate.get("form")
    if form != "adapter":
        raise ValueError("driver_service.follows_selection requires an adapter candidate, got form=%r" % form)
    service_rev = getattr(service, "base_revision", None)
    candidate_rev = candidate.get("base_revision")
    if (service_rev is not None or candidate_rev is not None) and candidate_rev != service_rev:
        raise ValueError("candidate base_revision %r does not match driver_service base_revision %r"
                         % (candidate_rev, service_rev))
    from pathlib import Path
    target_sha = candidate.get("sha256")
    current_sha = (service.served_adapter_sha256()
                   if callable(getattr(service, "served_adapter_sha256", None)) else None)
    if target_sha and current_sha == target_sha:
        return {"reloaded": False, "sha256": current_sha, "attempt_id": candidate.get("attempt_id")}
    managed_spec = getattr(host, "_managed_driver_spec", None)
    if managed_spec is None:
        raise ValueError("cannot reload managed Driver without bound driver spec")
    driver = managed_spec.driver
    artifact_path = Path(str(candidate["artifact_path"]))
    reload_result = service.reload(
        host, driver, adapter_source=artifact_path,
        allow_quiescent_shared=allow_quiescent_shared,
        base_revision=candidate_rev,
    )
    bounds_options = dict(reload_result.get("bounds_options") or {})
    transport = {**dict(managed_spec.driver_transport), "options": bounds_options}
    updated_driver = replace(driver, base_url=reload_result["base_url"]) if is_dataclass(driver) else driver
    if is_dataclass(managed_spec):
        updated_spec = replace(managed_spec, driver=updated_driver, driver_transport=transport)
    else:
        managed_spec.driver = updated_driver
        managed_spec.driver_transport = transport
        updated_spec = managed_spec
    host._managed_driver_spec = updated_spec
    if getattr(host, "shared_driver", None) is not None or getattr(host, "shared_driver_service", None) is not None:
        declared = getattr(host, "_driver_service_options", None)
        if declared is None:
            declared = dict((getattr(host, "shared_driver", None) or {}).get("declared") or {})
        host.shared_driver = shared_driver_offer(declared, updated_spec, service, holder_run_dir=host.run_dir)
    new_sha = (service.served_adapter_sha256()
               if callable(getattr(service, "served_adapter_sha256", None)) else target_sha)
    return {"reloaded": True, "sha256": new_sha, "attempt_id": candidate.get("attempt_id"),
            "receipt": bounds_options.get("receipt")}


def prepare_managed_driver(host, service, spec):
    for method in ('prepare', 'close'):
        if not callable(getattr(service, method, None)):
            raise TypeError('Driver service plugin requires prepare and close')
    result = service.prepare(host, spec.driver)
    if not isinstance(result, Mapping) or set(result) != {'base_url', 'service_binding', 'bounds_options'}:
        raise ValueError('Driver service must return endpoint, registered binding and bound evidence')
    if not isinstance(result['bounds_options'], Mapping):
        raise ValueError('Driver bounds evidence must be an object')
    driver = replace(spec.driver, base_url=result['base_url'])
    transport = {**dict(spec.driver_transport), 'service_binding': result['service_binding'],
                 'service_identity': 'process', 'options': dict(result['bounds_options'])}
    bound_spec = replace(spec, driver=driver, driver_transport=transport)
    guard = DriverServiceGuard(host, result['service_binding'], driver, require_process_identity=True)
    with guard.request():
        pass
    # Host-side evaluated sessions (a harness evaluation on the run's own
    # Driver) reach the service through this same bound transport, so their
    # tokens are metered against the run budget like the Agent's own.
    host._managed_driver_spec = bound_spec
    path = host.run_dir/'control/managed_driver.json'
    with path.open('x', encoding='utf-8') as output:
        json.dump({'schema_version': 'multivac_rsi.managed_driver.v1', 'driver': driver.to_dict(),
                   'transport': transport}, output, indent=2)
        output.write('\n')
    return bound_spec
