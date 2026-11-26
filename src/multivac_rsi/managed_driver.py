"""Trusted deployment plugins bind services; research and task policy stay intact."""
from collections.abc import Mapping
from dataclasses import replace
import json

from multivac_rsi.driver_service import DriverServiceGuard

#: Beside ``control/managed_driver.json``, written by a run that was served one
#: instead of holding one. A separate file on purpose: the holder's is compared
#: byte for byte by resume, and a run that holds a service must serialize
#: exactly as it did before this one existed.
SERVED_RECORD = "control/served_driver.json"
SERVED_RECORD_SCHEMA = "multivac_rsi.served_driver_record.v1"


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
        endpoint={"base_url": spec.driver.base_url, "bounds_options": dict(transport.get("options") or {})},
        served=dict(service.served_model()),
        holder={"run_dir": str(holder_run_dir)})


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


def attach_served_driver(host, served: Mapping, spec):
    """Point this run's Agent Driver at the service a layer above it holds.

    The Driver keeps its own budgeted transport -- this run meters its own
    requests against its own budget, as it did when it held the service -- and
    takes the holder's endpoint and bounds. It gains no ``service_binding``,
    because binding one would mean holding the lease
    (:class:`InheritedService` says why).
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
    host._managed_driver_spec = bound_spec
    path = host.run_dir / SERVED_RECORD
    with path.open("x", encoding="utf-8") as output:
        json.dump({"schema_version": SERVED_RECORD_SCHEMA, "driver": driver.to_dict(),
                   "transport": transport, "served": evidence,
                   "holder": dict(served.get("holder") or {})}, output, indent=2)
        output.write("\n")
    return bound_spec, InheritedService(evidence)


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
