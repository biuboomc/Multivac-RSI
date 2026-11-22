"""Trusted deployment plugins bind services; research and task policy stay intact."""
from collections.abc import Mapping
from dataclasses import replace
import json

from multivac_rsi.driver_service import DriverServiceGuard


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
