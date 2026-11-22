"""Host-only binding to a sealed Compute deployment lease.

The guard pins a Compute handle and an optional deployment-observed process
identity, holding the lifecycle lock through one request/settlement. Observer
truth, endpoint authentication and physical isolation belong to deployments.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit
import re

from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import LeaseState,Requester,Role


class DriverServiceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class DriverServiceBinding:
    lease_id: object
    handle: object
    base_url: str
    model: str
    identity_observer: object = None
    process_identity: str | None = None


def _observe_identity(observer):
    try:value=observer()
    except Exception as error:
        raise DriverServiceUnavailable('driver process observation unavailable') from error
    if not isinstance(value,str) or not re.fullmatch('[a-f0-9]{64}',value):
        raise DriverServiceUnavailable('driver process identity is invalid or absent')
    return value


def register_driver_service(host,*,name,lease_id,base_url,model,identity_observer=None):
    if not isinstance(name,str) or not name.strip() or not isinstance(model,str) or not model.strip():
        raise ValueError('driver service name/model is required')
    url=urlsplit(base_url)
    if url.scheme not in {'http','https'} or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('driver service endpoint must not contain credentials or query data')
    live=host.gateway._live.get(lease_id)
    if live is None or live.rec.requester is not Requester.HOST or live.rec.spec.role is not Role.DEPLOY:
        raise ValueError('driver service requires a Host-owned deployment lease')
    with live.lock:
        if live.rec.state not in {LeaseState.READY,LeaseState.RUNNING} or live.handle is None:
            raise DriverServiceUnavailable('driver deployment is not ready')
        bindings=getattr(host,'_driver_service_bindings',None)
        if bindings is None:bindings={};host._driver_service_bindings=bindings
        if name in bindings:raise ValueError('driver service name is already bound; use a new versioned name')
        if identity_observer is not None and not callable(identity_observer):
            raise ValueError('driver identity observer must be callable')
        identity=_observe_identity(identity_observer) if identity_observer is not None else None
        binding=DriverServiceBinding(lease_id,live.handle,base_url.rstrip('/'),model,identity_observer,identity)
        bindings[name]=binding
        host.trajectory_journal().append('driver_service_bound',service=name,lease_id=str(lease_id),
            driver_model=model,process_identity=identity,initiator='configured_transport')
        return binding


class DriverServiceGuard:
    def __init__(self,host,name,driver,*,require_process_identity=False):
        binding=getattr(host,'_driver_service_bindings',{}).get(name)
        if binding is None:raise ValueError('selected driver service is not bound by task setup')
        if binding.base_url!=driver.normalized_base_url or binding.model!=driver.model:
            raise ValueError('selected driver differs from the managed service binding')
        if require_process_identity and binding.identity_observer is None:
            raise ValueError('selected driver service has no process identity observer')
        self.host=host;self.name=name;self.binding=binding

    @contextmanager
    def request(self):
        live=self.host.gateway._live.get(self.binding.lease_id)
        if live is None:raise DriverServiceUnavailable('bound driver deployment is missing')
        with live.lock:
            if (getattr(self.host,'_driver_service_bindings',{}).get(self.name)!=self.binding
                    or live.handle!=self.binding.handle or live.rec.requester is not Requester.HOST
                    or live.rec.spec.role is not Role.DEPLOY
                    or live.rec.state not in {LeaseState.READY,LeaseState.RUNNING}):
                raise DriverServiceUnavailable('bound driver deployment changed or stopped')
            try:state=self.host.backend.status(self.binding.handle)
            except Exception as error:
                raise DriverServiceUnavailable('driver deployment observation unavailable') from error
            if state is not BackendState.RUNNING:
                raise DriverServiceUnavailable('driver deployment is not running')
            if (self.binding.identity_observer is not None
                    and _observe_identity(self.binding.identity_observer)!=self.binding.process_identity):
                raise DriverServiceUnavailable('bound driver process was replaced')
            yield
