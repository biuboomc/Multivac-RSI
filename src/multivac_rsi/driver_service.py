"""Host-only binding to a sealed Compute deployment lease.

The guard pins a Compute handle and an optional deployment-observed process
identity, holding the lifecycle lock through one request/settlement. Observer
truth, endpoint authentication and physical isolation belong to deployments.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit
import re
import time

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
    #: How many requests this service answers at once. One service serves
    #: everything a run points at it -- the Agent, the Agent of a lower layer
    #: that shares it, and every evaluated session -- so this is the number
    #: they share, not a number each of them gets. It defaults to 1, which is
    #: what the lifecycle lock used to enforce for all of them together, and
    #: raising it belongs with the session deadlines: more requests at once is
    #: more throughput and a slower reply to each one.
    max_concurrent_requests: int = 1


def _observe_identity(observer):
    try:value=observer()
    except Exception as error:
        raise DriverServiceUnavailable('driver process observation unavailable') from error
    if not isinstance(value,str) or not re.fullmatch('[a-f0-9]{64}',value):
        raise DriverServiceUnavailable('driver process identity is invalid or absent')
    return value


def register_driver_service(host,*,name,lease_id,base_url,model,identity_observer=None,
                            max_concurrent_requests=1):
    if not isinstance(name,str) or not name.strip() or not isinstance(model,str) or not model.strip():
        raise ValueError('driver service name/model is required')
    if type(max_concurrent_requests) is not int or not 1<=max_concurrent_requests<=64:
        raise ValueError('driver service max_concurrent_requests must be an integer from 1 to 64')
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
        binding=DriverServiceBinding(lease_id,live.handle,base_url.rstrip('/'),model,identity_observer,identity,
            max_concurrent_requests)
        bindings[name]=binding
        host.trajectory_journal().append('driver_service_bound',service=name,lease_id=str(lease_id),
            driver_model=model,process_identity=identity,initiator='configured_transport',
            max_concurrent_requests=max_concurrent_requests)
        return binding


def rearm_driver_service(host,*,name,lease_id,base_url,model,identity_observer):
    """Re-observe the process a bound service's deployment now runs.

    A reload stops the server process on a deployment and starts another one
    there, so the identity the binding was armed with belongs to a process that
    is gone: ``_admit_remotely`` reads the live one, finds it different and
    refuses every later request with ``bound driver process was replaced`` --
    permanently, because ``process_identity`` is frozen at registration and
    ``register_driver_service`` refuses a name that is already bound. Neither
    half of that is a transient failure a caller retries past.

    So a reload re-arms the binding rather than making a second one. What it may
    change is which process the platform started. The deployment the run is
    pointed at it may not, and a call naming another lease, endpoint or served
    model is refused instead of quietly repointing every guard already built on
    this name. Which weights that process serves is not in the binding at all:
    one endpoint and one served name is what anything upstream holds, and what
    stands behind them is the receipt's business.

    The two observed fields are set in place, on the object the guards hold.
    They hold it directly (``DriverServiceGuard.__init__``) and ``_admit_here``
    passes only while the registry still maps this name to that same object, so
    handing out a replacement would refuse them all just as surely as a stale
    identity would. The record stays frozen against assignment: this function,
    under the lease's lifecycle lock, is the one way those two fields move, and
    the journal says each time that they did.
    """
    binding=(getattr(host,'_driver_service_bindings',None) or {}).get(name)
    if binding is None:raise ValueError('driver service is not bound; register it before re-arming')
    # A service bound without one has no observed process to re-arm, so a
    # reload of it is refused here rather than serving an unwatched process.
    if not callable(identity_observer):
        raise ValueError('re-arming a driver service needs a callable identity observer')
    if binding.lease_id!=lease_id or binding.base_url!=base_url.rstrip('/') or binding.model!=model:
        raise ValueError('re-arming must not move the service to another deployment, endpoint or model')
    live=host.gateway._live.get(lease_id)
    if live is None:raise DriverServiceUnavailable('bound driver deployment is missing')
    with live.lock:
        if live.rec.state not in {LeaseState.READY,LeaseState.RUNNING} or live.handle is None:
            raise DriverServiceUnavailable('driver deployment is not ready')
        if live.handle!=binding.handle:
            raise DriverServiceUnavailable('bound driver deployment changed or stopped')
        previous=binding.process_identity
        identity=_observe_identity(identity_observer)
        object.__setattr__(binding,'identity_observer',identity_observer)
        object.__setattr__(binding,'process_identity',identity)
        host.trajectory_journal().append('driver_service_rearmed',service=name,lease_id=str(lease_id),
            driver_model=model,process_identity=identity,previous_process_identity=previous,
            initiator='configured_transport')
        return binding


def bind_driver_service(host,*,name,lease_id,base_url,model,identity_observer=None,
                        max_concurrent_requests=1):
    """Point a name at the process the platform has just started on a deployment.

    One call site, whichever serving it is. A first serving finds nothing bound
    under the name and registers it. A later one -- a reload, which stopped the
    server process and started another on the deployment it already holds --
    re-arms what is there, because a name is bound once and the binding guards
    hold is the object they hold. Nothing here decides which case it is: the
    registry does, so a service that acquires a deployment again after ``close``
    gave the name up registers again, with no case of its own for that either.

    Moving a bound name to another deployment, endpoint or served model is
    refused on both paths -- registration refuses the name, re-arming refuses
    the move. What a reload may change is which process answers, and which
    weights that process serves; the second is not in the binding at all.
    """
    if ((getattr(host,'_driver_service_bindings',None) or {}).get(name)) is None:
        return register_driver_service(host,name=name,lease_id=lease_id,base_url=base_url,model=model,
            identity_observer=identity_observer,max_concurrent_requests=max_concurrent_requests)
    return rearm_driver_service(host,name=name,lease_id=lease_id,base_url=base_url,model=model,
        identity_observer=identity_observer)


class DriverServiceGuard:
    def __init__(self,host,name,driver,*,require_process_identity=False):
        binding=getattr(host,'_driver_service_bindings',{}).get(name)
        if binding is None:raise ValueError('selected driver service is not bound by task setup')
        if binding.base_url!=driver.normalized_base_url or binding.model!=driver.model:
            raise ValueError('selected driver differs from the managed service binding')
        if require_process_identity and binding.identity_observer is None:
            raise ValueError('selected driver service has no process identity observer')
        self.host=host;self.name=name;self.binding=binding

    def _admit(self,live):
        """Everything that has to be true of the deployment to send to it.

        Read under the lease's lifecycle lock, so no state transition can land
        between these and the registration that follows them. They say nothing
        about the remote process *during* a request: a container that restarts
        mid-call is what the identity check catches on the next one, which is
        how it worked when this lock was held across the whole call too.

        In two halves, because they cost different things: ``_admit_here``
        reads state the Host already holds, while ``_admit_remotely`` leaves
        the Host -- a cluster status call, and in production a command inside
        the container (bounded at 30 s) -- with the lifecycle lock still in
        hand. Nothing admits on the first half alone; the split exists so that
        a waiter woken without a free slot pays only for it.
        """
        self._admit_here(live)
        self._admit_remotely(live)

    def _admit_here(self,live):
        """The half that reads only what the Host knows: no call leaves it."""
        if (getattr(self.host,'_driver_service_bindings',{}).get(self.name)!=self.binding
                or live.handle!=self.binding.handle or live.rec.requester is not Requester.HOST
                or live.rec.spec.role is not Role.DEPLOY
                or live.rec.state not in {LeaseState.READY,LeaseState.RUNNING}):
            raise DriverServiceUnavailable('bound driver deployment changed or stopped')
        if live.service_draining:
            raise DriverServiceUnavailable('bound driver deployment is stopping')

    def _admit_remotely(self,live):
        """The half that leaves the Host: the backend's view, then the process.

        Both run with the lease's lifecycle lock held, which is why the waiting
        loop below asks for them once per slot taken and not once per wake-up.
        """
        try:state=self.host.backend.status(self.binding.handle)
        except Exception as error:
            raise DriverServiceUnavailable('driver deployment observation unavailable') from error
        if state is not BackendState.RUNNING:
            raise DriverServiceUnavailable('driver deployment is not running')
        if (self.binding.identity_observer is not None
                and _observe_identity(self.binding.identity_observer)!=self.binding.process_identity):
            raise DriverServiceUnavailable('bound driver process was replaced')

    @contextmanager
    def request(self):
        """Admit one request, hand it the service, retire it.

        The lock is held to check the deployment and to register the request,
        and again to retire it; the upstream call itself runs outside it. A
        caller that arrives at the limit waits for a slot rather than being
        refused -- at the default limit of 1 that is the queue the lock itself
        was.

        A wake-up re-checks the deployment, because a slot can free at the
        moment the service stops: the Host's own view every time, so a service
        that has stopped refuses the waiter there and then instead of leaving
        it until some in-flight request happens to retire, and the remote
        observations only once a slot has really freed -- every woken waiter
        would otherwise pay for a cluster call and a container command, under
        this lock, to find the slot already taken.
        """
        live=self.host.gateway._live.get(self.binding.lease_id)
        if live is None:raise DriverServiceUnavailable('bound driver deployment is missing')
        token=object()
        with live.lock:
            self._admit(live)
            while len(live.service_inflight)>=self.binding.max_concurrent_requests:
                live.service_slots.wait()
                self._admit_here(live)
                if len(live.service_inflight)>=self.binding.max_concurrent_requests:
                    continue
                self._admit_remotely(live)
            live.service_inflight[token]=time.monotonic()
        try:
            yield
        finally:
            with live.lock:
                live.service_inflight.pop(token,None)
                live.service_slots.notify_all()
