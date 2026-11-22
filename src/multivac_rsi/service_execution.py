"""Configured command collection shared by training and target inference."""
from collections.abc import Mapping
from dataclasses import dataclass
import math
import time
from multivac_rsi.compute.backend import BackendError,BackendObservationError
from multivac_rsi.config_snapshot import thaw_json,freeze_json


class ServiceExecutionCancelled(BackendError):
    """The backend observed cancellation; no command result was published."""


class ServiceExecutionFailed(BackendError):
    """The original backend execution was observed infrastructure-failed."""


@dataclass(frozen=True)
class ServiceExecutionPolicy:
    mode: str = 'sync'
    poll_interval_s: float = 1.0
    ready_timeout_s: int | None = None

    def __post_init__(self):
        if not isinstance(self.mode,str) or self.mode not in {'sync','tracked'}:
            raise ValueError('service execution mode must be sync or tracked')
        if type(self.poll_interval_s) not in (int,float) or not math.isfinite(self.poll_interval_s) or self.poll_interval_s<=0:
            raise ValueError('service execution poll interval must be finite and positive')
        if self.ready_timeout_s is not None and (type(self.ready_timeout_s) is not int or self.ready_timeout_s<1):
            raise ValueError('service readiness timeout must be a positive integer')

    @classmethod
    def from_task(cls,task,role):
        if role not in {'train','infer'}:raise ValueError('service execution role must be train or infer')
        configured=task.extra.get('service_execution',{})
        if not isinstance(configured,Mapping) or set(configured)-{'train','infer'}:
            raise ValueError('service_execution contains only train and infer policies')
        policies={}
        for key,body in configured.items():
            if not isinstance(body,Mapping) or set(body)-{'mode','poll_interval_s','ready_timeout_s'}:
                raise ValueError('unknown service execution policy fields')
            policies[key]=cls(**thaw_json(freeze_json(body)))
        return policies.get(role,cls())

    def wait_ready(self,compute,lease,execution_timeout_s):
        from multivac_rsi.compute.readiness import wait_compute_ready
        return wait_compute_ready(compute,lease,
            self.ready_timeout_s if self.ready_timeout_s is not None else execution_timeout_s)

    def preflight(self,compute):
        if self.mode=='tracked':compute.require_tracked_execution()

    def validate_backend(self,backend):
        """Trusted startup negotiation before any worker or command request."""
        if self.mode=='tracked':
            caps=backend.capabilities()
            if caps.tracked_executions is not True or any(not callable(getattr(backend,name,None))
                for name in ('begin_execution','lookup_execution','observe_execution','cancel_execution')):
                raise ValueError('configured tracked execution requires backend original command identities')

    def execute(self,compute,lease,argv,timeout_s,env=None,*,request_id='service-command'):
        if self.mode=='sync':return compute.exec(lease,argv,timeout_s=timeout_s,env=env)
        self.preflight(compute)
        try:compute.begin_execution(lease,request_id,argv,timeout_s,env=env)
        except BackendObservationError:
            # Acceptance is uncertain. Query the original identity only.
            pass
        return self.collect(compute,lease,request_id)

    def collect(self,compute,lease,request_id):
        """Observe an already registered execution; never begin or exec."""
        if self.mode!='tracked':raise ValueError('original command collection requires tracked execution')
        self.preflight(compute)
        while True:
            try:observation=compute.observe_execution(lease,request_id)
            except BackendObservationError:
                time.sleep(compute.execution_poll_delay(lease,self.poll_interval_s))
                continue
            if observation.state=='completed':return observation.result
            if observation.state=='failed':raise ServiceExecutionFailed('tracked command infrastructure failed')
            if observation.state=='cancelled':raise ServiceExecutionCancelled('tracked command was cancelled')
            time.sleep(compute.execution_poll_delay(lease,self.poll_interval_s))
