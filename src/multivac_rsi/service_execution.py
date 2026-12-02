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

    def _effective_ready_timeout_s(self,compute,lease,execution_timeout_s):
        """Resolve readiness timeout: explicit override wins; else max(execution_timeout_s, lease budget)."""
        if self.ready_timeout_s is not None:
            return self.ready_timeout_s
        budget_of=getattr(compute,'lease_readiness_timeout_s',None)
        if callable(budget_of):
            budget=budget_of(lease)
            if type(budget) in (int,float) and math.isfinite(budget) and budget>0:
                return max(execution_timeout_s,budget)
        return execution_timeout_s

    def wait_ready(self,compute,lease,execution_timeout_s):
        from multivac_rsi.compute.readiness import wait_compute_ready
        return wait_compute_ready(compute,lease,self._effective_ready_timeout_s(compute,lease,execution_timeout_s))

    def preflight(self,compute):
        if self.mode=='tracked':compute.require_tracked_execution()

    def validate_backend(self,backend):
        """Trusted startup negotiation before any worker or command request.

        The refusal names what is missing. An operator reading it has to know
        which of the two reasons applies -- the backend does not declare the
        capability, or it declares it and does not implement the four calls --
        because the first is usually one backend option away (e.g. an SSH-backed
        scheduler backend declares ``tracked_executions`` only when SSH
        execution is enabled) and the second is not configuration at all.
        """
        if self.mode!='tracked':return
        caps=backend.capabilities()
        missing=tuple(name for name in ('begin_execution','lookup_execution','observe_execution','cancel_execution')
                      if not callable(getattr(backend,name,None)))
        if caps.tracked_executions is not True or missing:
            raise ValueError('configured tracked execution requires backend original command identities: backend '
                +str(getattr(caps,'name','?'))+' declares tracked_executions='+repr(caps.tracked_executions)
                +(' and does not implement '+', '.join(missing) if missing else '')
                +' (the backend may require SSH execution or detached tracking to be enabled)')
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


def validate_task_service_execution(task,backend,*,run_overrides=None):
    """Refuse a configured tracked mode with the diagnosis, at startup.

    ``Host.create`` already refuses an impossible pairing as it builds, before
    anything is leased (host.py:126-133), but it says only that a configured
    service requires a tracked execution backend: not which role asked, not
    which backend answered, not what the backend lacks. It also repeats the
    check rather than asking the policy, so the two can drift.

    This is the same question asked where the operator can still act on the
    answer, and it is the policy that answers it. The eventual shape is for
    ``Host.create`` to call this too instead of keeping its own copy; that
    file belongs to another lane right now, so its copy stays as the backstop
    for callers that build a Host directly.

    The refusal says which file to edit, because by the time this reads the
    spec there is one answer in it and two files it could have come from: the
    task package, or a run configuration's
    ``task_setup.options.overrides.service_execution``. An operator who is
    told the task declares something its ``task_spec.json`` does not mention
    goes and edits the wrong file -- and the package is shared, so editing it
    changes other runs.

    ``run_overrides`` is that run configuration's block, and the answer is the
    provenance of the ``mode`` key alone, per role. The two files merge per
    role, so a run may override a role for a reason that has nothing to do
    with the mode -- a readiness window the package left at the default -- over
    a mode the package declared. Reading provenance off the block instead would
    point at the run configuration for that role, where deleting what you find
    changes nothing and the refusal repeats.
    """
    overrides=dict(run_overrides or {})
    for role in ('train','infer'):
        policy=ServiceExecutionPolicy.from_task(task,role)
        if policy.mode!='tracked':continue
        try:policy.validate_backend(backend)
        except ValueError as error:
            declared_in=("this run configuration's task_setup.options.overrides.service_execution"
                if 'mode' in dict(overrides.get(role) or {}) else 'its task package')
            raise ValueError('task '+str(getattr(task,'task_id','') or '?')+' declares service_execution.'
                +role+' mode tracked in '+declared_in+', and this run cannot carry it: '+str(error)
                +'. Refused here rather than by the first '+role+' command, which runs after the Agent has '
                'worked and the lease is paid for')\
                from None

