"""Optional execution identity contract, independent of scheduler and ML library."""
from dataclasses import dataclass
from collections.abc import Mapping
import hashlib
import json
import math
import re
import threading
from functools import wraps
from typing import Protocol
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.compute.backend import BackendObservationError,BackendError
from multivac_rsi import legacy_identifiers


def _locked(method):
    @wraps(method)
    def call(self,*args,**kwargs):
        with self._lock:return method(self,*args,**kwargs)
    return call


@dataclass(frozen=True)
class ExecutionRequest:
    request_id: str
    argv: tuple[str,...]
    env: Mapping[str,str]
    timeout_s: int

    def __post_init__(self):
        if not isinstance(self.request_id,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',self.request_id):
            raise ValueError('execution request identity is invalid')
        if isinstance(self.argv,str) or not self.argv or any(not isinstance(value,str) or '\0' in value for value in self.argv):
            raise ValueError('execution requires an argv sequence')
        if not isinstance(self.env,Mapping) or any(not isinstance(key,str) or not isinstance(value,str) for key,value in self.env.items()):
            raise ValueError('execution environment must map strings')
        if type(self.timeout_s) is not int or self.timeout_s<1:raise ValueError('execution timeout must be positive')
        object.__setattr__(self,'argv',tuple(self.argv));object.__setattr__(self,'env',freeze_json(self.env))

    @property
    def sha256(self):
        body={'request_id':self.request_id,'argv':list(self.argv),'env':thaw_json(self.env),'timeout_s':self.timeout_s}
        return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ExecutionHandle:
    id: str
    request_sha256: str

    def __post_init__(self):
        if not isinstance(self.id,str) or not self.id:raise ValueError('backend execution identity is required')
        if not isinstance(self.request_sha256,str) or not re.fullmatch('[a-f0-9]{64}',self.request_sha256):
            raise ValueError('execution request digest is required')


@dataclass(frozen=True)
class ExecutionObservation:
    handle: ExecutionHandle
    state: str
    result: ExecResult | None = None

    def __post_init__(self):
        if not isinstance(self.handle,ExecutionHandle) or self.state not in {'pending','running','completed','failed','cancelled'}:
            raise ValueError('execution observation identity or state is invalid')
        if self.state=='completed':
            if (not isinstance(self.result,ExecResult) or type(self.result.exit_code) is not int
                or type(self.result.timed_out) is not bool or not isinstance(self.result.stdout,str) or not isinstance(self.result.stderr,str)
                or type(self.result.duration_s) not in (int,float) or not math.isfinite(self.result.duration_s) or self.result.duration_s<0):
                raise ValueError('completed execution requires a measured command result')
        elif self.result is not None:raise ValueError('unfinished or infrastructure-failed execution cannot publish a command result')

    @property
    def terminal(self):return self.state in {'completed','failed','cancelled'}


class ExecutionTrackingBackend(Protocol):
    """Optional capability. Methods operate only on the given original resource.

    begin must atomically bind request_id to one command and be idempotent.
    lookup/observe never start commands; failed queries raise observation errors.
    Terminal observations/results are immutable until resource release.
    cancel returns observed state, not an invented cancellation acknowledgment.
    Credentials and environment persistence remain backend-private.
    """
    def begin_execution(self,resource,request:ExecutionRequest) -> ExecutionHandle: ...
    def lookup_execution(self,resource,request_id:str) -> ExecutionHandle | None: ...
    def observe_execution(self,resource,handle:ExecutionHandle) -> ExecutionObservation: ...
    def cancel_execution(self,resource,handle:ExecutionHandle) -> ExecutionObservation: ...


class TrackedExecutions:
    """Keep one backend identity per request; uncertain start only performs lookup."""
    def __init__(self,backend,resource):
        if backend.capabilities().tracked_executions is not True:raise ValueError('backend does not declare tracked executions')
        if any(not callable(getattr(backend,name,None)) for name in ('begin_execution','lookup_execution','observe_execution','cancel_execution')):
            raise TypeError('tracked execution capability contract is incomplete')
        self.backend,self.resource=backend,resource;self._requests={};self._lock=threading.RLock()

    @_locked
    def prepare(self,request):
        """Bind intent without dispatch, so a caller can durably publish it."""
        if not isinstance(request,ExecutionRequest):raise TypeError('execution requires a typed request')
        entry=self._requests.get(request.request_id)
        if entry is not None and entry['request_sha256']!=request.sha256:
            raise ValueError('execution identity already binds different inputs')
        if entry is None:
            self._requests[request.request_id]={'request':request,'request_sha256':request.sha256,'handle':None,'prepared':True}

    @_locked
    def begin(self,request):
        if not isinstance(request,ExecutionRequest):raise TypeError('execution requires a typed request')
        entry=self._requests.get(request.request_id)
        if entry is not None:
            if entry['request_sha256']!=request.sha256:raise ValueError('execution identity already binds different inputs')
            if entry['handle'] is not None:return entry['handle']
            if entry.pop('prepared',False):handle=self.backend.begin_execution(self.resource,request)
            else:
                handle=self.backend.lookup_execution(self.resource,request.request_id)
                if handle is None:raise BackendObservationError('execution start remains unresolved; same request retained')
        else:
            entry={'request':request,'request_sha256':request.sha256,'handle':None};self._requests[request.request_id]=entry
            handle=self.backend.begin_execution(self.resource,request)
        if not isinstance(handle,ExecutionHandle) or handle.request_sha256!=request.sha256:
            raise BackendError('backend execution binding differs')
        entry['handle']=handle
        return handle

    def _handle(self,request_id,entry):
        if entry['handle'] is not None:return entry['handle']
        handle=self.backend.lookup_execution(self.resource,request_id)
        if handle is None:raise BackendObservationError('execution start remains unresolved; same request retained')
        if not isinstance(handle,ExecutionHandle) or handle.request_sha256!=entry['request_sha256']:
            raise BackendObservationError('retained execution binding differs')
        entry['handle']=handle
        return handle

    @_locked
    def observe(self,request_id):
        entry=self._requests.get(request_id)
        if entry is None:raise ValueError('execution identity is not registered')
        handle=self._handle(request_id,entry)
        observation=self.backend.observe_execution(self.resource,handle)
        if not isinstance(observation,ExecutionObservation) or observation.handle!=handle:
            raise BackendObservationError('execution observation does not bind the original handle')
        previous=entry.get('observation')
        if previous is not None and previous.terminal and observation!=previous:
            raise BackendObservationError('terminal execution observation changed')
        entry['observation']=observation
        return observation

    @_locked
    def cancel(self,request_id):
        entry=self._requests.get(request_id)
        if entry is None:raise ValueError('execution identity is not registered')
        previous=entry.get('observation')
        if previous is not None and previous.terminal:return previous
        handle=self._handle(request_id,entry)
        observation=self.backend.cancel_execution(self.resource,handle)
        if not isinstance(observation,ExecutionObservation) or observation.handle!=handle:
            raise BackendObservationError('execution cancellation does not bind the original handle')
        entry['observation']=observation
        return observation

    @_locked
    def request_ids(self):
        """Immutable public inventory of retained execution identities."""
        return frozenset(self._requests)

    @_locked
    def checkpoint(self):
        return {'schema_version':'multivac_rsi.tracked_executions.v1','backend':self.backend.capabilities().name,
            'resource':str(self.resource),'executions':[{ 'request_id':identifier,'request_sha256':entry['request_sha256'],
                'handle':None if entry['handle'] is None else {'id':entry['handle'].id,'request_sha256':entry['handle'].request_sha256}}
                for identifier,entry in self._requests.items()]}

    @classmethod
    def restore(cls,backend,resource,snapshot):
        tracker=cls(backend,resource)
        if (not isinstance(snapshot,dict) or set(snapshot)!={'schema_version','backend','resource','executions'}
            or legacy_identifiers.current(snapshot['schema_version'])!='multivac_rsi.tracked_executions.v1' or snapshot['backend']!=backend.capabilities().name
            or snapshot['resource']!=str(resource) or not isinstance(snapshot['executions'],list)):
            raise ValueError('execution checkpoint resource or backend differs')
        for record in snapshot['executions']:
            if not isinstance(record,dict) or set(record)!={'request_id','request_sha256','handle'}:
                raise ValueError('execution checkpoint fields differ')
            identifier=record['request_id'];sha=record['request_sha256']
            if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',identifier) or identifier in tracker._requests:
                raise ValueError('execution checkpoint identity differs')
            if not isinstance(sha,str) or not re.fullmatch('[a-f0-9]{64}',sha):raise ValueError('execution checkpoint digest differs')
            handle=ExecutionHandle(**record['handle']) if record['handle'] is not None else None
            if handle is not None and handle.request_sha256!=sha:raise ValueError('execution checkpoint binding differs')
            tracker._requests[identifier]={'request':None,'request_sha256':sha,'handle':handle}
        return tracker
