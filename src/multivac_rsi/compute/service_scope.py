"""Host-issued service access; public owner metadata is not a capability."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,asdict
from copy import copy
import re
from collections.abc import Mapping
from multivac_rsi.compute.lease import Role,Requester,LeaseRejected,LeaseState


CURRENT_SERVICE_ACCESS=ContextVar('multivac_rsi_service_access',default=None)


def configured_service_roles(task):
    result={'train':(Role.TRAIN,),'infer':(Role.INFER,),'env':(Role.ENV,)}
    configured=task.extra.get('service_scopes',{})
    if not isinstance(configured,Mapping):raise ValueError('service_scopes must be an object')
    for name,body in configured.items():
        if not isinstance(name,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',name):raise ValueError('service scope name differs')
        if not isinstance(body,Mapping) or set(body)!={'roles'} or not isinstance(body['roles'],(list,tuple)) or not body['roles']:
            raise ValueError('service scope declares a nonempty role list')
        roles=tuple(Role(role) for role in body['roles'])
        if len(set(roles))!=len(roles) or not set(roles)<=set(task.agent_requestable):
            raise ValueError('service scope roles must be distinct and Agent-requestable')
        result[name]=roles
    return result


def configured_service_only_roles(task,services):
    """Roles whose Agent admissions must pass through a Host-issued service."""
    raw=task.extra.get('service_only_roles',[])
    if not isinstance(raw,(list,tuple)) or any(not isinstance(value,str) for value in raw):
        raise ValueError('service_only_roles must be a list of role names')
    roles=tuple(Role(value) for value in raw)
    available={role for permitted in services.values() for role in permitted}
    if len(set(roles))!=len(roles) or not set(roles)<=set(task.agent_requestable) or not set(roles)<=available:
        raise ValueError('service_only_roles must be distinct Agent-requestable roles with configured services')
    return frozenset(roles)


@dataclass(frozen=True)
class ServiceOwner:
    scope_id: str
    service: str
    roles: tuple[str,...]
    operation_kind: str | None = None
    job_id: str | None = None
    manifest_sha256: str | None = None
    authority_sha256: str | None = None

    def __post_init__(self):
        if not isinstance(self.scope_id,str) or not re.fullmatch('[a-f0-9]{32}',self.scope_id):raise ValueError('service scope identity differs')
        if not isinstance(self.service,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',self.service):raise ValueError('service name differs')
        if isinstance(self.roles,str) or not self.roles:raise ValueError('service roles are required')
        roles=tuple(Role(role).value for role in self.roles)
        if len(set(roles))!=len(roles):raise ValueError('service roles must be distinct')
        object.__setattr__(self,'roles',roles)
        fields=(self.operation_kind,self.job_id,self.manifest_sha256,self.authority_sha256)
        if any(value is not None for value in fields):
            if (not isinstance(self.operation_kind,str) or not self.operation_kind or not isinstance(self.job_id,str)
                or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',self.job_id)
                or any(not isinstance(sha,str) or not re.fullmatch('[a-f0-9]{64}',sha) for sha in fields[2:])):
                raise ValueError('service operation owner differs')

    def to_dict(self):
        body=asdict(self);body['roles']=list(self.roles);return body


@dataclass(frozen=True,eq=False)
class ServiceAccess:
    owner: ServiceOwner


class ServiceComputeClient:
    """Trusted facade; each call installs an opaque, registered access object.

    Neither this factory nor access objects are serialized in AgentGate.
    Context managers use facade methods so access survives delayed entry.
    """
    def __init__(self,gateway,access):
        from multivac_rsi.compute.client import ComputeClient
        self._gateway,self._access=gateway,access
        self._client=ComputeClient(gateway,Requester.AGENT)

    def __getattr__(self,name):
        target=getattr(object.__getattribute__(self,'_client'),name)
        if not callable(target):return target
        def call(*args,**kwargs):
            with self._gateway.service_access_context(self._access):return target(*args,**kwargs)
        return call

    def for_operation(self,kind,identifier,manifest_sha256,authority_sha256):
        access=self._gateway.delegate_service_access(self._access,kind,identifier,manifest_sha256,authority_sha256)
        client=copy(self);client._access=access;return client

    @contextmanager
    def session(self,lease,default_timeout_s=3600):
        session=self.open_session(lease,default_timeout_s)
        try:yield session
        finally:session.close()

    @contextmanager
    def lease(self,spec,wait_timeout_s=3600):
        lease=self.request(spec)
        try:
            state=self.wait(lease,'READY',wait_timeout_s)
            if state not in (LeaseState.READY,LeaseState.RUNNING):raise RuntimeError('service lease is not ready')
            yield lease
        finally:self.release(lease)
