"""Portable Host lease binding; no credentials or command payload in checkpoints."""
from dataclasses import asdict,dataclass
import hashlib
import json
import math
import re
from multivac_rsi.compute.backend import ResolvedLease
from multivac_rsi.compute.lease import LeaseRecord,LeaseSpec,LeaseState,Requester,Role,TRANSITIONS
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from typing import Protocol
from multivac_rsi.compute.service_scope import ServiceOwner
from multivac_rsi import legacy_identifiers


def resolved_fingerprint(resolved):
    body=asdict(resolved)
    if not body['policy'].get('direct_ssh'):body['policy'].pop('direct_ssh',None)  # digests from before the field
    if not body['policy'].get('devices'):body['policy'].pop('devices',None)  # likewise for devices
    return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ResourceAttachment:
    handle: str
    resolved_sha256: str
    def __post_init__(self):
        if not isinstance(self.handle,str) or not self.handle or not isinstance(self.resolved_sha256,str) or not re.fullmatch('[a-f0-9]{64}',self.resolved_sha256):
            raise ValueError('resource attachment identity is invalid')


class ResourceRetentionBackend(Protocol):
    """Optional retained_resources capability; never provisions a replacement.

    The backend independently retains the original resolved admission identity.
    attach must corroborate that identity and resource ownership, fence access
    by the previous controller, and be idempotent for the current controller.
    The opaque handle remains stable. Credentials stay backend-private.
    An uncertain observation raises BackendObservationError; it is not GONE.
    No backend may advertise this contract without enforcing these guarantees.
    """
    def attach_resource(self,handle:str,resolved_sha256:str) -> ResourceAttachment: ...


def checkpoint_lease(live,backend_name,*,monotonic_now,wall_now):
    rec=live.rec
    if rec.state.terminal or live.handle is None:raise ValueError('retained lease must have an unresolved resource')
    body={'schema_version':'multivac_rsi.retained_lease.v1','backend':backend_name,'task_id':live.resolved.task_id,
        'run_id':live.resolved.run_id,'lease_id':str(rec.id),'requester':rec.requester.value,'spec':asdict(rec.spec),
        'handle':str(live.handle),'resolved_sha256':resolved_fingerprint(live.resolved),'exported_at_wall':wall_now,
        'history':[[state.value,monotonic_now-entered] for state,entered in rec.state_history],
        'service_owner':None if live.service_owner is None else live.service_owner.to_dict(),
        'ready_remaining_s':None if live.ready_deadline is None else live.ready_deadline-monotonic_now}
    return thaw_json(freeze_json(body))


def retained_record(snapshot,*,backend_name,task_id,run_id,monotonic_now,wall_now):
    required={'schema_version','backend','task_id','run_id','lease_id','requester','spec','handle','resolved_sha256','exported_at_wall','history','ready_remaining_s','service_owner'}
    if (not isinstance(snapshot,dict) or set(snapshot)!=required or legacy_identifiers.current(snapshot['schema_version'])!='multivac_rsi.retained_lease.v1'
        or snapshot['backend']!=backend_name or snapshot['task_id']!=task_id or snapshot['run_id']!=run_id):
        raise ValueError('retained resource authority or backend differs')
    if not isinstance(snapshot['lease_id'],str) or not re.fullmatch(r'lease-[a-f0-9]{12}',snapshot['lease_id']):
        raise ValueError('retained lease identity differs')
    ResourceAttachment(snapshot['handle'],snapshot['resolved_sha256'])
    if snapshot['service_owner'] is not None:
        if not isinstance(snapshot['service_owner'],dict):raise ValueError('retained service owner differs')
        ServiceOwner(**snapshot['service_owner'])
    exported=snapshot['exported_at_wall']
    if type(exported) not in (int,float) or not math.isfinite(exported) or wall_now<exported:
        raise ValueError('retained lease wall clock is invalid or moved backwards')
    if not isinstance(snapshot['spec'],dict):raise ValueError('retained lease spec differs')
    raw=dict(snapshot['spec'])
    for key in ('timeout_s','gpu','mem_gb','disk_gb'):
        if type(raw.get(key)) is not int:raise ValueError('retained lease quantities must be integers')
    if type(raw.get('cpu')) not in (int,float) or not math.isfinite(raw['cpu']):
        raise ValueError('retained CPU quantity must be finite')
    if raw.get('gpu_mem_gb') is not None and (type(raw['gpu_mem_gb']) is not int or raw['gpu_mem_gb']<=0):
        raise ValueError('retained GPU memory must be positive')
    if type(raw.get('exclusive')) is not bool or not isinstance(raw.get('image'),str) or not isinstance(raw.get('label'),str):
        raise ValueError('retained lease spec types differ')
    if raw.get('rsi_id') is not None and not isinstance(raw['rsi_id'],str):raise ValueError('retained RSI identity differs')
    raw['role']=Role(raw['role']);spec=LeaseSpec(**raw)
    history=snapshot['history']
    if not isinstance(history,list) or not history:raise ValueError('retained lease history is missing')
    entries=[];previous=None;age=None
    for item in history:
        if not isinstance(item,list) or len(item)!=2:raise ValueError('retained lease history differs')
        state,current=LeaseState(item[0]),item[1]
        if type(current) not in (int,float) or not math.isfinite(current) or current<0 or age is not None and current>age:
            raise ValueError('retained lease history clock differs')
        if previous is None:
            if state!=LeaseState.REQUESTED:raise ValueError('retained lease lacks original request')
        elif state not in TRANSITIONS[previous]:raise ValueError('retained lease history transition differs')
        entries.append((state,monotonic_now-(wall_now-exported)-current));previous,age=state,current
    if previous.terminal:raise ValueError('terminal lease must use settled evidence')
    remaining=snapshot['ready_remaining_s'];ready=next((age for state,age in history if state=='READY'),None)
    if ready is None:
        if remaining is not None:raise ValueError('unready lease has a ready deadline')
        deadline=None
    else:
        if type(remaining) not in (int,float) or not math.isfinite(remaining) or not math.isclose(remaining,spec.timeout_s-ready,abs_tol=1e-6):
            raise ValueError('retained lease deadline differs')
        deadline=monotonic_now+remaining-(wall_now-exported)
    record=LeaseRecord(snapshot['lease_id'],spec,Requester(snapshot['requester']),state=previous,
        created_at=entries[0][1],state_history=entries)
    return record,deadline
