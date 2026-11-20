"""Evidence-first original execution attachment; no allocation or command replay."""
import threading
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.operation_compute import OperationComputeBindings
from multivac_rsi.compute.service_scope import ServiceOwner
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.budget import LedgerKind
from multivac_rsi import legacy_identifiers


class OperationExecutionRecovery:
    def __init__(self,*,evidence,identifier,manifest_sha256,artifacts,ledger,retention_journal):
        self.evidence,self.identifier,self.manifest_sha256=evidence,identifier,manifest_sha256
        self.manifest=freeze_json(evidence.load(identifier,expected_sha256=manifest_sha256,artifacts=artifacts))
        self.bindings=OperationComputeBindings(evidence,identifier,manifest_sha256)
        refs,records=self.bindings.discover(ledger)
        if not records:raise ValueError('operation has no original compute requests')
        requests={record['lease_id']:record for record in records if record['phase']=='lease_request'}
        commands={}
        for record in records:
            if record['phase']=='execution_request':commands.setdefault(record['lease_id'],{})[record['request_id']]=record['payload']
        snapshots={}
        for lid,request in requests.items():
            if not commands.get(lid):raise ValueError('original resource lacks a tracked execution binding')
            if any(entry.ref==lid and entry.kind in {LedgerKind.LEASE,LedgerKind.INFRA_FAILURE,LedgerKind.REJECTED} for entry in ledger):
                raise ValueError('original resource already has terminal settlement evidence')
            retained=retention_journal.load(lid)
            if retained['stage']!='bound':raise BackendObservationError('original resource remains unresolved; do not redispatch')
            snapshot=retained['payload'];lease=snapshot['lease'];payload=request['payload']
            if (lease['lease_id']!=lid or any(lease[key]!=payload[key] for key in ('spec','requester','resolved_sha256'))):
                raise ValueError('original resource checkpoint differs from operation admission')
            if lease['service_owner'] is None:
                if payload['requester']!='host':raise ValueError('Agent operation resource lacks protected service ownership')
            else:
                owner=ServiceOwner(**lease['service_owner'])
                if (owner.operation_kind!=evidence.kind or owner.job_id!=identifier or owner.manifest_sha256!=manifest_sha256
                    or owner.authority_sha256!=evidence.authority_sha256 or payload['role'] not in owner.roles):
                    raise ValueError('original resource service owner differs from operation')
            execution=snapshot['executions']
            if not isinstance(execution,dict) or set(execution)!={'tracker','semantic_bindings'}:
                raise ValueError('original resource has no tracked execution evidence')
            tracker=execution['tracker']
            if (not isinstance(tracker,dict) or set(tracker)!={'schema_version','backend','resource','executions'}
                or legacy_identifiers.current(tracker['schema_version'])!='multivac_rsi.tracked_executions.v1' or tracker['backend']!=lease['backend']
                or tracker['resource']!=lease['handle'] or not isinstance(tracker['executions'],list)):
                raise ValueError('original execution checkpoint resource differs')
            entries={}
            for row in tracker['executions']:
                if not isinstance(row,dict) or set(row)!={'request_id','request_sha256','handle'} or row['request_id'] in entries:
                    raise ValueError('original execution checkpoint inventory differs')
                entries[row['request_id']]=row
            if set(entries)!=set(commands[lid]) or set(execution['semantic_bindings'])!=set(commands[lid]):
                raise ValueError('operation command inventory differs from original resource')
            for request_id,command in commands[lid].items():
                row=entries[request_id]
                if (row['request_sha256']!=command['request_sha256']
                    or execution['semantic_bindings'][request_id]!=command['semantic_sha256']
                    or row['handle'] is not None and row['handle'].get('request_sha256')!=command['request_sha256']):
                    raise ValueError('operation command differs from original tracked execution')
            snapshots[lid]=snapshot
        self.refs=freeze_json(refs);self.records=freeze_json(records);self.snapshots=freeze_json(snapshots)
        self._attached=None;self._host=None;self._attachment_unresolved=False;self._lock=threading.RLock()

    def attach(self,host):
        """Corroborate original resources, then Host rebinds their service access."""
        with self._lock:
            if self._attached is not None:
                if self._host is not host:raise ValueError('operation recovery is already attached to another Host')
                if self._attachment_unresolved:raise BackendObservationError('operation attachment remains unresolved; original resources retained')
                return dict(self._attached)
            # Revalidate evidence immediately before any backend attachment.
            self.evidence.load(self.identifier,expected_sha256=self.manifest_sha256,artifacts=host.artifacts)
            current,_=self.bindings.discover(host.budget.ledger)
            if current!=thaw_json(self.refs):raise ValueError('operation compute evidence changed before attachment')
            for lid,snapshot in self.snapshots.items():
                retained=host.gateway.retention_journal.load(lid)
                if retained['stage']!='bound' or retained['payload']!=thaw_json(snapshot):
                    raise ValueError('original resource evidence changed before attachment')
            self._attached={};self._host=host
            try:
                for lid,snapshot in self.snapshots.items():
                    host.host_compute().restore_retained_lease(thaw_json(snapshot))
                    self._attached[lid]=(host.host_compute() if snapshot['lease']['service_owner'] is None
                        else host.gateway.rebind_service_compute(lid))
                    host.trajectory_journal().append('operation_execution_attached',operation_kind=self.evidence.kind,job_id=self.identifier,
                        lease_id=lid,manifest_sha256=self.manifest_sha256,research_owner='agent')
            except BaseException:
                self._attachment_unresolved=True
                raise
            return dict(self._attached)

    def command(self,lease_id,request_id=None):
        commands=[record for record in self.records if record['lease_id']==lease_id and record['phase']=='execution_request']
        if request_id is not None:commands=[record for record in commands if record['request_id']==request_id]
        if len(commands)!=1:raise ValueError('collection requires exactly one explicitly bound command')
        return commands[0]['request_id']
