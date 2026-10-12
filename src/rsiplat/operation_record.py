"""Synchronous operation evidence for work already scheduled by a trusted service."""
import json
import os
from collections.abc import Mapping
from rsiplat.config_snapshot import freeze_json,thaw_json


class OperationRecord:
    """Publish intent and terminal evidence; never choose or dispatch research."""
    def __init__(self,*,evidence,identifier,binding,payload,inputs,artifacts,journal):
        self.evidence,self.identifier,self.binding=evidence,identifier,binding
        self.artifacts,self.journal=artifacts,journal
        for ref in inputs.values():artifacts.resolve(ref)
        self.manifest_sha256=evidence.commit(identifier,binding,payload,inputs)
        self._finished=False
        self._persist({'job_id':identifier,'state':'running','binding_sha256':binding,
            'manifest_sha256':self.manifest_sha256})
        journal.append(evidence.kind+'_registered',job_id=identifier,
            manifest_sha256=self.manifest_sha256,binding_sha256=binding,research_owner='agent')

    def _persist(self,state):
        folder=self.evidence.control_directory_for(self.identifier)
        temporary=folder/'record-state.tmp'
        with temporary.open('x',encoding='utf-8') as stream:
            json.dump(state,stream,sort_keys=True,allow_nan=False)
            stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,folder/'state.json')

    def bind_capture(self,capture):
        if self._finished:raise ValueError('terminal operation cannot bind another execution')
        self.evidence.load(self.identifier,expected_sha256=self.manifest_sha256,artifacts=self.artifacts)
        capture.bind_operation(self.evidence,self.identifier,self.manifest_sha256,self.journal)

    @classmethod
    def restore(cls,*,evidence,identifier,host):
        """Load original intent only; no manifest creation or dispatch."""
        from rsiplat.operation_execution_recovery import OperationExecutionRecovery
        if not host.resumed:raise ValueError('operation restoration requires a resumed Host')
        snapshot=evidence.active_snapshot(identifier,artifacts=host.artifacts)
        state=snapshot['state']
        record=object.__new__(cls)
        record.evidence,record.identifier,record.binding=evidence,identifier,state['binding_sha256']
        record.artifacts,record.journal=host.artifacts,host.trajectory_journal()
        record.manifest_sha256=state['manifest_sha256'];record._finished=False
        record._recovery=OperationExecutionRecovery(evidence=evidence,identifier=identifier,
            manifest_sha256=record.manifest_sha256,artifacts=host.artifacts,
            ledger=host.budget.ledger,retention_journal=host.gateway.retention_journal)
        return record

    def attach_original(self,host):
        if not hasattr(self,'_recovery'):raise ValueError('operation has not been restored')
        return self._recovery.attach(host)

    def original_execution(self,*,expected_spec,request_id=None):
        """Validate a single-resource collection contract before attachment."""
        if not hasattr(self,'_recovery') or len(self._recovery.snapshots)!=1:
            raise ValueError('operation collection requires one original resource')
        lease_id=next(iter(self._recovery.snapshots))
        if thaw_json(self._recovery.snapshots[lease_id]['lease']['spec'])!=expected_spec:
            raise ValueError('original resource differs from frozen collection plan')
        return lease_id,self._recovery.command(lease_id,request_id)

    def capture_original(self,host,lease_id):
        from rsiplat.service_receipts import ReceiptCapture
        if not hasattr(self,'_recovery') or lease_id not in self._recovery.snapshots:
            raise ValueError('lease is not bound to the original operation')
        clients=self.attach_original(host)
        if lease_id not in clients:raise ValueError('lease is not bound to the original operation')
        capture=ReceiptCapture(clients[lease_id])
        capture.restore_operation(self.evidence,self.identifier,self.manifest_sha256,host.budget.ledger)
        return capture

    def cancel_original(self,host,lease_id,request_id):
        if not hasattr(self,'_recovery') or lease_id not in self._recovery.snapshots:
            raise ValueError('lease is not bound to the original operation')
        identifier=self._recovery.command(lease_id,request_id)
        clients=self.attach_original(host)
        if lease_id not in clients:raise ValueError('lease is not bound to the original operation')
        observation=clients[lease_id].cancel_execution(lease_id,identifier)
        self.journal.append(self.evidence.kind+'_cancel_observed',job_id=self.identifier,
            lease_id=lease_id,request_id=identifier,execution_state=observation.state,
            manifest_sha256=self.manifest_sha256,research_owner='agent')
        return observation

    def finish(self,capture,*,state,outputs=(),fields=None):
        if self._finished:raise ValueError('operation is already terminal')
        if state not in {'completed','failed'}:raise ValueError('operation terminal state must be completed or failed')
        fields={} if fields is None else fields
        reserved={'job_id','state','binding_sha256','manifest_sha256','terminal_sha256','usage','resource_receipts','compute_bindings'}
        if not isinstance(fields,Mapping) or set(fields)&reserved:raise ValueError('operation result fields cannot replace authority or compute evidence')
        if capture.bindings is None or (capture.bindings.identifier!=self.identifier
            or capture.bindings.manifest_sha256!=self.manifest_sha256
            or capture.bindings.evidence.authority_sha256!=self.evidence.authority_sha256):
            raise ValueError('operation capture belongs to another authority')
        self.evidence.load(self.identifier,expected_sha256=self.manifest_sha256,artifacts=self.artifacts)
        for ref in outputs:self.artifacts.resolve(ref)
        projection=capture.project()
        admitted={link['lease_id'] for link in projection['compute_bindings'] if link['phase']=='lease_request'}
        released={receipt['lease'] for receipt in projection['resource_receipts']}
        if admitted!=released:raise ValueError('operation retains resources without release receipts; do not mark terminal')
        result={'job_id':self.identifier,'state':state,'binding_sha256':self.binding,
            'manifest_sha256':self.manifest_sha256,**projection,**thaw_json(freeze_json(fields))}
        sha=self.evidence.seal_terminal(self.identifier,self.manifest_sha256,result,outputs)
        self._persist({**result,'terminal_sha256':sha})
        self._finished=True
        self.journal.append(self.evidence.kind+'_finished',job_id=self.identifier,state=state,
            manifest_sha256=self.manifest_sha256,terminal_sha256=sha,research_owner='agent')
        return sha
