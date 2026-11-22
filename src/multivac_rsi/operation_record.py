"""Synchronous operation evidence for work already scheduled by a trusted service."""
import json
import os
from collections.abc import Mapping
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.operation_compute import encoded
from dataclasses import asdict
import hashlib
import uuid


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
        temporary=folder/('record-state-'+uuid.uuid4().hex+'.tmp')
        with temporary.open('x',encoding='utf-8') as stream:
            json.dump(state,stream,sort_keys=True,allow_nan=False)
            stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,folder/'state.json')

    def bind_capture(self,capture):
        if self._finished:raise ValueError('terminal operation cannot bind another execution')
        self.evidence.load(self.identifier,expected_sha256=self.manifest_sha256,artifacts=self.artifacts)
        capture.bind_operation(self.evidence,self.identifier,self.manifest_sha256,self.journal)

    def record_collection(self,capture,*,lease_id,request_id,payload,outputs):
        """Commit collected artifacts before release; not terminal acceptance."""
        if self._finished:raise ValueError('terminal operation cannot collect again')
        if (capture.bindings is None or capture.bindings.identifier!=self.identifier
            or capture.bindings.manifest_sha256!=self.manifest_sha256
            or capture.bindings.evidence.authority_sha256!=self.evidence.authority_sha256):
            raise ValueError('collection capture belongs to another authority')
        self.evidence.load(self.identifier,expected_sha256=self.manifest_sha256,artifacts=self.artifacts)
        links=capture.bindings.project()
        leases=[link for link in links if link['phase']=='lease_request' and link['lease_id']==lease_id]
        commands=[link for link in links if link['phase']=='execution_request' and link['lease_id']==lease_id
            and link['request_id']==request_id]
        if len(leases)!=1 or request_id is not None and len(commands)!=1:
            raise ValueError('collection lacks its original resource or command binding')
        for output in outputs:self.artifacts.resolve(output)
        body={'schema_version':'multivac_rsi.operation_collection.v1','job_id':self.identifier,
            'manifest_sha256':self.manifest_sha256,'binding_sha256':self.binding,
            'lease_id':lease_id,'request_id':request_id,'compute_bindings':links,
            'payload':thaw_json(freeze_json(payload)),'outputs':[asdict(ref) for ref in outputs]}
        raw=encoded(body);sha=hashlib.sha256(raw).hexdigest()
        envelope=encoded({'collection':body,'collection_sha256':sha})
        if len(envelope)>self.evidence.max_terminal_bytes:raise ValueError('collection evidence exceeds configured size limit')
        path=self.evidence.control_directory_for(self.identifier)/'collection.json'
        with path.open('xb') as stream:
            stream.write(envelope);stream.flush();os.fsync(stream.fileno())
        self.journal.append(self.evidence.kind+'_output_collected',job_id=self.identifier,
            manifest_sha256=self.manifest_sha256,collection_sha256=sha,research_owner='agent')
        return sha

    @classmethod
    def restore(cls,*,evidence,identifier,host):
        """Load original intent only; no manifest creation or dispatch."""
        from multivac_rsi.operation_execution_recovery import OperationExecutionRecovery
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

    @classmethod
    def restore_collected(cls,*,evidence,identifier,host):
        """Resume post-release finalization from outputs and original settlement."""
        from multivac_rsi.service_receipts import ReceiptCapture
        from multivac_rsi.operation_compute import OperationComputeBindings
        from multivac_rsi.compute.lease import LeaseReceipt,LeaseId,Role,LeaseState,Usage
        from multivac_rsi.budget import LedgerKind
        if not host.resumed:raise ValueError('collection restoration requires a resumed Host')
        snapshot=evidence.collection_snapshot(identifier,artifacts=host.artifacts,ledger=host.budget.ledger)
        body=snapshot['collection']
        bindings=OperationComputeBindings(evidence,identifier,body['manifest_sha256'])
        _,records=bindings.discover(host.budget.ledger)
        resources={row['lease_id']:row['payload'] for row in records if row['phase']=='lease_request'}
        capture=ReceiptCapture(None)
        capture.restore_operation(evidence,identifier,body['manifest_sha256'],host.budget.ledger)
        for lid,resource in resources.items():
            entries=[entry for entry in host.budget.ledger if entry.ref==lid and entry.kind in {LedgerKind.LEASE,LedgerKind.INFRA_FAILURE}]
            if len(entries)!=1:raise ValueError('collected operation lacks unique resource settlement')
            entry=entries[0];prefix='role='+resource['role']+' state='
            if not entry.note.startswith(prefix) or set(entry.data)!={'queued_s','provisioning_s','usage'}:
                raise ValueError('collected operation resource settlement differs')
            receipt=LeaseReceipt(LeaseId(lid),Role(resource['role']),LeaseState(entry.note[len(prefix):]),
                entry.data['queued_s'],entry.data['provisioning_s'],entry.wall_s,resource['spec']['gpu'],
                Usage(**entry.data['usage']),entry.kind is LedgerKind.INFRA_FAILURE)
            capture.record(receipt)
        evidence._verify_receipts(capture.project(),host.budget.ledger)
        record=object.__new__(cls)
        record.evidence,record.identifier,record.binding=evidence,identifier,body['binding_sha256']
        record.artifacts,record.journal=host.artifacts,host.trajectory_journal()
        record.manifest_sha256=body['manifest_sha256'];record._finished=False
        return record,capture,snapshot

    @classmethod
    def restore_sealed(cls,*,evidence,identifier,host):
        """Validate a seal without changing state or executing anything."""
        if not host.resumed:raise ValueError('sealed restoration requires a resumed Host')
        snapshot=evidence.sealed_snapshot(identifier,artifacts=host.artifacts,ledger=host.budget.ledger)
        record=object.__new__(cls)
        record.evidence,record.identifier=evidence,identifier
        record.binding=snapshot['manifest']['binding_sha256']
        record.manifest_sha256=snapshot['state']['manifest_sha256']
        record.artifacts,record.journal=host.artifacts,host.trajectory_journal()
        record._finished=True;record._sealed_host=host;record._sealed_snapshot=freeze_json(snapshot)
        return record,snapshot

    def repair_terminal_state(self):
        """Publish only the validated original seal, after plugin validation."""
        if not hasattr(self,'_sealed_snapshot'):raise ValueError('operation has no validated retained seal')
        host=self._sealed_host
        snapshot=self.evidence.sealed_snapshot(self.identifier,artifacts=self.artifacts,ledger=host.budget.ledger)
        if snapshot!=thaw_json(self._sealed_snapshot):raise ValueError('retained sealed operation changed before repair')
        if snapshot['retained_state']!=snapshot['state']:
            self._persist(snapshot['state'])
            self.journal.append(self.evidence.kind+'_terminal_state_repaired',job_id=self.identifier,
                manifest_sha256=self.manifest_sha256,terminal_sha256=snapshot['state']['terminal_sha256'],research_owner='agent')
        self._sealed_snapshot=freeze_json({**snapshot,'retained_state':snapshot['state']})
        return snapshot['state']['terminal_sha256']

    def capture_original(self,host,lease_id):
        from multivac_rsi.service_receipts import ReceiptCapture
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
