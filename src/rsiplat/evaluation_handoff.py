"""Durable artifact submission identities; uncertainty never causes redispatch."""
from pathlib import Path
import json
import os
import threading
from rsiplat.operation_evidence import OperationEvidence,_digest
from rsiplat.config_snapshot import freeze_json,thaw_json
from rsiplat.task_actions import TaskActionError
from rsiplat.compute.lease import Requester


class EvaluationHandoffs:
    def __init__(self,*,root,authority,artifacts,journal,restore=False,ledger=None,max_bytes=4194304,max_terminal_bytes=8388608):
        self.root=Path(root);self.artifacts,self.journal=artifacts,journal
        if restore:
            if not self.root.is_dir() or self.root.is_symlink():raise ValueError('retained handoff registry missing or linked')
        else:self.root.mkdir(parents=True,exist_ok=False)
        self.evidence=OperationEvidence(kind='artifact_evaluation_handoff',root=self.root,authority=authority,
            max_bytes=max_bytes,max_terminal_bytes=max_terminal_bytes,reserved_files=('broker_binding.json',))
        self._entries={};self._lock=threading.RLock()
        self._restore=restore
        if restore:
            if ledger is None:raise ValueError('handoff restoration requires the original ledger')
            for folder in sorted(self.root.iterdir()):
                if folder.name=='broker_binding.json':continue
                state=self._read(folder/'state.json')
                manifest=self.evidence.load(folder.name,expected_sha256=state['manifest_sha256'],artifacts=artifacts)
                if state['job_id']!=folder.name or state['binding_sha256']!=manifest['binding_sha256']:
                    raise ValueError('retained handoff identity differs')
                entry={'id':folder.name,'binding':manifest['binding_sha256'],'manifest_sha256':state['manifest_sha256'],
                    'payload':manifest['payload'],'ack':None,'unresolved':True}
                if state['state']=='completed':
                    snapshot=self.evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger,identifiers=[folder.name])[0]
                    entry['ack']=snapshot['state']['ack'];entry['unresolved']=False
                elif state['state']!='queued':raise ValueError('retained handoff state differs')
                self._entries[folder.name]=entry

    def bind_broker(self,evaluator):
        binding=evaluator.recovery_binding();path=self.root/'broker_binding.json'
        if self._restore:
            if self.broker_binding()!=binding:raise ValueError('handoff Broker protocol binding differs')
        else:
            with path.open('x',encoding='utf-8') as stream:
                json.dump(binding,stream,allow_nan=False);stream.flush();os.fsync(stream.fileno())

    def broker_binding(self):return self._read(self.root/'broker_binding.json')

    def validate_retained_sources(self,validate_source):
        """Static preflight using the retained Broker, with no dispatch or writes."""
        from rsiplat.eval_broker import EvalBroker
        identities=EvalBroker.checkpoint_submission_identities(self.broker_binding())
        for entry in self._entries.values():
            payload=entry['payload'];request=payload['request'];validate_source(payload)
            expected={'attempt_id':entry['id'],'kind':request['kind'],'rationale':request['rationale'],
                'changed_surface':request['changed_surface'],'artifact_sha256':payload['artifact_sha256'],
                'provenance':payload['provenance']}
            if identities.get(entry['id'])!=expected:raise ValueError('handoff has no matching retained Broker submission; do not redispatch')

    def _read(self,path):
        if path.is_symlink() or not path.is_file():raise ValueError('handoff state missing or linked')
        with path.open('rb') as stream:raw=stream.read(self.evidence.max_terminal_bytes+1)
        if len(raw)>self.evidence.max_terminal_bytes:raise ValueError('handoff state exceeds configured size limit')
        return json.loads(raw)

    def _write(self,entry,body):
        path=self.root/entry['id']/'state.json';temporary=path.with_suffix('.tmp')
        with temporary.open('w',encoding='utf-8') as stream:
            json.dump(body,stream,allow_nan=False);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)

    def _complete(self,entry,ack):
        if not isinstance(ack,dict) or ack.get('attempt_id')!=entry['id'] or ack.get('accepted') is not True:
            raise ValueError('evaluation acknowledgment identity differs')
        state={'job_id':entry['id'],'state':'completed','binding_sha256':entry['binding'],
            'manifest_sha256':entry['manifest_sha256'],'ack':ack,'usage':None,'resource_receipts':[]}
        state['terminal_sha256']=self.evidence.seal_terminal(entry['id'],entry['manifest_sha256'],state,())
        self._write(entry,state)
        entry['ack']=thaw_json(freeze_json(ack));entry['unresolved']=False
        self.journal.append('evaluation_handoff_acknowledged',attempt_id=entry['id'],terminal_sha256=state['terminal_sha256'])

    def submit(self,evaluator,request,source):
        identifier=request['attempt_id']
        payload=thaw_json(freeze_json({'request':request,'provenance':source.provenance,'artifact_sha256':source.artifact.sha256}))
        binding=_digest(payload)
        with self._lock:
            previous=self._entries.get(identifier)
            if previous is not None:
                if previous['binding']!=binding:raise TaskActionError('evaluation identity already binds another request')
                if previous['unresolved']:raise TaskActionError('evaluation acknowledgment is unresolved; observe the original attempt without redispatch')
                if previous['ack'] is None:return {'attempt_id':identifier,'submission_pending':True}
                return {**previous['ack'],**evaluator.attempt_status({'attempt_id':identifier})}
            sha=self.evidence.commit(identifier,binding,payload,{'candidate':source.artifact})
            entry={'id':identifier,'binding':binding,'manifest_sha256':sha,'payload':payload,'ack':None,'unresolved':False}
            self._write(entry,{'job_id':identifier,'state':'queued','manifest_sha256':sha,'binding_sha256':binding})
            self._entries[identifier]=entry
            self.journal.append('evaluation_handoff_requested',attempt_id=identifier,manifest_sha256=sha)
        try:
            ack=evaluator.submit_artifact(request,source,requester=Requester.AGENT)
            with self._lock:self._complete(entry,ack)
            return ack
        except Exception:
            with self._lock:entry['unresolved']=True
            raise

    def reconcile(self,evaluator,validate_source):
        """Observe original Broker identities; never call submit_artifact here."""
        with self._lock:
            for entry in self._entries.values():
                payload=entry['payload'];request=payload['request'];validate_source(payload)
                identity=evaluator.submission_identity(entry['id'])
                if identity is None:
                    if entry['ack'] is not None:raise ValueError('acknowledged handoff is absent from the Broker')
                    continue
                expected={'attempt_id':entry['id'],'kind':request['kind'],'rationale':request['rationale'],
                    'changed_surface':request['changed_surface'],'artifact_sha256':payload['artifact_sha256'],
                    'provenance':payload['provenance']}
                if identity!=expected:raise ValueError('Broker handoff source or metadata differs')
                if entry['ack'] is None:
                    observed=evaluator.attempt_status({'attempt_id':entry['id']})
                    ack={'attempt_id':entry['id'],'accepted':True,'status':observed['status']}
                    if 'evaluation_handle' in observed:ack['evaluation_handle']=observed['evaluation_handle']
                    self._complete(entry,ack)
                self.journal.append('evaluation_handoff_restored',attempt_id=entry['id'],manifest_sha256=entry['manifest_sha256'])
