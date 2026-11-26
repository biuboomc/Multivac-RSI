"""Durable artifact submission identities; uncertainty never causes redispatch."""
from pathlib import Path
import json
import os
import threading
from multivac_rsi.operation_evidence import OperationEvidence,_digest
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.task_actions import TaskActionError
from multivac_rsi.compute.lease import Requester


class EvaluationHandoffs:
    def __init__(self,*,root,authority,artifacts,journal,restore=False,ledger=None,given_up=(),max_bytes=4194304,max_terminal_bytes=8388608):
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
                # The candidate this handoff carried is one of its inputs, and
                # the budget gives that generation up once the run has moved
                # past it: measured, a run-level resume of a run that reached
                # its ceiling died here, after the training preflight already
                # had its proof.
                manifest=self.evidence.load(folder.name,expected_sha256=state['manifest_sha256'],artifacts=artifacts,given_up=given_up)
                if state['job_id']!=folder.name or state['binding_sha256']!=manifest['binding_sha256']:
                    raise ValueError('retained handoff identity differs')
                entry={'id':folder.name,'binding':manifest['binding_sha256'],'manifest_sha256':state['manifest_sha256'],
                    'payload':manifest['payload'],'ack':None,'unresolved':True}
                if state['state']=='completed':
                    # A handoff seals with no outputs (``seal_terminal(...,())``
                    # below), so the proof is for the manifest inputs this
                    # reads through -- the same candidate again.
                    snapshot=self.evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger,identifiers=[folder.name],given_up=given_up)[0]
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
        from multivac_rsi.eval_broker import EvalBroker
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

    #: What an Agent must call to resolve an unresolved acknowledgment. The
    #: refusal names it: an Agent told only to "observe" has no way to know
    #: which observation reconciles its submission, and the one that does not
    #: -- a training job's own status -- leaves the identity refused for the
    #: rest of the generation.
    OBSERVE_OPERATION = 'eval.attempt_status'

    def _reconcile_entry(self,evaluator,validate_source,entry,*,allow_resubmit=False):
        """One entry against the Broker, with the identity check reconcile does.

        ``'acknowledged'`` -- the Broker really holds this submission, so the
        latch is cleared and the acknowledgment is sealed from what the Broker
        says. ``'absent'`` -- it does not, which is a *positive* observation
        that the dispatch never landed; only then, and only when the caller is
        the live observation path, is one further submission of the same
        binding a first attempt rather than a redispatch.
        """
        payload=entry['payload'];request=payload['request'];validate_source(payload)
        identity=evaluator.submission_identity(entry['id'])
        if identity is None:
            if entry['ack'] is not None:raise ValueError('acknowledged handoff is absent from the Broker')
            if allow_resubmit:entry['resubmit_allowed']=True
            return 'absent'
        expected={'attempt_id':entry['id'],'kind':request['kind'],'rationale':request['rationale'],
            'changed_surface':request['changed_surface'],'artifact_sha256':payload['artifact_sha256'],
            'provenance':payload['provenance']}
        if identity!=expected:
            # On the restore path this is an integrity alarm and stays one. On
            # the live path it must not be: an observation that raises leaves
            # the Agent with no operation that answers, which is the very
            # thing this reconciliation exists to fix. It is reported instead,
            # and the entry stays unresolved -- nothing is redispatched.
            if not allow_resubmit:raise ValueError('Broker handoff source or metadata differs')
            return 'conflict'
        if entry['ack'] is None:
            observed=evaluator.attempt_status({'attempt_id':entry['id']})
            ack={'attempt_id':entry['id'],'accepted':True,'status':observed['status']}
            if 'evaluation_handle' in observed:ack['evaluation_handle']=observed['evaluation_handle']
            self._complete(entry,ack)
        entry['unresolved']=False;entry['resubmit_allowed']=False
        return 'acknowledged'

    def holds(self,attempt_id):
        """Whether this registry has claimed ``attempt_id`` for a training handoff."""
        with self._lock:return attempt_id in self._entries

    def observe(self,evaluator,validate_source,attempt_id=None):
        """Reconcile what an Agent is observing: the way out of the latch.

        A dispatch whose call raised leaves the acknowledgment unresolved, and
        nothing the Agent could call used to resolve it -- the registry waited
        for a restore. An observation is exactly the right moment: it asks the
        Broker what it holds, and the answer either completes the
        acknowledgment or frees the identity for one more submission.

        Returns ``{attempt_id: 'acknowledged' | 'absent'}`` for the entries it
        reconciled, and ``{}`` when there was nothing unresolved to reconcile.
        """
        with self._lock:
            if attempt_id is None:
                entries=[entry for entry in self._entries.values() if entry['unresolved']]
            else:
                entry=self._entries.get(attempt_id)
                entries=[entry] if entry is not None and entry['unresolved'] else []
            outcomes={}
            for entry in entries:
                outcome=self._reconcile_entry(evaluator,validate_source,entry,allow_resubmit=True)
                outcomes[entry['id']]=outcome
                self.journal.append('evaluation_handoff_observed',attempt_id=entry['id'],
                                    outcome=outcome,manifest_sha256=entry['manifest_sha256'])
            return outcomes

    def submit(self,evaluator,request,source):
        identifier=request['attempt_id']
        payload=thaw_json(freeze_json({'request':request,'provenance':source.provenance,'artifact_sha256':source.artifact.sha256}))
        binding=_digest(payload)
        with self._lock:
            previous=self._entries.get(identifier)
            if previous is not None:
                if previous['binding']!=binding:raise TaskActionError('evaluation identity already binds another request')
                if previous.get('resubmit_allowed'):
                    # The Broker has been asked and holds nothing under this
                    # identity, so this dispatch never landed: repeating the
                    # same binding once is a first attempt, not a redispatch.
                    # The allowance is spent here, whether or not it succeeds.
                    previous['resubmit_allowed']=False
                    entry=previous
                    self.journal.append('evaluation_handoff_redispatched',attempt_id=identifier,
                                        manifest_sha256=entry['manifest_sha256'])
                elif previous['unresolved']:
                    raise TaskActionError('evaluation acknowledgment is unresolved; observe it with '
                        +self.OBSERVE_OPERATION+' (attempt_id '+identifier+'), which reconciles this '
                        'submission against the Broker, before submitting it again')
                elif previous['ack'] is None:return {'attempt_id':identifier,'submission_pending':True}
                else:return {**previous['ack'],**evaluator.attempt_status({'attempt_id':identifier})}
            else:
                sha=self.evidence.commit(identifier,binding,payload,{'candidate':source.artifact})
                entry={'id':identifier,'binding':binding,'manifest_sha256':sha,'payload':payload,'ack':None,
                       'unresolved':False,'resubmit_allowed':False}
                self._write(entry,{'job_id':identifier,'state':'queued','manifest_sha256':sha,'binding_sha256':binding})
                self._entries[identifier]=entry
                self.journal.append('evaluation_handoff_requested',attempt_id=identifier,manifest_sha256=sha)
        try:
            ack=evaluator.submit_artifact(request,source,requester=Requester.AGENT)
            with self._lock:self._complete(entry,ack)
            return ack
        except Exception:
            with self._lock:self._settle_failed_dispatch(evaluator,entry)
            raise

    def _settle_failed_dispatch(self,evaluator,entry):
        """What became of a dispatch whose call raised: ask, do not assume.

        Every such dispatch used to be latched as uncertain -- a plain policy
        refusal included. In run v02lora-chain-20261117b the Broker refused a
        submission outright ("request and complete the configured reference
        evaluation first"), the registry latched that refusal, and the Agent's
        only attempt identity was never usable again.

        One question settles it. The Broker holding nothing means the dispatch
        did not land, so the identity is free for one more submission once the
        Agent has fixed what the refusal told it. The Broker holding it means
        it landed, and the latch stands until an observation reconciles it --
        uncertainty is still never redispatched, it is just no longer assumed.
        """
        try:
            identity=evaluator.submission_identity(entry['id'])
        except Exception:
            entry['unresolved']=True
            return
        if identity is None:
            entry['unresolved']=False
            entry['resubmit_allowed']=True
            self.journal.append('evaluation_handoff_not_dispatched',attempt_id=entry['id'],
                                manifest_sha256=entry['manifest_sha256'])
            return
        entry['unresolved']=True

    def reconcile(self,evaluator,validate_source):
        """Observe original Broker identities; never call submit_artifact here.

        The restore path, and deliberately stricter than :meth:`observe`: a
        retained entry the Broker does not hold is left unresolved and is not
        freed for another dispatch, because ``validate_retained_sources`` has
        already refused that case for this run.
        """
        with self._lock:
            for entry in self._entries.values():
                if self._reconcile_entry(evaluator,validate_source,entry)=='absent':continue
                self.journal.append('evaluation_handoff_restored',attempt_id=entry['id'],manifest_sha256=entry['manifest_sha256'])
