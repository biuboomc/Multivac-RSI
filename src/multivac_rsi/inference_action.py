"""Configured Agent inference over authorized run-owned candidates."""
from dataclasses import asdict
from multivac_rsi.candidate import ArtifactRef,Candidate
from multivac_rsi.compute.lease import lease_refusal
import hashlib
import json
from pathlib import Path
from multivac_rsi.operation_jobs import OperationJobs, operation_submit_schema
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.task_actions import TaskActionError
from multivac_rsi.workspace_inputs import workspace_relative,snapshot_workspace_input
from multivac_rsi import gate_ops

#: The ``infer.*`` operations the gate forwards here (named in :mod:`multivac_rsi.gate_ops`).
OPERATIONS = gate_ops.INFER


class InferenceAction:
    def __init__(self,*,adapter,adapters=None,service,artifacts,catalog,workroot,run_dir,journal,startup_authority,input_roots=('queries',),
                 max_items_bytes=1048576,max_request_bytes=65536,max_result_bytes=4194304,max_parallel=1,max_manifest_bytes=4194304,
                 max_terminal_bytes=8388608,restore_terminal=False,ledger=None,restore_running=False,recovery_host=None,
                 failure_feedback='code'):
        from multivac_rsi.training_action import FAILURE_FEEDBACK
        if failure_feedback not in FAILURE_FEEDBACK:raise ValueError('inference failure_feedback must be code or stderr_tail')
        self.failure_feedback=failure_feedback
        if type(restore_terminal) is not bool:raise ValueError('terminal restore selection must be boolean')
        if type(restore_running) is not bool or restore_running and (recovery_host is None or ledger is None):
            raise ValueError('running restoration requires the original Host and ledger')
        if restore_running and not recovery_host.resumed:raise ValueError('running restoration requires a resumed Host')
        if any(type(value) is not int or value<1 for value in (max_items_bytes,max_request_bytes,max_result_bytes)):
            raise ValueError('inference input/result limits must be positive')
        from multivac_rsi.adapters import permitted_adapters
        self.adapter,self.service,self.artifacts,self.catalog=adapter,service,artifacts,catalog
        self.adapters=permitted_adapters(adapter,adapters,kind='inference')
        self.workroot=Path(workroot).resolve(strict=True);self.input_roots=tuple(workspace_relative(value) for value in input_roots)
        if not self.input_roots:raise ValueError('inference input roots are required')
        self.limits=(max_items_bytes,max_request_bytes,max_result_bytes)
        self._running_restore_selected=restore_running
        self.jobs=OperationJobs(kind='inference',run_dir=run_dir,journal=journal,max_parallel=max_parallel,restore_directory=restore_terminal or restore_running)
        self.jobs.evidence=OperationEvidence(kind='inference',root=self.jobs.root,authority=startup_authority,
            max_bytes=max_manifest_bytes,max_terminal_bytes=max_terminal_bytes)
        if restore_running:
            self._restore_running(recovery_host,ledger)
        elif restore_terminal:
            if ledger is None:raise ValueError('restored inference requires the original ledger')
            self.jobs.restore_terminal(artifacts=artifacts,ledger=ledger,validate_result=lambda snapshot:
                self.validate_retained_snapshot(snapshot,catalog=self.catalog,adapter=self.adapter,
                                                adapters=self.adapters,artifacts=self.artifacts))

    def _adapter_for(self,name):
        """The permitted inference library by name.

        An unpermitted library is refused by name: a run must never report a
        result under a library it did not offer, so there is no fallback to the
        configured default here.
        """
        # The configured default is read from self.adapter, live, so that
        # binding stays the single place the default is held; the alternatives
        # come from the permitted set frozen at startup.
        if name==self.adapter.capabilities().name:return self.adapter
        adapter=self.adapters.get(name)
        if adapter is None:
            raise TaskActionError('inference library is outside the configured permitted set: '+str(name)
                                  +'; permitted libraries are '+', '.join(sorted(self.adapters)))
        return adapter

    @staticmethod
    def prepare_running_restore(*,evidence,adapter,adapters=None,catalog,artifacts,input_roots,ledger,retention_journal):
        """Validate retained work without attaching resources or dispatching commands."""
        from multivac_rsi.operation_execution_recovery import OperationExecutionRecovery
        from multivac_rsi.adapters import permitted_adapters
        adapters=permitted_adapters(adapter,adapters,kind='inference')
        if any(not callable(getattr(item,name,None)) for item in adapters.values()
               for name in ('collect','validate_inputs','validate_retained_resource')):
            raise ValueError('inference adapter does not implement original collection validation')
        inventory=evidence.state_inventory();terminal=[];active=[]
        for identifier,state in inventory.items():
            if state.get('state') in {'completed','failed'}:terminal.append(identifier);continue
            snapshot=evidence.active_snapshot(identifier,artifacts=artifacts)
            manifest=snapshot['manifest'];body=manifest['payload']['request'];candidate=Candidate.from_dict(manifest['payload']['candidate'])
            if catalog.resolve(body['model_id']).content_hash()!=candidate.content_hash():raise ValueError('running inference model source differs')
            relative=workspace_relative(body['items_path'])
            if not any(relative==root or root in relative.parents for root in input_roots):raise ValueError('running inference inputs are outside configured roots')
            items=ArtifactRef(**manifest['inputs']['items'])
            running=adapters.get(body.get('adapter',adapter.capabilities().name))
            if running is None:
                raise ValueError('running inference library is not permitted by this run: '+str(body.get('adapter')))
            running.validate_inputs(candidate,items,artifacts=artifacts)
            expected=hashlib.sha256(json.dumps({'request':body,'candidate':candidate.content_hash(),'items':items.sha256,
                'adapter':running.capabilities().name},sort_keys=True).encode()).hexdigest()
            if manifest['binding_sha256']!=expected:raise ValueError('running inference semantic binding differs')
            recovered=OperationExecutionRecovery(evidence=evidence,identifier=identifier,manifest_sha256=state['manifest_sha256'],
                artifacts=artifacts,ledger=ledger,retention_journal=retention_journal)
            if len(recovered.snapshots)!=1:raise ValueError('batch inference collection requires one original resource')
            lid=next(iter(recovered.snapshots));request_id=recovered.command(lid)
            from multivac_rsi.config_snapshot import thaw_json
            running.validate_retained_resource(thaw_json(recovered.snapshots[lid]['lease']['spec']),candidate)
            active.append((snapshot,candidate,items,recovered,lid,request_id))
        for snapshot in evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger,identifiers=terminal):
            InferenceAction.validate_retained_snapshot(snapshot,catalog=catalog,adapter=adapter,adapters=adapters,artifacts=artifacts)
        return terminal,active

    def _restore_running(self,host,ledger):
        terminal,active=self.prepare_running_restore(evidence=self.jobs.evidence,adapter=self.adapter,adapters=self.adapters,catalog=self.catalog,
            artifacts=self.artifacts,input_roots=self.input_roots,ledger=ledger,retention_journal=host.gateway.retention_journal)
        self.jobs.restore_terminal(artifacts=self.artifacts,ledger=ledger,identifiers=terminal,validate_result=lambda snapshot:
            self.validate_retained_snapshot(snapshot,catalog=self.catalog,adapter=self.adapter,
                                            adapters=self.adapters,artifacts=self.artifacts))
        for snapshot,candidate,items,recovered,lid,request_id in active:
            compute=recovered.attach(host)[lid]
            service,capture=self.service.for_restored_compute(compute).with_receipt_capture()
            capture.restore_operation(self.jobs.evidence,snapshot['state']['job_id'],snapshot['state']['manifest_sha256'],ledger)
            outputs=[];body=snapshot['manifest']['payload']['request']
            running=self._adapter_for(body.get('adapter',self.adapter.capabilities().name))
            def collect(candidate=candidate,items=items,service=service,capture=capture,outputs=outputs,body=body,lid=lid,request_id=request_id,identifier=recovered.identifier,running=running):
                try:
                    result=running.collect(candidate,items,service=service,artifacts=self.artifacts,lease=lid,request_id=request_id)
                    if not result.ok:raise TaskActionError('restored inference did not produce accepted outputs')
                    public=running.project_outputs(result,artifacts=self.artifacts)
                    if len(json.dumps(public,ensure_ascii=False,allow_nan=False).encode())>self.limits[2]:raise TaskActionError('restored inference output exceeds configured limit')
                    outputs.append(result.outputs)
                    return {'outputs':asdict(result.outputs),'predictions':public,**capture.project(),'model_id':body['model_id'],
                            'adapter':running.capabilities().name,'adapter_image':running.lease.image}
                finally:
                    capture.compute.release(lid)
                    capture.note(self.jobs.journal,'inference',identifier)
            self.jobs.resume_running(snapshot,collect,
                failure_projection=lambda capture=capture,body=body,running=running:{**capture.project(),'model_id':body['model_id'],
                'adapter':running.capabilities().name,'adapter_image':running.lease.image},
                output_refs=lambda outputs=outputs:outputs)

    @staticmethod
    def validate_retained_snapshot(snapshot,*,catalog,adapter,adapters=None,artifacts):
        from multivac_rsi.adapters import permitted_adapters
        adapters=permitted_adapters(adapter,adapters,kind='inference')
        state=snapshot['state'];manifest=snapshot['manifest'];body=manifest['payload']['request']
        retained=adapters.get(body.get('adapter',adapter.capabilities().name))
        if retained is None:
            raise ValueError('retained inference library is not permitted by this run: '+str(body.get('adapter')))
        if state.get('adapter') is not None and state['adapter']!=retained.capabilities().name:
            raise ValueError('retained inference library differs from its request')
        candidate=Candidate.from_dict(manifest['payload']['candidate'])
        if catalog.resolve(body['model_id']).content_hash()!=candidate.content_hash():
            raise ValueError('retained inference model source differs')
        if state.get('model_id')!=body['model_id']:raise ValueError('retained inference selector differs')
        if state['state']=='completed':
            ref=ArtifactRef(**state['outputs'])
            if snapshot['terminal']['outputs']!=[asdict(ref)]:raise ValueError('retained inference outputs differ')
            if retained.project_artifact(ref,artifacts=artifacts)!=state['predictions']:
                raise ValueError('retained inference projection differs')
        elif 'outputs' in state or 'predictions' in state:raise ValueError('failed inference has accepted outputs')

    def activity(self):
        """Inference jobs still going and ended (``OperationJobs.activity``)."""
        return self.jobs.activity()

    def describe(self):
        from multivac_rsi.config_snapshot import thaw_json
        return {'adapter':self.adapter.capabilities().name,'input_types':sorted(self.adapter.capabilities().input_types),
            'submit_schema':operation_submit_schema(),
            'input_contract':thaw_json(self.adapter.capabilities().input_contract),
            'permitted_libraries':{name:{'input_types':sorted(item.capabilities().input_types),
                                         'input_contract':thaw_json(item.capabilities().input_contract)}
                                   for name,item in sorted(self.adapters.items())},
            'request_schema':{'type':'object','required':['model_id','items_path'],'additionalProperties':False,
                'properties':{'model_id':{'type':'string','minLength':1,
                    'description':'Use a named model or instantiate a model_sources selector_template with its declared source ID.'},
                    'adapter':{'type':'string','enum':sorted(self.adapters),
                        'description':'The inference library to run this job. Omitted means the configured default; a library outside permitted_libraries is refused.'},
                    'items_path':{'type':'string','minLength':1}}},
            'model_sources':self.catalog.describe(),'input_roots':[str(root) for root in self.input_roots],
            'operations':['submit','status','wait'],'resume_running':self._running_restore_selected,'resume_terminal':True}

    def call(self,operation,payload):
        if operation not in OPERATIONS:raise TaskActionError('inference submit requires a scoped request and stable identity')
        if operation=='describe':
            if payload:raise TaskActionError('inference describe does not accept fields')
            return self.describe()
        if operation in {'status','wait'}:
            if set(payload)-{'job_id','timeout_s'}:raise TaskActionError('unsupported inference observation fields')
            return self.jobs.observe(payload.get('job_id'),payload.get('timeout_s',30) if operation=='wait' else None)
        if operation!='submit' or set(payload)!={'path','request_id'}:raise TaskActionError('inference submit requires a scoped request and stable identity')
        request=snapshot_workspace_input(self.artifacts,self.workroot,payload['path'],self.limits[1])
        if request.is_dir:raise TaskActionError('inference request must be a JSON file')
        body=json.loads(self.artifacts.read_text(request))
        if (not isinstance(body,dict) or not {'model_id','items_path'}<=set(body)
                or set(body)-{'model_id','items_path','adapter'}):
            raise TaskActionError('inference request only selects a declared model, input path and a permitted inference library')
        if 'adapter' in body and not isinstance(body['adapter'],str):
            raise TaskActionError('inference library must be named by one of infer.describe permitted_libraries')
        adapter=self._adapter_for(body.get('adapter',self.adapter.capabilities().name))
        relative=workspace_relative(body['items_path'])
        if not any(relative==root or root in relative.parents for root in self.input_roots):raise TaskActionError('inference inputs are outside configured roots')
        candidate=self.catalog.resolve(body['model_id'])
        items=snapshot_workspace_input(self.artifacts,self.workroot,str(relative),self.limits[0])
        # Bind semantics, not newly generated ArtifactRef IDs.
        binding=hashlib.sha256(json.dumps({'request':body,'candidate':candidate.content_hash(),'items':items.sha256,
            'adapter':adapter.capabilities().name},sort_keys=True).encode()).hexdigest()
        scoped_service,capture=self.service.with_receipt_capture()
        accepted_outputs=[];detail={}
        def execute():
            try:
                capture.bind_operation(self.jobs.evidence,payload['request_id'],self.jobs.manifest_identity(payload['request_id']),self.jobs.journal)
                result=adapter.run(candidate,items,service=scoped_service,artifacts=self.artifacts)
                if not result.ok:
                    feedback=self._retain_failure(payload['request_id'],result)
                    if feedback:detail['failure_detail']=feedback
                    raise TaskActionError('inference did not produce accepted outputs')
                public=adapter.project_outputs(result,artifacts=self.artifacts)
                if len(json.dumps(public,ensure_ascii=False,allow_nan=False).encode())>self.limits[2]:raise TaskActionError('public inference output exceeds configured limit')
                accepted_outputs.append(result.outputs)
                # The library that produced these predictions, and the image it
                # ran in, so the run's own files name it.
                return {'outputs':asdict(result.outputs),'predictions':public,**capture.project(),'model_id':body['model_id'],
                        'adapter':adapter.capabilities().name,'adapter_image':adapter.lease.image}
            except Exception as error:
                refusal=lease_refusal(error)
                if refusal:detail['failure_detail']=refusal
                raise
            finally:capture.note(self.jobs.journal,'inference',payload['request_id'])
        return self.jobs.submit(payload['request_id'],binding,execute,
            failure_projection=lambda:{'compute_bindings':[],**capture.project(),'model_id':body['model_id'],
                'adapter':adapter.capabilities().name,'adapter_image':adapter.lease.image,**detail},
            evidence_payload={'request':body,'candidate':candidate.to_dict()},
            input_refs={'request':request,'items':items,**{'candidate.'+str(index):ref for index,ref in enumerate(candidate.artifacts)}},
            output_refs=lambda:accepted_outputs)

    def _retain_failure(self,identifier,result):
        """Host-private command text for operators; the Agent sees a redacted tail only when configured."""
        from multivac_rsi.provider_errors import redact_provider_text
        execution=getattr(result,'exec',None)
        def tail(text):return str(text or '')[-16384:]
        body={'schema_version':'multivac_rsi.inference_failure.v1','exit_code':getattr(execution,'exit_code',None),
              'timed_out':getattr(execution,'timed_out',None),'stdout_tail':tail(getattr(execution,'stdout','')),
              'stderr_tail':tail(getattr(execution,'stderr',''))}
        try:
            folder=self.jobs.root/identifier;folder.mkdir(parents=True,exist_ok=True)
            (folder/'private_failure.json').write_text(json.dumps(body),encoding='utf-8')
        except OSError:pass  # Diagnostics never change the recorded inference outcome.
        if self.failure_feedback=='stderr_tail':
            return {'exit_code':body['exit_code'],'timed_out':body['timed_out'],
                    'stderr_tail':redact_provider_text(body['stderr_tail'][-2000:])}
        return None

    def close(self):self.jobs.close()
