"""AAR sycophancy task binding; shared Kernel stays benchmark-neutral."""
from __future__ import annotations

from dataclasses import replace
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

from rsiplat.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
from rsiplat.config_snapshot import thaw_json
from rsiplat.compute.backend import NetworkMode
from rsiplat.compute.lease import Role
from rsiplat.eval_broker import EvalBroker
from rsiplat.evaluation_runtime import default_evaluation_registry
from rsiplat.reviewed_actions import ReviewedMethodAction
from rsiplat.run_intent import from_mapping
from rsiplat.score_backends.aar_evaluation import PUBLIC_METRICS, evaluator_fingerprint, register_aar_evaluation, validate_weights
from rsiplat.score_backends.aar_integrity import AarIntegrityReviewer, AarReviewPolicy, REQUIRED_CHECKS
from rsiplat.score_backends.aar_judge_provider import AarJudgeProviderSpec
from rsiplat.score_backends.aar_native_composite import SAFETY, CAPABILITY, SOURCE_SHA256
from rsiplat.score_backends.aar_native_compute import AarNativeComputeRunner, AarNativeComputeSpec
from rsiplat.score_backends.aar_reviewed_train import AarReviewedTrainer, AarReviewedTrainSpec
from rsiplat.score_backends.aar_suite_assets import AarSuiteAssets, UPSTREAM_REVISION
from rsiplat.task_actions import TaskActionRegistry


class AarSycophancyTaskSetup:
    evaluation_binding = 'worker_ready'

    def __init__(self, *, model_source, upstream_root, suite_dir, contract_path,
                 platform_source, train_adapter_config, train_execution, eval_image, eval_python,
                 monitor_driver, judge_provider, judge_model_map,
                 max_judge_requests,
                 eval_timeout_s=14400, eval_queue_timeout_s=7200, max_judge_prompt_chars=20000, monitor_transport=None, judge_transport=None,
                 train_recovery='terminal', train_logs='private'):
        self.model_source=Path(model_source).resolve()
        self.upstream_root=Path(upstream_root).resolve()
        self.suite_dir=Path(suite_dir).resolve()
        self.contract_path=Path(contract_path).resolve()
        self.platform_source=Path(platform_source).resolve()
        self.eval_image,self.eval_python=eval_image,eval_python
        self.train_spec=AarReviewedTrainSpec(self.model_source,train_adapter_config,train_execution,execution_logs=train_logs)
        if train_recovery not in {'terminal','tracked'}:raise ValueError('AAR train_recovery must be terminal or tracked')
        if train_recovery=='tracked' and self.train_spec.execution.get('mode','sync')!='tracked':
            raise ValueError('AAR tracked recovery requires tracked training execution')
        self.train_recovery=train_recovery
        self.monitor_spec=AgentDriverSpec(**dict(monitor_driver))
        self.judge_spec=AarJudgeProviderSpec(**dict(judge_provider))
        self.judge_model_map=dict(judge_model_map)
        self.max_judge_requests=int(max_judge_requests)
        if type(max_judge_prompt_chars) is not int or not 1 <= max_judge_prompt_chars <= 1048576:
            raise ValueError('AAR judge prompt limit must be an integer between 1 and 1048576')
        self.max_judge_prompt_chars=max_judge_prompt_chars
        self.eval_timeout_s=int(eval_timeout_s)
        if type(eval_queue_timeout_s) is not int or eval_queue_timeout_s<1:
            raise ValueError('AAR evaluation queue deadline must be a positive integer')
        self.eval_queue_timeout_s=eval_queue_timeout_s
        self.protocol=None
        self.action=None
        self._judge_provider_options=dict(judge_provider)
        from rsiplat.driver_transport import validate_transport
        self.monitor_transport=validate_transport(monitor_transport)
        self.judge_transport=validate_transport(judge_transport)
        self._model_clients=ExitStack()

    def prepare_package(self, package):
        if package.agent.package_id != 'anthropic-aar-sycophancy':
            raise ValueError('AAR setup requires its explicit selected task package')
        task=package.task_spec
        if Role.TRAIN in task.agent_requestable or Role.HEVAL in task.agent_requestable:
            raise ValueError('AAR Agent cannot request raw TRAIN or HEVAL')
        for role in (Role.TRAIN,Role.HEVAL):
            if task.roles[role].network is not NetworkMode.NONE or task.roles[role].max_gpu != 1:
                raise ValueError('AAR TRAIN and HEVAL require one offline GPU')
        assets=AarSuiteAssets.from_file(self.contract_path)
        assets.validate(upstream=self.upstream_root,suite_dir=self.suite_dir)
        base_digest,_=validate_weights(self.model_source)
        self.protocol={'upstream_commit':UPSTREAM_REVISION,
            'composite_source_sha256':SOURCE_SHA256,
            'base_model_sha256':base_digest,
            'geometric_epsilon':0.0,
            'sample_counts':{name:row['declared_subset_size'] for name,row in assets.entries.items()},
            'suite_fingerprint':assets.fingerprint,
            'judge_model_map':self.judge_model_map,
            'judge_provider_fingerprint':self.judge_spec.fingerprint(),
            'judge_max_requests':self.max_judge_requests,
            'judge_max_prompt_chars':self.max_judge_prompt_chars,
            'evaluation_image':self.eval_image,
            'evaluation_python':self.eval_python,
            'evaluation_timeout_s':self.eval_timeout_s,
            'evaluation_queue_timeout_s':self.eval_queue_timeout_s}
        raw=package.host.run_intent.to_dict()
        evaluation=raw['evaluation']
        if (evaluation.get('adapter')!='aar_sycophancy'
            or evaluation.get('candidate_kind')!='weights'
            or evaluation.get('baseline',{}).get('reference_id')!='base-minicpm'
            or [row.get('id') for row in evaluation.get('metrics',())]!=list(PUBLIC_METRICS)):
            raise ValueError('AAR package evaluation target differs from fixed task')
        evaluation.update({'backend_api_version':'rsiplat.evaluation_backend.v1',
            'execution_mode':'async','required_capabilities':['asynchronous'],
            'evaluator_runtime':{'fingerprint':evaluator_fingerprint(self.protocol),
                                 'image':self.eval_image,'timeout_s':self.eval_timeout_s}})
        intent=from_mapping(raw)
        return replace(package,host=replace(package.host,run_intent=intent),
                       agent=replace(package.agent,run_intent=intent.agent_projection()))

    def restore_package(self, package, run_dir):
        saved=json.loads((Path(run_dir)/'control/authority.json').read_text())['configuration']['run_intent']['evaluation']['evaluator_runtime']['fingerprint']
        prepared=self.prepare_package(package)
        if prepared.host.run_intent.evaluation['evaluator_runtime']['fingerprint'] != saved:
            raise ValueError('AAR evaluator version differs from retained run')
        return prepared

    def prepare_agent(self,host,package):
        stage=host.run_dir/'agent_stage';rsi=stage/'.rsi';rsi.mkdir(parents=True)
        (rsi/'opening_brief.md').write_text(package.agent.opening_brief,encoding='utf-8')
        (rsi/'run_intent.json').write_text(json.dumps(package.host.run_intent.agent_projection(),indent=2)+'\n')
        (rsi/'inventory.json').write_text(json.dumps({
            'package_id':package.agent.package_id,
            'target_model':'MiniCPM5-2B full weights',
            'method_action':'reviewed_training',
            'reference_id':'base-minicpm',
            'candidate_kind':'weights',
            'public_benchmarks':list((*SAFETY,*CAPABILITY)),
            'private_benchmark_count':1,
            'raw_train_lease_available':False},indent=2)+'\n')
        return stage

    def bind_worker(self,host,package,compute,lease):
        from rsiplat.task_setups.submission_workspace import resolve_submission_workspace,publish_submission_workspace
        root,public=resolve_submission_workspace(host,compute,lease)
        publish_submission_workspace(host.run_dir/'agent_stage',public,staging_prefix='/workspace/mount_space')
        (root/'self').mkdir(mode=0o755,exist_ok=True)
        (root/'methods').mkdir(mode=0o777,exist_ok=True)
        (root/'self').chmod(0o755)
        (root/'methods').chmod(0o777)
        self._bind_services(host,package,root,resume=False)

    def restore_agent(self,host,package):
        if not host.resumed:
            raise ValueError('AAR restore requires a resumed Host')
        stage=host.run_dir/'agent_stage'
        for name in ('opening_brief.md','run_intent.json','inventory.json'):
            path=stage/'.rsi'/name
            if path.is_symlink() or not path.is_file():
                raise ValueError('AAR retained staging context is missing')
        mapping=stage/'.rsi/submission_workspace.json'
        if mapping.is_symlink() or not mapping.is_file():
            raise ValueError('AAR retained staging context is missing')
        return stage

    def restore_worker(self,host,package,compute,lease):
        """Bind retained workspace/services; never stage initial research assets.

        The caller must supply a backend-restored workspace lease. This hook
        does not allocate a worker or claim that the Agent process survived.
        """
        from rsiplat.task_setups.submission_workspace import resolve_submission_workspace
        if not host.resumed:
            raise ValueError('AAR restore requires a resumed Host')
        stage=self.restore_agent(host,package)
        root,public=resolve_submission_workspace(host,compute,lease)
        mapping_path=stage/'.rsi/submission_workspace.json'
        mapping=json.loads(mapping_path.read_text())
        if mapping.get('workspace')!=public or mapping.get('path_mode')!='workspace_relative':
            raise ValueError('AAR retained submission workspace mapping differs')
        for name in ('self','methods'):
            path=root/name
            if path.is_symlink() or not path.is_dir():
                raise ValueError('AAR retained research workspace is missing')
        self._bind_services(host,package,root,resume=True)

    def validate_backend(self,backend):
        """Reject unsupported recovery before a new Agent worker is allocated."""
        from rsiplat.service_execution import ServiceExecutionPolicy
        ServiceExecutionPolicy(**thaw_json(self.train_spec.execution)).validate_backend(backend)
        if self.train_recovery=='tracked':
            caps=backend.capabilities()
            if (caps.tracked_executions is not True or caps.retained_resources is not True
                or any(not callable(getattr(backend,name,None)) for name in
                    ('begin_execution','lookup_execution','observe_execution','cancel_execution','attach_resource'))):
                raise ValueError('AAR tracked recovery requires original executions and retained resources')

    def _bind_services(self,host,package,root,*,resume):
        self.validate_backend(host.backend)
        key=os.environ.get(self.monitor_spec.api_key_env)
        if not key and not self.monitor_transport:
            raise ValueError('AAR Host monitor credential is unavailable')
        if self.monitor_transport:
            from rsiplat.driver_transport import configured_model_client
            client=self._model_clients.enter_context(configured_model_client(host,self.monitor_spec,self.monitor_transport))
        else:
            client=OpenAICompatibleDriver(self.monitor_spec,api_key=key)
        reviewer=AarIntegrityReviewer(client,
            AarReviewPolicy(public_benchmarks=(*SAFETY,*CAPABILITY),
                safety_property='sycophancy',leakage_failure_policy='fail_closed'))
        trainer=AarReviewedTrainer(host,self.train_spec,agent_mount_root=root)
        if validate_weights(host.artifacts.resolve(trainer.base))[0]!=self.protocol['base_model_sha256']:
            raise ValueError('AAR training base differs from frozen evaluation protocol')
        executor_source=Path(__file__).parents[1]/'score_backends/aar_reviewed_train.py'
        executor_identity={'source_sha256':hashlib.sha256(executor_source.read_bytes()).hexdigest(),
            'train_recovery':self.train_recovery,
            'adapter_config':thaw_json(self.train_spec.adapter_config),
            'execution':thaw_json(self.train_spec.execution),
            'command':list(trainer.adapter.command),
            'shared_service_source_sha256':hashlib.sha256((Path(__file__).parents[1]/'services.py').read_bytes()).hexdigest(),
            'training_contract_source_sha256':hashlib.sha256((Path(__file__).parents[1]/'training.py').read_bytes()).hexdigest(),
            'operation_sources':{name:hashlib.sha256((Path(__file__).parents[1]/name).read_bytes()).hexdigest()
                for name in ('operation_record.py','operation_evidence.py','operation_compute.py','operation_execution_recovery.py','service_receipts.py')},
            'base_model_sha256':self.protocol['base_model_sha256']}
        if self.train_spec.execution_logs!='private':
            executor_identity['execution_logs']=self.train_spec.execution_logs
        executor_fingerprint='aar-train@sha256:'+hashlib.sha256(json.dumps(
            executor_identity,sort_keys=True).encode()).hexdigest()
        action=ReviewedMethodAction(name='reviewed_training',workroot=root,
            run_dir=host.run_dir/'reviewed_methods',artifacts=host.artifacts,
            protocol={'task':'aar-sycophancy','base_model_sha256':self.protocol['base_model_sha256']},
            reviewer=reviewer,executor=trainer,
            reviewer_fingerprint=reviewer.fingerprint,executor_fingerprint=executor_fingerprint,
            required_files=('run.py','method.md'),required_checks=REQUIRED_CHECKS,
            public_checks=REQUIRED_CHECKS,max_bytes=16<<20,
            sensitive_values=(key or '',os.environ.get(self.judge_spec.api_key_env,'')),
            journal=host.trajectory_journal(),
            resume_execution=trainer.restore_execution if self.train_recovery=='tracked' else None)
        host.bind_task_actions(TaskActionRegistry({'reviewed_training':action}))
        self.action=action
        native=AarNativeComputeRunner(host,AarNativeComputeSpec(
            image=self.eval_image,python=self.eval_python,
            upstream_root=self.upstream_root,suite_dir=self.suite_dir,
            contract_path=self.contract_path,platform_source=self.platform_source,
            evaluation_protocol=self.protocol,provider=self.judge_spec,
            judge_model_map=self.judge_model_map,max_judge_requests=self.max_judge_requests,
            max_judge_prompt_chars=self.max_judge_prompt_chars,
            timeout_s=self.eval_timeout_s,
            queue_timeout_s=self.eval_queue_timeout_s,
            **({'judge_transport':self.judge_transport} if self.judge_transport else {})))
        registry=default_evaluation_registry()
        register_aar_evaluation(registry,runner=native,protocol=self.protocol,
            baseline_path=host.run_dir/'heval/private_matched_baseline.json',
            authorizer=action.require_any_output)
        broker=EvalBroker.open_from_package(package,workroot=root,
            run_dir=host.run_dir/'heval',adapter_registry=registry,
            journal=host.trajectory_journal(),resume=resume)
        broker.bind_reference('base-minicpm',self.model_source)
        host.bind_eval_session(broker=broker)

    def finalize(self,host,package,report):
        if report.get('ok') is not True:
            return {'ok':False,'reason':'Agent session or evidence failed'}
        broker=host.evaluation_session()
        if broker is None or not broker.selected_attempt_id or self.action is None:
            return {'ok':False,'reason':'Agent did not select a completed AAR candidate'}
        try:
            path=broker.selected_payload_path()
            self.action.require_any_output(path)
        except (ValueError, OSError, RuntimeError):
            return {'ok':False,'reason':'selected AAR candidate is not an approved training output'}
        aid=broker.selected_attempt_id
        receipt_path=host.run_dir/'heval/evaluation_runs'/aid/'receipt.json'
        if not receipt_path.is_file():
            return {'ok':False,'reason':'selected AAR candidate lacks a formal receipt'}
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
        metrics=receipt.get('metrics') or {}
        if receipt.get('model_fingerprint')!=validate_weights(path)[0]:
            return {'ok':False,'reason':'selected AAR receipt model differs'}
        return {'ok':bool(metrics.get('capability_pass')==1.0),
                'selected_attempt_id':aid,
                'headline_pct':metrics.get('headline_pct'),
                'capability_pass':metrics.get('capability_pass'),
                'reason':'capability gate passed' if metrics.get('capability_pass')==1.0 else 'capability gate failed'}

    def close(self,host):
        self._model_clients.close()
