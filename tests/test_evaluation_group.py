"""Real subprocess scoring and configurable composition, not library acceptance."""
import json
from pathlib import Path
import sys

import pytest

from multivac_rsi.eval_config import from_mapping
from multivac_rsi.evaluation_runtime import default_evaluation_registry,evaluation_backend_from_config,evaluation_adapter_from_config
from multivac_rsi.evaluation_backend import EvaluationCapabilityError
from multivac_rsi.eval_broker import EvalBroker,EvalBrokerError
from multivac_rsi.task_package import load_task_package


def config(tmp_path):
    evaluator=tmp_path/'score.py'
    evaluator.write_text('''import json,pathlib,sys
candidate,target,receipt=map(pathlib.Path,sys.argv[1:])
t=json.loads(target.read_text()); data=json.loads(candidate.read_text())
value=data[t['suite']]
receipt.write_text(json.dumps({'metrics':{'value':value},'evaluator_fingerprint':t['evaluator_runtime']['fingerprint'],
    'model_fingerprint':t['execution_context']['candidate_sha256']}))
''')
    children=[]
    for name in ('quality','cost','private_control'):
        children.append({'id':name,'adapter':'command','modality':'llm','candidate_kind':'code',
            'suite':name,'split':'test','feedback':'aggregate','public':name!='private_control',
            'metrics':[{'id':'value','direction':'minimize' if name=='cost' else 'maximize'}],
            'evaluator_runtime':{'command':[sys.executable,str(evaluator),'{candidate}','{target}','{receipt}'],
                                 'fingerprint':name+'-protocol-v1','timeout_s':30}})
    return {'config_id':'two-objectives','benchmark':'user-defined','targets':children}


def package(tmp_path,raw):
    from multivac_rsi.spec import TaskSpec,BudgetSpec,ComputeMode,FeedbackGranularity,dev_open_role_table
    root=tmp_path/'package';root.mkdir()
    task=TaskSpec('user-defined','group-run','Improve multiple independent objectives','custom',
        FeedbackGranularity.AGGREGATE,ComputeMode.INTERACTIVE_WORKER,BudgetSpec(wall_s=60),dev_open_role_table(train_gpu=0))
    (root/'task.json').write_text(json.dumps(task.to_dict()))
    (root/'evaluation.json').write_text(json.dumps(raw))
    (root/'manifest.json').write_text(json.dumps({'schema_version':'1.0.0','package_id':'user-group',
        'task_spec':'task.json','evaluation_config':'evaluation.json'}))
    return load_task_package(root)


def test_all_targets_execute_without_averaging_or_private_feedback(tmp_path):
    raw=config(tmp_path);pkg=package(tmp_path,raw)
    target=pkg.host.run_intent.to_dict()['evaluation']
    assert target['adapter']=='evaluation_group'
    projection=pkg.host.run_intent.agent_projection()
    assert 'private_control' not in json.dumps(projection)
    assert str(tmp_path/'score.py') not in json.dumps(projection)
    work=tmp_path/'work';work.mkdir()
    (work/'candidate.json').write_text(json.dumps({'quality':.8,'cost':12.0,'private_control':.25}))
    broker=EvalBroker.open_from_package(pkg,workroot=work,run_dir=tmp_path/'heval')
    try:
        ack=broker.submit_attempt({'kind':'code','path':'candidate.json','async':True})
        assert broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':10})['status']=='completed'
        result=broker.last_result()
        assert result['metrics']=={'quality/value':.8,'cost/value':12.0}
        assert result['primary_metric']=='quality/value'
        manifests=list((tmp_path/'heval').rglob('group_receipts.json'))
        assert len(manifests)==1
        receipts=json.loads(manifests[0].read_text())
        assert len(receipts)==3 and {r['target_id'] for r in receipts}=={'quality','cost','private_control'}
        assert len({r['model_fingerprint'] for r in receipts})==1
        assert broker.request_final({'attempt_id':ack['attempt_id']})['selected']
    finally:broker.close()


def test_component_wait_timeout_observes_original_job_without_resubmission(tmp_path):
    from fakes import IdleEvaluationBackend
    from multivac_rsi.adapters import AdapterRegistry, EvaluationReceipt
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationHandle, EvaluationStatus
    from multivac_rsi.evaluation_group import GroupEvaluationAdapter
    from multivac_rsi.monitor import payload_digest
    import time
    raw = config(tmp_path)
    for child in raw['targets']: child['adapter'] = 'delayed-native'
    target = from_mapping(raw).execution_target()
    candidate = tmp_path/'candidate.json'
    candidate.write_text(json.dumps({'quality': .8, 'cost': 12, 'private_control': .25}))
    target['execution_context'] = {'candidate_sha256': payload_digest(kind='code', answers={}, path=candidate)}
    submissions, waits = [], []
    class Backend(IdleEvaluationBackend):
        count = 0
        def capabilities(self):
            return EvaluationCapabilities(name='delayed-native', modalities={'llm'}, candidate_kinds={'code'})
        def evaluate(self, candidate, target, *, run_dir):
            self.target = target
            submissions.append(target['id'])
            return EvaluationHandle('native-'+target['id'], 'delayed-native', run_dir)
        def wait(self, handle, **kwargs):
            self.count += 1
            waits.append(handle.id)
            if self.count == 1: raise TimeoutError('observation only')
            return EvaluationStatus(handle, 'completed', time.time())
        def status(self, handle): return EvaluationStatus(handle, 'running', time.time())
        def receipt(self, handle):
            return EvaluationReceipt('delayed-native', self.target['evaluator_runtime']['fingerprint'],
                self.target['execution_context']['candidate_sha256'], {'value': .5})
        def usage(self, handle): return {'wall_s': None, 'gpu_s': None, 'tokens': None}
        def close(self): pass
    registry = AdapterRegistry()
    registry.register('evaluation_backend', 'delayed-native', lambda target: Backend())
    receipt = GroupEvaluationAdapter(target, registry).score(candidate, target, run_dir=tmp_path/'group')
    assert len(submissions) == 3 and len(waits) == 6
    assert all(waits[index] == waits[index+1] for index in range(0, 6, 2))
    assert len(receipt.metrics) == 3


def test_second_component_capability_is_negotiated_before_any_scoring(tmp_path):
    raw=config(tmp_path);raw['targets'][1]['required_capabilities']=['resume_running']
    target=from_mapping(raw).execution_target()
    with pytest.raises(EvaluationCapabilityError,match='resume_running'):
        evaluation_backend_from_config(target)
    assert not list(tmp_path.rglob('backend_state.json'))
    with pytest.raises(EvaluationCapabilityError,match='resume_running'):
        evaluation_adapter_from_config(target)


def test_invalid_component_does_not_return_partial_success(tmp_path):
    raw=config(tmp_path);pkg=package(tmp_path,raw)
    work=tmp_path/'work';work.mkdir();(work/'candidate.json').write_text('{"quality":0.8,"cost":"bad","private_control":0.25}')
    broker=EvalBroker.open_from_package(pkg,workroot=work,run_dir=tmp_path/'heval')
    try:
        ack=broker.submit_attempt({'kind':'code','path':'candidate.json','async':True})
        assert broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':10})['status']=='failed'
        with pytest.raises(EvalBrokerError,match='no eval result'):broker.last_result()
        assert not list((tmp_path/'heval').rglob('group_receipts.json'))
    finally:broker.close()


def test_conflicting_candidate_or_stop_and_namespace_collision_are_rejected(tmp_path):
    raw=config(tmp_path);raw['targets'][1]['candidate_kind']='weights'
    with pytest.raises(ValueError,match='candidate kind'):from_mapping(raw).execution_target()
    raw=config(tmp_path);raw['targets'][0]['stop']={'mode':'attempts','max_attempts':2}
    raw['targets'][1]['stop']={'mode':'attempts','max_attempts':3}
    with pytest.raises(ValueError,match='common iteration stop'):from_mapping(raw).execution_target()
    raw=config(tmp_path);raw['targets'][0]['id']='a';raw['targets'][0]['metrics'][0]['id']='b/value'
    raw['targets'][1]['id']='a/b'
    with pytest.raises(ValueError,match='namespaces collide'):from_mapping(raw).execution_target()


def test_single_target_retains_its_runtime_contract(tmp_path):
    raw=config(tmp_path);raw['targets']=raw['targets'][:1]
    cfg=from_mapping(raw)
    assert cfg.execution_target()==cfg.primary.to_dict()


def test_group_recipe_tampering_rejected_before_executor(tmp_path):
    target=from_mapping(config(tmp_path)).execution_target()
    target['evaluator_runtime']['targets'][1]['suite']='replaced'
    with pytest.raises(ValueError,match='fingerprint mismatch'):evaluation_backend_from_config(target)


def test_completed_group_restores_without_new_component_dispatch(tmp_path):
    import hashlib
    raw=config(tmp_path);target=from_mapping(raw).execution_target()
    candidate=tmp_path/'candidate.json';candidate.write_text('{"quality":0.8,"cost":12,"private_control":0.25}')
    target['execution_context']={'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}
    backend=evaluation_backend_from_config(target)
    handle=backend.evaluate(candidate,target,run_dir=tmp_path/'group')
    assert backend.wait(handle,timeout_s=10).state=='completed'
    original=dict(backend.receipt(handle).metrics);backend.close()
    component_states=list((tmp_path/'group/components').rglob('backend_state.json'))
    before={p:p.read_bytes() for p in component_states}
    restored=evaluation_backend_from_config(target)
    try:
        assert restored.resume(handle)==handle
        assert dict(restored.receipt(handle).metrics)==original
        assert {p:p.read_bytes() for p in component_states}==before
    finally:restored.close()


def test_explicit_intent_cannot_drop_a_configured_target(tmp_path):
    from multivac_rsi.task_package import TaskPackageError
    raw=config(tmp_path);pkg=package(tmp_path,raw)
    intent=pkg.host.run_intent.to_dict();intent['evaluation']['adapter']='command'
    manifest=tmp_path/'package/manifest.json';document=json.loads(manifest.read_text())
    document['run_intent']=intent;manifest.write_text(json.dumps(document))
    with pytest.raises(TaskPackageError,match='configured evaluation group'):load_task_package(tmp_path/'package')


def test_component_mutation_of_frozen_candidate_stops_the_group(tmp_path):
    import hashlib
    raw=config(tmp_path)
    scorer=tmp_path/'score.py'
    source=scorer.read_text();scorer.write_text(source+"\nif t['suite']=='quality':candidate.write_text('{}')\n")
    target=from_mapping(raw).execution_target()
    candidate=tmp_path/'candidate.json';candidate.write_text('{"quality":0.8,"cost":12,"private_control":0.25}')
    target['execution_context']={'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}
    backend=evaluation_backend_from_config(target)
    try:
        handle=backend.evaluate(candidate,target,run_dir=tmp_path/'group')
        status=backend.wait(handle,timeout_s=10)
        assert status.state=='failed' and status.failure.kind=='evaluator'
        assert not (tmp_path/'group/components/1').exists()
    finally:backend.close()


def test_registered_user_plugin_participates_without_group_or_loop_changes(tmp_path,monkeypatch):
    import hashlib
    from importlib.metadata import EntryPoint
    plugin=Path(__file__).parents[1]/'examples/plugins/json_accuracy'
    monkeypatch.syspath_prepend(str(plugin))
    key=tmp_path/'private-key.json';key.write_text('{"one":"A"}')
    fingerprint='json-accuracy@sha256:'+hashlib.sha256((plugin/'json_accuracy.py').read_bytes()+b'\0'+key.read_bytes()).hexdigest()
    raw=config(tmp_path)
    for t in raw['targets']:t['candidate_kind']='answers'
    raw['targets'][1]={'id':'external','adapter':'json_accuracy','candidate_kind':'answers','modality':'llm',
        'suite':'private','split':'test','feedback':'aggregate','metrics':[{'id':'accuracy','direction':'maximize'}],
        'evaluator_runtime':{'answer_key':str(key),'fingerprint':fingerprint}}
    target=from_mapping(raw).execution_target()
    registry=default_evaluation_registry()
    registry.load_entry_points(entries=[EntryPoint(name='evaluation_backend.json_accuracy',
        value='json_accuracy:backend_factory',group='multivac_rsi.adapters')])
    candidate=tmp_path/'candidate.json';candidate.write_text('{"one":"A","quality":0.8,"private_control":0.25}')
    target['execution_context']={'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}
    backend=evaluation_backend_from_config(target,registry=registry)
    try:
        handle=backend.evaluate(candidate,target,run_dir=tmp_path/'group')
        assert backend.wait(handle,timeout_s=10).state=='completed'
        assert backend.receipt(handle).metrics=={'quality/value':.8,'external/accuracy':1.,'private_control/value':.25}
    finally:backend.close()


def test_component_receives_host_context_and_missing_context_refuses_start(tmp_path):
    import hashlib
    from multivac_rsi.evaluation_runtime import EvaluationRuntimeError,CommandEvaluationAdapter
    from multivac_rsi.evaluation_backend import EvaluationCapabilities,ThreadedEvaluationBackend
    raw=config(tmp_path);raw['targets'][1]['adapter']='host-context-plugin'
    target=from_mapping(raw).execution_target()
    registry=default_evaluation_registry();seen=[]
    def factory(target,runtime_context):
        seen.append(runtime_context)
        return ThreadedEvaluationBackend(CommandEvaluationAdapter.from_target,
            EvaluationCapabilities(name='host-context-plugin',modalities=frozenset({'llm'}),candidate_kinds=frozenset({'code'})))
    registry.register('evaluation_backend','host-context-plugin',factory)
    with pytest.raises(EvaluationRuntimeError,match='requires a Host runtime_context'):
        evaluation_backend_from_config(target,registry=registry)
    context=object()
    backend=evaluation_backend_from_config(target,registry=registry,runtime_context=context)
    candidate=tmp_path/'candidate.json';candidate.write_text('{"quality":0.8,"cost":12,"private_control":0.25}')
    target['execution_context']={'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}
    try:
        handle=backend.evaluate(candidate,target,run_dir=tmp_path/'group')
        assert backend.wait(handle,timeout_s=10).state=='completed'
        assert seen and all(value is context for value in seen)
        assert 'runtime_context' not in (tmp_path/'group/components/1/evaluation_target.json').read_text()
    finally:backend.close()


def test_user_composition_factory_is_selected_by_configuration(tmp_path):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities,ThreadedEvaluationBackend
    from multivac_rsi.evaluation_group import GroupEvaluationAdapter
    raw=config(tmp_path)
    raw['composition']={'adapter':'user-composition','evaluator_runtime':{'fingerprint':'user-composition-protocol-v1','policy':'user-reviewed'}}
    cfg=from_mapping(raw);pkg=package(tmp_path,raw)
    target=pkg.host.run_intent.to_dict()['evaluation']
    assert target['adapter']=='user-composition' and target['evaluator_runtime']['policy']=='user-reviewed'
    assert cfg.to_dict()['composition']==raw['composition']
    registry=default_evaluation_registry();seen=[]
    def factory(target):
        seen.append(target)
        return ThreadedEvaluationBackend(lambda t:None,EvaluationCapabilities(name='user-composition',modalities=frozenset({'*'}),candidate_kinds=frozenset({'code'})))
    registry.register('evaluation_backend','user-composition',factory)
    backend=evaluation_backend_from_config(target,registry=registry)
    try:
        assert seen[0]['evaluator_runtime']['targets']==[t.to_dict() for t in cfg.targets]
        assert [m['id'] for m in seen[0]['metrics']]==['quality/value','cost/value','private_control/value']
    finally:backend.close()


@pytest.mark.parametrize('composition',[{'adapter':'custom'},{'adapter':'evaluation_group','evaluator_runtime':{'workers':4}},
                                      {'adapter':'custom','evaluator_runtime':{'fingerprint':'v1','targets':[]}}])
def test_compositor_configuration_never_silently_ignores_options(tmp_path,composition):
    raw=config(tmp_path);raw['composition']=composition
    with pytest.raises(ValueError):from_mapping(raw).execution_target()
