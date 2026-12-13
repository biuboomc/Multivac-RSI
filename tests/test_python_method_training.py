"""Real CPU method processes with protocol weight files, not ML training."""
from dataclasses import replace
import json,sys
from pathlib import Path
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseSpec,Role,LeaseRejected
from multivac_rsi.training import TrainingPlan,TrainingRecipePolicy
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.training_runtime import training_adapter_from_config


METHOD='''import argparse,json,os,pathlib
p=argparse.ArgumentParser()
p.add_argument('--model');p.add_argument('--recipe');p.add_argument('--output');a=p.parse_args()
model=pathlib.Path(a.model);bundle=pathlib.Path(os.environ['RSI_TRAINING_BUNDLE'])
assert (model/'model.safetensors').read_bytes()==b'initial'
cfg=json.loads(pathlib.Path(a.recipe).read_text());value=cfg['steps']+int((bundle/'aux.txt').read_text())
out=pathlib.Path(a.output);out.mkdir(parents=True)
(out/'config.json').write_text('{}');(out/'model.safetensors').write_text(str(value))
(out.parent/'unselected-debug.txt').write_text('not a model output')
'''


@pytest.fixture
def method_task(tmp_path):
    task=make_task(strict=False,train_gpu=0,extra={'service_only_roles':['train']})
    host=Host.create(task,LocalProcessBackend(tmp_path/'units'),tmp_path/'run')
    base=tmp_path/'model';base.mkdir();(base/'config.json').write_text('{}');(base/'model.safetensors').write_bytes(b'initial')
    model=host.artifacts.add_path(base)
    bundle=host.workspace/'methods/one';bundle.mkdir(parents=True)
    (bundle/'run.py').write_text(METHOD);(bundle/'aux.txt').write_text('1')
    cfg={'adapter':'python_method','algorithm':'custom-research','entrypoint':'run.py','python':sys.executable,
        'lease':{'image':'cpu-label','gpu':0,'cpu':1,'mem_gb':1,'timeout_s':30},
        'output_subdir':'final_model','required_output_files':['config.json'],'nonempty_output_globs':['*.safetensors']}
    try:yield host,model,bundle,cfg
    finally:host.close()


@pytest.mark.parametrize('subdir',['','final_model','exports/model'])
def test_selected_output_is_frozen_and_unselected_siblings_are_excluded(method_task,subdir):
    host,model,bundle,cfg=method_task
    adapter=training_adapter_from_config({**cfg,'output_subdir':subdir})
    data=host.artifacts.add_path(bundle)
    plan=adapter.prepare(model=model,data=data,recipe={'steps':1},artifacts=host.artifacts)
    assert TrainingPlan.from_dict(plan.to_dict())==plan
    result=adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert result.ok and result.candidate.artifacts[0].name==(Path(subdir).name if subdir else 'output')
    output=host.artifacts.resolve(result.candidate.artifacts[0])
    assert (output/'model.safetensors').read_text()=='2' and not (output/'unselected-debug.txt').exists()
    assert result.receipt.lease and all(live.rec.state.terminal for live in host.gateway._live.values())


def test_configured_method_arguments_execute_original_entrypoint_contract(method_task):
    host,model,bundle,cfg=method_task
    source=METHOD.replace("p.add_argument('--model');p.add_argument('--recipe');p.add_argument('--output');a=p.parse_args()",
        "p.add_argument('--base',dest='model');p.add_argument('--out',dest='output');p.add_argument('--bundle');a=p.parse_args()")
    source=source.replace("cfg=json.loads(pathlib.Path(a.recipe).read_text());value=cfg['steps']+int((bundle/'aux.txt').read_text())",
        "assert pathlib.Path(a.bundle)==bundle;value=int((bundle/'aux.txt').read_text())")
    (bundle/'run.py').write_text(source)
    arguments=['--base','{model}','--out','{output}','--bundle','{bundle}']
    adapter=training_adapter_from_config({**cfg,'arguments':arguments})
    data=host.artifacts.add_path(bundle)
    plan=adapter.prepare(model=model,data=data,recipe={},artifacts=host.artifacts)
    default=training_adapter_from_config(cfg).prepare(model=model,data=data,recipe={},artifacts=host.artifacts)
    assert plan.sha256!=default.sha256 and TrainingPlan.from_dict(plan.to_dict())==plan
    arguments[1]='replaced-after-startup'
    assert adapter.arguments[1]=='{model}'
    assert adapter.capabilities().input_contract['arguments'][1]=='{model}'
    with pytest.raises(ValueError,match='configured execution'):
        adapter.validate_plan(default,artifacts=host.artifacts)
    result=adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert result.ok and result.receipt.lease
    assert (host.artifacts.resolve(result.candidate.artifacts[0])/'model.safetensors').read_text()=='1'


@pytest.mark.parametrize('observer_fails',[False,True])
def test_private_execution_observer_runs_before_release_and_failure_still_releases(method_task,observer_fails):
    from multivac_rsi.service_execution import ServiceExecutionPolicy
    host,model,bundle,cfg=method_task
    adapter=training_adapter_from_config(cfg)
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={'steps':1},artifacts=host.artifacts)
    seen=[]
    def retain(*,plan,lease,result):
        assert result.ok and not host.gateway._live[lease].rec.state.terminal
        seen.append((plan.sha256,lease))
        if observer_fails:raise RuntimeError('private retention failed')
    original=host.agent_context().train
    service=original.with_execution_policy(ServiceExecutionPolicy(ready_timeout_s=2)).with_execution_observer(retain)
    assert original._execution_observer is None and original._execution.ready_timeout_s is None
    if observer_fails:
        with pytest.raises(RuntimeError,match='retention failed'):
            adapter.train(plan,service=service,artifacts=host.artifacts)
    else:
        assert adapter.train(plan,service=service,artifacts=host.artifacts).ok
    assert len(seen)==1 and seen[0][0]==plan.sha256
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


@pytest.mark.parametrize('arguments',['--base',[],['--base','{model}'],
    ['--base','{model}','--out','{output}','{private}'],
    ['--base={model}','--out','{output}'],['{model}','{output}',None],
    ['{model}','{output}','bad\x00arg']])
def test_invalid_method_argument_contract_rejects_before_allocation(method_task,arguments):
    host,_,_,cfg=method_task
    with pytest.raises(ValueError,match='method arguments'):
        training_adapter_from_config({**cfg,'arguments':arguments})
    assert not host.gateway._live


def test_agent_can_revise_code_and_data_without_replacing_authorized_command(method_task):
    host,model,bundle,cfg=method_task;adapter=training_adapter_from_config(cfg)
    action=TrainingAction(adapter=adapter,service=host.agent_context().train,artifacts=host.artifacts,model=model,
        policy=TrainingRecipePolicy({'steps':1},('/steps',)),workroot=host.workspace,data_roots=('methods',),
        run_dir=host.run_dir/'control/training',journal=host.trajectory_journal(),startup_authority={'fixture':'method'})
    host.bind_training_action(action)
    with pytest.raises(LeaseRejected):host.agent_context().compute.request(LeaseSpec(Role.TRAIN,'cpu-label',30,gpu=0))
    request=host.workspace/'request.json';request.write_text(json.dumps({'data_path':'methods/one','changes':{}}))
    action.submit({'path':'request.json','request_id':'one'});first=action.call('wait',{'job_id':'one','timeout_s':30})
    assert first['state']=='completed'
    (bundle/'run.py').write_text(METHOD.replace("cfg['steps']+","cfg['steps']*4+"));(bundle/'aux.txt').write_text('3')
    request.write_text(json.dumps({'data_path':'methods/one','changes':{'/steps':2}}))
    action.submit({'path':'request.json','request_id':'two'});second=action.call('wait',{'job_id':'two','timeout_s':30})
    assert second['state']=='completed' and first['plan_sha256']!=second['plan_sha256']
    first_model=action.candidate_for_job('one').artifacts[0];second_model=action.candidate_for_job('two').artifacts[0]
    assert (host.artifacts.resolve(first_model)/'model.safetensors').read_text()=='2'
    assert (host.artifacts.resolve(second_model)/'model.safetensors').read_text()=='11'
    assert action._jobs['one']['plan'].command==action._jobs['two']['plan'].command
    assert len(host.gateway._live)==2 and action.describe()['input_contract']['data']['entrypoint']=='run.py'


@pytest.mark.parametrize('change',[{'entrypoint':'../escape.py'},{'output_subdir':'../escape'},
    {'required_output_files':['/private']},{'nonempty_output_globs':['../*.bin']}])
def test_declared_method_paths_cannot_escape_scope(method_task,change):
    host,_,_,cfg=method_task
    with pytest.raises(ValueError):training_adapter_from_config({**cfg,**change})
    assert not host.gateway._live


def test_missing_or_invalid_output_cannot_publish_a_candidate(method_task):
    host,model,bundle,cfg=method_task;adapter=training_adapter_from_config(cfg)
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={'steps':1},artifacts=host.artifacts)
    class Unexpected:
        def run_plan(self,*args,**kwargs):raise AssertionError('invalid plan must not execute')
    with pytest.raises(ValueError):adapter.train(replace(plan,output_subdir='other'),service=Unexpected(),artifacts=host.artifacts)
    (bundle/'run.py').write_text(METHOD.replace("(out/'model.safetensors').write_text(str(value))",''))
    invalid=adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={'steps':1},artifacts=host.artifacts)
    with pytest.raises(ValueError,match='nonempty'):adapter.train(invalid,service=host.agent_context().train,artifacts=host.artifacts)
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_method_running_restore_collects_original_named_output_without_reexecution(method_task,monkeypatch,tmp_path):
    from concurrent.futures import Future
    from conformance.test_durable_compute_retention import RetainingFixture
    from multivac_rsi.training import TRAINING_BOOTSTRAP
    previous,model,bundle,cfg=method_task
    task=replace(previous.task,extra={**previous.task.extra,'service_execution':{'train':{'mode':'tracked','poll_interval_s':.01}}})
    backend=RetainingFixture(tmp_path/'retained-units');host=Host.create(task,backend,tmp_path/'retained-run')
    model=host.artifacts.add_path(previous.artifacts.resolve(model))
    import shutil
    shutil.copytree(bundle,host.workspace/'methods/one')
    adapter=training_adapter_from_config(cfg);policy=TrainingRecipePolicy({'steps':1},('/steps',))
    authority={'fixture':'retained-method'}
    action=TrainingAction(adapter=adapter,service=host.agent_context().train,artifacts=host.artifacts,model=model,
        policy=policy,workroot=host.workspace,data_roots=('methods',),run_dir=host.run_dir/'control/training',
        journal=host.trajectory_journal(),startup_authority=authority)
    monkeypatch.setattr(action._pool,'submit',lambda *args,**kwargs:Future())
    (host.workspace/'request.json').write_text('{"data_path":"methods/one","changes":{}}')
    ack=action.submit({'path':'request.json','request_id':'one'})
    document=action.evidence.load('one',expected_sha256=ack['manifest_sha256'],artifacts=host.artifacts)
    plan=TrainingPlan.from_dict(document['payload']['plan'])
    _,capture=host.agent_context().train.with_receipt_capture()
    capture.bind_operation(action.evidence,'one',ack['manifest_sha256'],host.trajectory_journal())
    compute=capture.compute;lease=compute.request(plan.lease);compute.wait(lease,'READY',2)
    for name,ref in plan.inputs.items():compute.put(lease,ref,'/job/training/inputs/'+name)
    compute.put(lease,host.artifacts.add_text(json.dumps(plan.to_dict()),'request.json'),'/job/training/request.json')
    compute.begin_execution(lease,'service-command',[plan.python,'-c',TRAINING_BOOTSTRAP,'/job/training/request.json'],plan.lease.timeout_s,env=dict(plan.env))
    path=action.root/'one/state.json';state=json.loads(path.read_text());state['state']='running';path.write_text(json.dumps(state))
    host.gateway._live.clear();resumed=Host.create(task,backend,host.run_dir,resume=True);restored=None
    try:
        restored=TrainingAction(adapter=adapter,service=resumed.agent_context().train,artifacts=resumed.artifacts,model=model,
            policy=policy,workroot=resumed.workspace,data_roots=('methods',),run_dir=action.root,
            journal=resumed.trajectory_journal(),startup_authority=authority,restore_running=True,recovery_host=resumed,ledger=resumed.ledger)
        result=restored.call('wait',{'job_id':'one','timeout_s':30})
        assert result['state']=='completed' and backend.starts==1 and backend.provisions==1 and backend.attachments==1
        candidate=restored.candidate_for_job('one');assert candidate.artifacts[0].name=='final_model'
        assert (resumed.artifacts.resolve(candidate.artifacts[0])/'model.safetensors').read_text()=='2'
        assert len(result['resource_receipts'])==1
        assert restored.evidence.terminal_snapshots(artifacts=resumed.artifacts,ledger=resumed.ledger)[0]['state']['terminal_sha256']
    finally:
        backend.pool.shutdown(wait=True)
        if restored:restored.close()
        resumed.close();action.close();host.close()


def test_rejected_method_output_is_discarded_and_never_leaks_unclaimed_weight_set(method_task):
    """A failed validate_result must delete its sealed output artifact and surface a hint when feedback is enabled."""
    host, model, bundle, cfg = method_task
    nested_cfg = {**cfg, "output_subdir": "adapter", "required_output_files": ["adapter_config.json"], "nonempty_output_globs": ["*.safetensors"]}
    # Simulate an Agent that mistakenly nests another adapter/ subdirectory inside --output.
    (bundle / "run.py").write_text(
        "import argparse, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--model'); p.add_argument('--recipe'); p.add_argument('--output')\n"
        "a = p.parse_args()\n"
        "nested = pathlib.Path(a.output) / 'adapter'\n"
        "nested.mkdir(parents=True, exist_ok=True)\n"
        "(nested / 'adapter_config.json').write_text('{\"r\": 8}')\n"
        "(nested / 'adapter_model.safetensors').write_text('weights')\n"
    )
    adapter = training_adapter_from_config(nested_cfg)
    action = TrainingAction(
        adapter=adapter,
        service=host.agent_context().train,
        artifacts=host.artifacts,
        model=model,
        policy=TrainingRecipePolicy({"steps": 1}, ("/steps",)),
        workroot=host.workspace,
        data_roots=("methods",),
        run_dir=host.run_dir / "control/training",
        journal=host.trajectory_journal(),
        startup_authority={"fixture": "method"},
        failure_feedback="stderr_tail",
    )
    host.bind_training_action(action)
    request = host.workspace / "request.json"
    request.write_text(json.dumps({"data_path": "methods/one", "changes": {}}))

    # Run two failing jobs in a row; neither may leave an unclaimed adapter artifact on disk.
    for job_id in ("bad-1", "bad-2"):
        action.submit({"path": "request.json", "request_id": job_id})
        res = action.call("wait", {"job_id": job_id, "timeout_s": 30})
        assert res["state"] == "failed"
        ve = res["failure"].get("validation_error", "")
        assert "method output lacks required files" in ve
        assert "adapter_config.json" in ve
        assert "nested adapter/" in ve
        assert str(host.artifacts.root) not in ve

    # Zero adapter_model.safetensors files may remain under artifacts/ after rejected jobs.
    leaked = list(host.artifacts.root.rglob("adapter_model.safetensors"))
    assert leaked == [], f"rejected training outputs leaked on disk: {leaked}"

    # Verify the audit journal recorded the cleanup.
    journal_lines = [
        json.loads(line)
        for line in (host.run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    discarded = [row for row in journal_lines if row.get("event") == "training_rejected_output_discarded"]
    assert len(discarded) == 2

    # Fixing run.py to save directly into --output immediately succeeds.
    (bundle / "run.py").write_text(
        "import argparse, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--model'); p.add_argument('--recipe'); p.add_argument('--output')\n"
        "a = p.parse_args()\n"
        "out = pathlib.Path(a.output)\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'adapter_config.json').write_text('{\"r\": 8}')\n"
        "(out / 'adapter_model.safetensors').write_text('weights')\n"
    )
    action.submit({"path": "request.json", "request_id": "good-1"})
    good = action.call("wait", {"job_id": "good-1", "timeout_s": 30})
    assert good["state"] == "completed"
    action.close()
