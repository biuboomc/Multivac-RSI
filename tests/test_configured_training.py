"""Training protocol fixtures on real CPU leases; no actual LlamaFactory training."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.host import Host
from multivac_rsi.spec import TaskSpec, ComputeMode, dev_open_role_table, BudgetSpec, FeedbackGranularity
from multivac_rsi.training import TrainingPlan
from multivac_rsi.training_runtime import training_adapter_from_config


@pytest.fixture
def prepared(tmp_path,request):
    task=TaskSpec(task_id='training-protocol',run_id='training-protocol',goal='Validate a training request',
        domain='training-protocol',feedback=FeedbackGranularity.AGGREGATE,budget=BudgetSpec(wall_s=300,gpu_s=0,llm_tokens=0),
        compute_mode=ComputeMode.INTERACTIVE_WORKER,roles=dev_open_role_table(train_gpu=0),isolation_label='dev-open',
        extra=getattr(request,'param',{}))
    host=Host.create(task,LocalProcessBackend(tmp_path/'units'),tmp_path/'run')
    model=tmp_path/'model';model.mkdir();(model/'config.json').write_text('{}');(model/'model.safetensors').write_bytes(b'base')
    data=tmp_path/'data';data.mkdir();(data/'dataset_info.json').write_text(json.dumps({'train':{'file_name':'train.json'}}))
    (data/'train.json').write_text(json.dumps([{'instruction':'x','output':'y'}]))
    fixture=tmp_path/'fixture';fixture.mkdir()
    metadata=fixture/'llamafactory-1.0.dist-info';metadata.mkdir()
    (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: llamafactory\nVersion: 1.0\n')
    script=fixture/'train.py'
    script.write_text('''import json,pathlib,sys
recipe=json.loads(pathlib.Path(sys.argv[1]).read_text())
assert pathlib.Path(sys.argv[1]).suffix=='.json'
assert (pathlib.Path(recipe['model_name_or_path'])/'model.safetensors').read_bytes()==b'base'
assert (pathlib.Path(recipe['dataset_dir'])/'dataset_info.json').is_file()
output=pathlib.Path(recipe['output_dir']);output.mkdir()
(output/'config.json').write_text('{}')
(output/'model.safetensors').write_bytes(b'protocol-produced-weights')
''',encoding='utf-8')
    (fixture/'llamafactory').mkdir()
    (fixture/'llamafactory/__init__.py').write_text('')
    (fixture/'llamafactory/cli.py').write_text('''import pathlib,runpy,sys
assert sys.argv[1]=='train'
script=pathlib.Path(__file__).parent.parent/'train.py'
sys.argv=[str(script),sys.argv[2]]
runpy.run_path(str(script),run_name='__main__')
''')
    store=host.artifacts
    refs={'model':store.add_path(model),'data':store.add_path(data),'fixture':store.add_path(fixture)}
    # The fixture is explicit test code, never installed in the product registry.
    adapter=training_adapter_from_config({'adapter':'llamafactory','version':'1.0',
        'lease':{'image':'cpu-label','gpu':0,'cpu':1,'mem_gb':1,'timeout_s':30},
        'env':{'PYTHONPATH':'{input:fixture}'},'required_algorithms':['sft','dpo']})
    try:yield host,adapter,refs,script
    finally:host.close()


def plan_for(host,adapter,refs,stage='sft',direct=False):
    plan=adapter.prepare(model=refs['model'],data=refs['data'],recipe={'stage':stage,'dataset':'train','finetuning_type':'full'},artifacts=host.artifacts)
    # This test chooses a controlled CLI executable whose path is a file input.
    if direct:
        script=host.artifacts.add_path(Path(host.artifacts.resolve(refs['fixture']))/'train.py')
        return replace(plan,inputs={**plan.input_refs(),'fixture':refs['fixture'],'script':script},
                       command=('python3','{input:script}','{config:recipe}'))
    return replace(plan,inputs={**plan.input_refs(),'fixture':refs['fixture']})


def test_collection_observer_runs_after_artifact_collection_before_release(prepared):
    from multivac_rsi.services import TrainService
    from multivac_rsi.budget import LedgerKind
    host,adapter,refs,_=prepared
    plan=plan_for(host,adapter,refs)
    observed=[]
    def checkpoint(**kw):
        assert kw['plan'].sha256==plan.sha256 and kw['result'].ok
        assert host.artifacts.resolve(kw['candidate'].artifacts[0]).is_dir()
        assert not any(entry.ref==str(kw['lease']) and entry.kind in {LedgerKind.LEASE,LedgerKind.INFRA_FAILURE} for entry in host.ledger)
        observed.append(str(kw['lease']))
    result=adapter.train(plan,service=TrainService(host.host_compute(),host.artifacts,host.task).with_collection_observer(checkpoint),artifacts=host.artifacts)
    assert result.ok and observed==[str(result.receipt.lease)]


@pytest.mark.parametrize('stage',['sft','dpo'])
def test_frozen_plan_executes_actual_cpu_process_and_collects_artifact(prepared,stage):
    host,adapter,refs,_=prepared
    plan=plan_for(host,adapter,refs,stage)
    service=host.agent_context().train
    result=adapter.train(plan,service=service,artifacts=host.artifacts)
    assert result.ok
    assert result.candidate.meta['training_plan_sha256']==plan.sha256
    assert result.candidate.base_ref==refs['model'].sha256
    assert (host.artifacts.resolve(result.candidate.artifacts[0])/'model.safetensors').read_bytes()==b'protocol-produced-weights'
    assert result.receipt.role is Role.TRAIN and result.receipt.usage.wall_s>0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_plan_has_immutable_inputs_and_recipe_authority(prepared):
    host,adapter,refs,_=prepared
    recipe={'stage':'sft','dataset':'train','finetuning_type':'full','optim_args':{'value':1}}
    plan=adapter.prepare(model=refs['model'],data=refs['data'],recipe=recipe,artifacts=host.artifacts)
    original=plan.sha256;recipe['optim_args']['value']=9
    assert plan.sha256==original
    with pytest.raises(TypeError):plan.inputs['new']=refs['data']
    assert json.loads(host.artifacts.read_text(plan.inputs['recipe']))['optim_args']['value']==1


# ``finetuning_type: lora`` is no longer among these: it is a supported output
# contract, and tests/test_self_lora_training.py holds it to that one. What is
# still refused is a tuning type with no validated output contract at all.
@pytest.mark.parametrize('change',[{'model_name_or_path':'other'},{'output_dir':'other'},
    {'dataset':'missing'},{'stage':'unsupported'},{'finetuning_type':'freeze'}])
def test_invalid_or_rebound_recipe_is_refused_before_allocation(prepared,change):
    host,adapter,refs,_=prepared
    recipe={'stage':'sft','dataset':'train','finetuning_type':'full',**change}
    with pytest.raises(ValueError):adapter.prepare(model=refs['model'],data=refs['data'],recipe=recipe,artifacts=host.artifacts)
    assert not host.gateway._live


def test_worker_failure_releases_and_has_no_candidate(prepared):
    host,adapter,refs,_=prepared
    plan=plan_for(host,adapter,refs,direct=True)
    failing=host.artifacts.add_text('raise RuntimeError("training fixture failed")','fail.py')
    plan=replace(plan,inputs={**plan.input_refs(),'script':failing})
    result=host.agent_context().train.run_plan(plan)
    assert not result.ok and result.exec.exit_code!=0
    assert result.receipt.final_state.terminal


def test_fixed_recipe_mode_cannot_be_bypassed_with_a_library_plan(prepared):
    host,adapter,refs,_=prepared
    plan=plan_for(host,adapter,refs)
    service=host.agent_context().train
    service._task=replace(host.task,compute_mode=ComputeMode.FIXED_RECIPE)
    with pytest.raises(PermissionError):service.run_plan(plan)
    assert not host.gateway._live


def test_manually_rebound_recipe_cannot_bypass_adapter_preparation(prepared):
    host,adapter,refs,_=prepared
    plan=plan_for(host,adapter,refs)
    body=json.loads(host.artifacts.read_text(plan.inputs['recipe']))
    body['output_dir']='/outside'
    rewritten=host.artifacts.add_text(json.dumps(body),'rewritten.json')
    plan=replace(plan,inputs={**plan.input_refs(),'recipe':rewritten})
    with pytest.raises(ValueError,match='rebound'):
        adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert not host.gateway._live


def test_training_observation_timeout_does_not_allocate_again(prepared,monkeypatch):
    host,adapter,refs,_=prepared
    service=host.agent_context().train
    wait=service._compute.wait;handles=[]
    def flaky(handle,*args):
        handles.append(handle)
        if len(handles)==1:raise TimeoutError('observe again')
        return wait(handle,*args)
    monkeypatch.setattr(service._compute,'wait',flaky)
    result=adapter.train(plan_for(host,adapter,refs),service=service,artifacts=host.artifacts)
    assert result.ok and handles[0]==handles[1] and len(host.gateway._live)==1


def test_adapter_rejects_partial_lora_output_even_if_command_succeeds(prepared):
    host,adapter,refs,script=prepared
    script.write_text(script.read_text().replace("output/'model.safetensors'","output/'adapter_model.safetensors'"))
    refs={**refs,'fixture':host.artifacts.add_path(script.parent)}
    with pytest.raises(ValueError,match='full model checkpoint'):
        adapter.train(plan_for(host,adapter,refs),service=host.agent_context().train,artifacts=host.artifacts)
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_rewritten_recipe_dataset_is_rechecked_before_execution(prepared):
    host,adapter,refs,_=prepared
    plan=plan_for(host,adapter,refs)
    body=json.loads(host.artifacts.read_text(plan.inputs['recipe']));body['dataset']='undeclared'
    changed=host.artifacts.add_text(json.dumps(body),'modified_recipe.json')
    plan=replace(plan,inputs={**plan.input_refs(),'recipe':changed})
    with pytest.raises(ValueError,match='frozen registry'):
        adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert not host.gateway._live


def test_a_failed_training_command_is_reported_when_its_log_cannot_be_read(prepared, monkeypatch):
    """A command that failed is still reported when its unit cannot be read.

    Measured 2026-11-23 on a real run: a 45-second cut of the controller ssh
    during a sync training command left the exec with exit -9, which raises
    nothing by itself, and then the failed command could not be reported at
    all -- composing the report reads the unit log, that read raised
    BackendError(rjob handle ... does not exist), and it went straight out of
    run_plan. No TrainResult was produced, and the receipt blamed the missing
    handle instead of the broken connection.

    The two reasons a training command fails most often -- the unit went away,
    the connection to it broke -- are exactly the reasons its log cannot be
    read afterwards, so this is the ordinary case rather than an edge one. The
    tail is evidence attached to a result; the result is worth more than the
    tail, and the original cause must still be the one that is reported.
    """
    from multivac_rsi.compute.backend import BackendError
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.lease import ExecResult
    from multivac_rsi.services import TrainResult

    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)

    def killed(self, h, argv, env, timeout_s, *, inactivity_timeout_s=0):
        return ExecResult(exit_code=-9, stdout="", stderr="", duration_s=0.4)

    def unreachable(self, h, since=None):
        raise BackendError("unit handle %s does not exist" % h)

    monkeypatch.setattr(LocalProcessBackend, "exec", killed)
    monkeypatch.setattr(LocalProcessBackend, "logs", unreachable)
    result = host.agent_context().train.run_plan(plan)

    assert isinstance(result, TrainResult)
    # The original cause, not the second failure on top of it.
    assert not result.ok and result.candidate is None
    assert result.exec.exit_code == -9
    # And the tail says what is missing and why, in one line.
    assert "log tail unavailable" in result.log_tail
    assert "BackendError" in result.log_tail and "does not exist" in result.log_tail
    assert result.receipt is not None
