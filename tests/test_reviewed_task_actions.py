"""Shared frozen-review-execute boundary. Fixtures, not native AAR/GPU evidence."""
import json
from pathlib import Path
import shutil
import threading

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.reviewed_actions import ReviewedMethodAction, ReviewVerdict
from multivac_rsi.task_actions import TaskActionError, TaskActionRegistry


def action(tmp_path, reviewer=None, executor=None, required_checks=('integrity',),resume_execution=None):
    workspace=tmp_path/'workspace';workspace.mkdir(exist_ok=True)
    method=workspace/'proposal';method.mkdir(exist_ok=True)
    (method/'run.py').write_text('ORIGINAL',encoding='utf-8')
    (method/'method.md').write_text('Complete synthetic method description.',encoding='utf-8')
    store=ArtifactStore(tmp_path/'store')
    calls=[]
    def execute(path,binding,protocol):
        calls.append((path/'run.py').read_text())
        return store.add_text(calls[-1],name='fixture-output.txt')
    controller=ReviewedMethodAction(name='reviewed_training',workroot=workspace,run_dir=tmp_path/'methods',
        artifacts=store,protocol={'version':1},reviewer=reviewer or
        (lambda path,binding,protocol:ReviewVerdict(True,{'integrity':True},{'private_note':'held-source-name'})),
        executor=executor or execute,reviewer_fingerprint='review@sha256:fixture',
        executor_fingerprint='executor@sha256:fixture',public_checks=('integrity',),
        required_checks=required_checks,sensitive_values=('test-secret',),resume_execution=resume_execution)
    return controller,method,calls,store


def wait(controller,identifier):
    return controller.call('wait',{'method_id':identifier,'timeout_s':5})


def retained_running_method(tmp_path,monkeypatch):
    from concurrent.futures import Future
    first,_,_,store=action(tmp_path)
    ack=first.submit('proposal','retained-running');assert wait(first,ack['method_id'])['state']=='approved'
    monkeypatch.setattr(first._pool,'submit',lambda *args:Future())
    assert first.execute(ack['method_id'])['state']=='running'
    first.close()
    return ack,store


def test_running_execution_uses_declared_recovery_without_review_or_redispatch(tmp_path,monkeypatch):
    ack,store=retained_running_method(tmp_path,monkeypatch)
    recovered=[]
    def recover(path,binding,protocol):
        assert (path/'run.py').read_text()=='ORIGINAL'
        recovered.append(binding.sha256)
        return store.add_text('original execution output','output.txt')
    def forbidden(*args):pytest.fail('recovery cannot review or dispatch training again')
    resumed,_,_,_=action(tmp_path,reviewer=forbidden,executor=forbidden,resume_execution=recover)
    try:
        assert resumed.capabilities().resume_running
        result=wait(resumed,ack['method_id'])
        assert result['state']=='completed' and result['execution_attempts']==1 and len(recovered)==1
        resumed.execute(ack['method_id']);assert len(recovered)==1
    finally:resumed.close()


@pytest.mark.parametrize('tamper',['approval','checks','attempts'])
def test_running_recovery_requires_original_approved_binding_before_callback(tmp_path,monkeypatch,tamper):
    ack,_=retained_running_method(tmp_path,monkeypatch)
    path=tmp_path/'methods'/ack['method_id']/'state.json';body=json.loads(path.read_text())
    if tamper=='approval':body['approval_sha256']='wrong'
    elif tamper=='checks':body['checks']['integrity']=False
    else:body['execution_attempts']=0
    path.write_text(json.dumps(body))
    resumed,_,_,_=action(tmp_path,resume_execution=lambda *args:pytest.fail('invalid recovery callback ran'))
    try:
        with pytest.raises(TaskActionError):resumed.call('status',{'method_id':ack['method_id']})
    finally:resumed.close()


def test_running_execution_without_selected_recovery_still_refuses(tmp_path,monkeypatch):
    ack,_=retained_running_method(tmp_path,monkeypatch)
    resumed,_,_,_=action(tmp_path)
    try:
        assert not resumed.capabilities().resume_running
        with pytest.raises(TaskActionError,match='cannot be restored'):resumed.call('status',{'method_id':ack['method_id']})
    finally:resumed.close()


def test_failed_recovery_observation_keeps_original_running_state_and_no_retry(tmp_path,monkeypatch):
    from multivac_rsi.compute.backend import BackendObservationError
    ack,_=retained_running_method(tmp_path,monkeypatch)
    def unavailable(*args):raise BackendObservationError('private original attachment unknown')
    resumed,_,_,_=action(tmp_path,resume_execution=unavailable)
    try:
        entry=resumed._lookup(ack['method_id'])
        with pytest.raises(BackendObservationError):entry.future.result(timeout=5)
        result=resumed.call('status',{'method_id':ack['method_id']})
        assert result['state']=='unresolved' and not result['failure']['retryable']
        retained=json.loads((tmp_path/'methods'/ack['method_id']/'state.json').read_text())
        assert retained['state']=='running' and retained['execution_attempts']==1
        assert resumed.execute(ack['method_id'])['state']=='unresolved'
    finally:resumed.close()


def test_temporary_resource_rejection_requires_explicit_agent_retry_with_frozen_bytes(tmp_path):
    from multivac_rsi.compute.lease import LeaseRejected
    seen=[]
    controller=None
    def executor(path,binding,protocol):
        seen.append((path/'run.py').read_text())
        if len(seen)==1:
            from multivac_rsi.task_actions import TaskActionFailure,TaskActionPreExecutionError
            raise TaskActionPreExecutionError(TaskActionFailure('resource','resource_unavailable',True))
        return store.add_text(seen[-1],name='output.txt')
    controller,live,_calls,store=action(tmp_path,executor=executor)
    try:
        assert controller.capabilities().agent_projection()['retry_preexecution'] is True
        ack=controller.submit('proposal');assert wait(controller,ack['method_id'])['state']=='approved'
        controller.execute(ack['method_id']);failure=wait(controller,ack['method_id'])
        assert failure['failure']=={'phase':'execution','kind':'resource','code':'resource_unavailable','retryable':True}
        assert failure['execution_attempts']==1 and 'test-secret' not in json.dumps(failure)
        assert seen==['ORIGINAL']  # Host does not start another execution.
        (live/'run.py').write_text('UNREVIEWED')
        controller.execute(ack['method_id']);done=wait(controller,ack['method_id'])
        assert done['state']=='completed' and done['execution_attempts']==2
        assert seen==['ORIGINAL','ORIGINAL'] and 'failure' not in done
    finally:controller.close()


def test_permanent_policy_rejection_is_not_reexecuted(tmp_path):
    from multivac_rsi.compute.lease import LeaseRejected
    calls=[]
    def execute(*args):calls.append(True);raise LeaseRejected('private rule','policy')
    controller,_live,_calls,_store=action(tmp_path,executor=execute)
    try:
        ack=controller.submit('proposal');wait(controller,ack['method_id'])
        controller.execute(ack['method_id']);failure=wait(controller,ack['method_id'])
        assert failure['failure']['code']=='permission_denied' and not failure['failure']['retryable']
        controller.execute(ack['method_id']);assert len(calls)==1
    finally:controller.close()


def test_typed_execution_failure_is_projected_without_logs_or_retry(tmp_path):
    from multivac_rsi.task_actions import TaskActionExecutionError,TaskActionFailure
    calls=[]
    def execute(*args):
        calls.append(True)
        raise TaskActionExecutionError(TaskActionFailure('execution','execution_failed'))
    controller,_live,_calls,_store=action(tmp_path,executor=execute)
    try:
        ack=controller.submit('proposal');wait(controller,ack['method_id'])
        controller.execute(ack['method_id']);failed=wait(controller,ack['method_id'])
        assert failed['failure']=={'phase':'execution','kind':'execution',
            'code':'execution_failed','retryable':False}
        controller.execute(ack['method_id']);assert calls==[True]
        with pytest.raises(ValueError):
            TaskActionExecutionError(TaskActionFailure('resource','resource_unavailable',True))
    finally:controller.close()


def test_late_resource_rejection_does_not_repeat_partial_execution(tmp_path):
    from multivac_rsi.compute.lease import LeaseRejected
    side_effects=[]
    def execute(*args):
        side_effects.append('work already started')
        raise LeaseRejected('private next worker resource conflict','resource_limit',retryable=True)
    controller,_live,_calls,_store=action(tmp_path,executor=execute)
    try:
        ack=controller.submit('proposal');wait(controller,ack['method_id'])
        controller.execute(ack['method_id']);failure=wait(controller,ack['method_id'])
        assert failure['failure']['code']=='resource_unavailable' and not failure['failure']['retryable']
        controller.execute(ack['method_id']);assert len(side_effects)==1
    finally:controller.close()


def test_retryable_failure_restores_without_resetting_attempt_count(tmp_path):
    from multivac_rsi.task_actions import TaskActionFailure,TaskActionPreExecutionError
    def blocked(*args):raise TaskActionPreExecutionError(TaskActionFailure('resource','resource_unavailable',True))
    first,_live,_calls,_store=action(tmp_path,executor=blocked)
    ack=first.submit('proposal');wait(first,ack['method_id'])
    first.execute(ack['method_id']);assert wait(first,ack['method_id'])['execution_attempts']==1
    first.close()
    restored,_live,calls,_store=action(tmp_path)
    try:
        state=restored.call('status',{'method_id':ack['method_id']})
        assert state['failure']['retryable'] is True and state['execution_attempts']==1
        assert calls==[]
        restored.execute(ack['method_id']);done=wait(restored,ack['method_id'])
        assert done['state']=='completed' and done['execution_attempts']==2 and calls==['ORIGINAL']
    finally:restored.close()


@pytest.mark.parametrize('change',['count','phase','checks'])
def test_inconsistent_persisted_retry_cannot_execute(tmp_path,change):
    from multivac_rsi.task_actions import TaskActionFailure,TaskActionPreExecutionError
    def blocked(*args):raise TaskActionPreExecutionError(TaskActionFailure('resource','resource_unavailable',True))
    first,_live,_calls,_store=action(tmp_path,executor=blocked)
    ack=first.submit('proposal');wait(first,ack['method_id'])
    first.execute(ack['method_id']);wait(first,ack['method_id']);first.close()
    path=tmp_path/'methods'/ack['method_id']/'state.json'
    raw=json.loads(path.read_text())
    if change=='count':raw['execution_attempts']=0
    elif change=='phase':raw['failure_phase']='review'
    else:raw['checks']['integrity']=False
    path.write_text(json.dumps(raw))
    restored,_live,calls,_store=action(tmp_path)
    try:
        with pytest.raises(TaskActionError):restored.execute(ack['method_id'])
        assert calls==[]
    finally:restored.close()


def test_review_and_execution_use_same_frozen_bytes_despite_live_edits(tmp_path):
    entered=threading.Event();released=threading.Event();reviewed=[]
    def review(path,binding,protocol):
        entered.set();assert released.wait(5)
        reviewed.append((path/'run.py').read_text())
        with pytest.raises(TypeError):protocol['version']=2
        return ReviewVerdict(True,{'integrity':True})
    controller,live,calls,store=action(tmp_path,reviewer=review)
    try:
        ack=controller.submit('proposal',request_id='method-v1')
        assert entered.wait(5)
        (live/'run.py').write_text('MODIFIED')
        early=controller.call('wait',{'method_id':ack['method_id'],'timeout_s':0})
        assert early['state']=='reviewing' and early['observation_timed_out']
        with pytest.raises(TaskActionError,match='not approved'):controller.execute(ack['method_id'])
        released.set();assert wait(controller,ack['method_id'])['state']=='approved'
        # Retry the same request ID keeps its original closure, never live edits.
        assert controller.submit('proposal',request_id='method-v1')['closure_sha256']==ack['closure_sha256']
        controller.execute(ack['method_id']);result=wait(controller,ack['method_id'])
        assert result['state']=='completed' and reviewed==calls==['ORIGINAL']
        controller.execute(ack['method_id']);assert calls==['ORIGINAL']
        assert 'private_note' not in json.dumps(result) and str(tmp_path) not in json.dumps(result)
        candidate=tmp_path/'candidate.txt';candidate.write_text('ORIGINAL')
        controller.require_output(ack['method_id'],candidate)
        assert controller.require_any_output(candidate).method_id==ack['method_id']
        candidate.write_text('UNREVIEWED')
        with pytest.raises(TaskActionError,match='differs'):controller.require_output(ack['method_id'],candidate)
        with pytest.raises(TaskActionError,match='not a completed approved'):
            controller.require_any_output(candidate)
    finally:
        released.set();controller.close()


@pytest.mark.parametrize('mode',['denied','untyped','missing_check','error'])
def test_unapproved_or_failed_review_never_executes(tmp_path,mode):
    def review(path,binding,protocol):
        if mode=='denied':return ReviewVerdict(False,{'integrity':False})
        if mode=='untyped':return {'approved':True}
        if mode=='missing_check':return ReviewVerdict(True,{})
        raise RuntimeError('test-secret private details')
    controller,live,calls,store=action(tmp_path,reviewer=review)
    try:
        ack=controller.submit('proposal');result=wait(controller,ack['method_id'])
        assert result['state']==('rejected' if mode=='denied' else 'review_failed')
        with pytest.raises(TaskActionError,match='not approved'):controller.execute(ack['method_id'])
        assert calls==[] and 'test-secret' not in json.dumps(result)
        for file in (tmp_path/'methods').rglob('*.json'):
            assert 'test-secret' not in file.read_text()
    finally:controller.close()


def test_tampering_with_approved_artifact_blocks_execution(tmp_path):
    controller,live,calls,store=action(tmp_path)
    try:
        ack=controller.submit('proposal');wait(controller,ack['method_id'])
        entry=controller._lookup(ack['method_id'])
        frozen=store.resolve(entry.binding.closure)
        (frozen/'run.py').write_text('TAMPERED')
        with pytest.raises(TaskActionError,match='integrity'):controller.execute(ack['method_id'])
        assert controller.call('status',{'method_id':ack['method_id']})['state']=='execution_failed'
        assert calls==[]
    finally:controller.close()


def test_terminal_restoration_is_bound_to_same_policy_and_reviewer(tmp_path):
    controller,live,calls,store=action(tmp_path)
    ack=controller.submit('proposal',request_id='persistent-method');wait(controller,ack['method_id'])
    controller.close()
    resumed,_,new_calls,_=action(tmp_path)
    try:
        assert resumed.call('status',{'method_id':ack['method_id']})['state']=='approved'
        resumed.execute(ack['method_id']);assert wait(resumed,ack['method_id'])['state']=='completed'
        assert new_calls==['ORIGINAL'] and calls==[]
    finally:resumed.close()
    changed,_,_,_=action(tmp_path)
    try:
        changed.reviewer_fingerprint='another-reviewer'
        with pytest.raises(TaskActionError,match='identities'):changed.call('status',{'method_id':ack['method_id']})
    finally:changed.close()


def test_changed_required_checks_invalidate_prior_approval(tmp_path):
    controller,_,_,_=action(tmp_path)
    ack=controller.submit('proposal');wait(controller,ack['method_id']);controller.close()
    changed,_,_,_=action(tmp_path,required_checks=('integrity','new_rule'))
    try:
        # New policy must have a different fingerprint even with the same
        # reviewer model and same raw task protocol dictionary.
        assert changed.protocol_sha256 != controller.protocol_sha256
        with pytest.raises(TaskActionError,match='identities'):
            changed.call('status',{'method_id':ack['method_id']})
    finally:changed.close()


def test_remote_snapshot_source_needs_no_host_workspace_assumption(tmp_path):
    remote=tmp_path/'remote-only';remote.mkdir()
    (remote/'run.py').write_text('REMOTE')
    (remote/'method.md').write_text('Remote fixture closure.')
    store=ArtifactStore(tmp_path/'artifacts');seen=[]
    def snapshot(rel):
        seen.append(rel)
        return store.add_path(remote,name='method')
    def execute(frozen,binding,protocol):
        return store.add_text((frozen/'run.py').read_text(),name='fixture-result')
    controller=ReviewedMethodAction(name='reviewed_training',workroot=None,run_dir=tmp_path/'private',
        artifacts=store,protocol={},reviewer=lambda *args:ReviewVerdict(True),executor=execute,
        reviewer_fingerprint='review:v1',executor_fingerprint='execute:v1',
        snapshot_source=snapshot,source_fingerprint='selected-compute-get:v1')
    try:
        ack=controller.submit('proposal-on-worker');assert wait(controller,ack['method_id'])['state']=='approved'
        controller.execute(ack['method_id']);assert wait(controller,ack['method_id'])['state']=='completed'
        assert seen==['proposal-on-worker']
    finally:controller.close()


def test_unconfigured_approval_host_path_and_extra_execution_args_are_denied(tmp_path):
    controller,live,calls,store=action(tmp_path)
    registry=TaskActionRegistry({'reviewed_training':controller})
    try:
        for rel in ['../proposal',str(live),None]:
            with pytest.raises(TaskActionError):controller.submit(rel)
        (live/'method.md').unlink()
        with pytest.raises(TaskActionError,match='required'):controller.submit('proposal')
        with pytest.raises(TaskActionError):registry.call('another','execute',{})
        with pytest.raises(TaskActionError):registry.call('reviewed_training','approve',{'approved':True})
        with pytest.raises(TaskActionError):registry.call('reviewed_training','execute',{'method_id':'x','command':['evil']})
        assert calls==[] and registry.describe()['actions'][0]['resume_running'] is False
    finally:registry.close()


def test_gate_and_cli_use_configured_handler_and_do_not_allow_raw_train(tmp_path,monkeypatch,capsys):
    from dataclasses import replace
    from conftest import make_task
    from multivac_rsi.agent_cli import main
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.agent_gate import AgentGateHandler
    from multivac_rsi.host import Host
    controller,live,calls,store=action(tmp_path)
    registry=TaskActionRegistry({'reviewed_training':controller})
    task=replace(make_task(strict=False,train_gpu=0),agent_requestable=frozenset({Role.AGENT}))
    host=Host.create(task,LocalProcessBackend(tmp_path/'units'),tmp_path/'host')
    host.bind_task_actions(registry)
    handler=AgentGateHandler(host.agent_context().compute,gateway=host.gateway,task_actions=registry)
    monkeypatch.setattr('multivac_rsi.agent_cli._call',lambda op,payload,**kw:handler.handle({'op':op,**payload}))
    try:
        assert main(['action','list'])==0;assert 'reviewed_training' in capsys.readouterr().out
        assert main(['action','submit','reviewed_training','--path','proposal','--request-id','cli-v1'])==0
        identifier=json.loads(capsys.readouterr().out)['method_id']
        assert main(['action','wait','reviewed_training',identifier,'--timeout','5'])==0
        assert json.loads(capsys.readouterr().out)['state']=='approved'
        assert main(['action','execute','reviewed_training',identifier])==0;capsys.readouterr()
        assert main(['action','wait','reviewed_training',identifier,'--timeout','5'])==0
        assert json.loads(capsys.readouterr().out)['state']=='completed'
        denied=handler.handle({'op':'lease.request','role':'train','image':'local:test','timeout_s':60,'gpu':0})
        assert denied['ok'] is False and denied['error']['code']=='policy'
        assert handler.host_handle({'op':'action.execute','action':'reviewed_training','payload':{'method_id':identifier}})['ok'] is False
        assert calls==['ORIGINAL']
    finally:host.close()


@pytest.mark.parametrize('bind_before_gate',[True,False])
def test_host_tcp_gate_preserves_actual_action_binding(tmp_path,bind_before_gate):
    from conftest import make_task
    from multivac_rsi.agent_gate import call_gate
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.host import Host
    controller,_,calls,_=action(tmp_path)
    registry=TaskActionRegistry({'reviewed_training':controller})
    host=Host.create(make_task(strict=False,train_gpu=0),LocalProcessBackend(tmp_path/'units'),tmp_path/'host')
    try:
        if bind_before_gate:host.bind_task_actions(registry)
        host.start_agent_gate(listen_tcp='tcp://127.0.0.1:0',token='fixture-token',unix_socket=False)
        if not bind_before_gate:host.bind_task_actions(registry)
        endpoint=host._agent_gate.tcp_endpoint
        reply=call_gate(endpoint,{'op':'action.submit','action':'reviewed_training',
                        'payload':{'path':'proposal','request_id':'tcp-method'}},token='fixture-token')
        assert reply['ok'] is True
        done=call_gate(endpoint,{'op':'action.wait','action':'reviewed_training',
                       'payload':{'method_id':'tcp-method','timeout_s':5}},token='fixture-token')
        assert done['result']['state']=='approved'
        with pytest.raises(ValueError,match='cannot change'):
            host.bind_task_actions(TaskActionRegistry({}))
        assert calls==[]
    finally:host.close()
