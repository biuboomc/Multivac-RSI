"""Lease-bound queue mapping; fixture execution is not isolation evidence."""
from types import SimpleNamespace
from pathlib import Path

import pytest
from rsiplat.compute.backend import BackendError
from rsiplat.compute.lease import LeaseState
from rsiplat.score_backends.godel_lease import GodelLeaseRunner


def fixture(tmp_path,monkeypatch,*,alias=False,failed_output=None):
    source=tmp_path/'solver.py';source.write_text('def solve(task, model_call): return model_call(task)\n')
    agent=tmp_path/'agent';agent.mkdir()
    shared=(agent if alias=='equal' else agent/'nested-evaluator' if alias=='descendant'
        else tmp_path if alias=='ancestor' else tmp_path/'private-solver')
    shared.mkdir(exist_ok=True)
    calls=[]
    class Compute:
        def request(self,spec):calls.append('request');return 'private-lease'
        def wait(self,lease,**kwargs):return LeaseState.READY
        def host_mount_path(self,lease):return shared
        def agent_mount_path(self,lease):return '/site/private-solver'
        def put(self,*args):calls.append('put')
        def exec(self,lease,argv,**kwargs):
            calls.append(argv)
            if failed_output is not None:
                return SimpleNamespace(ok=False,stdout='',stderr='fixture worker failure')
            raise RuntimeError('fixture stops after validating execution argv')
        def get(self,lease,path):
            calls.append('get')
            assert path=='/job/predictions.jsonl'
            return failed_output
        def release(self,lease):
            if failed_output is not None:
                assert (tmp_path/'trial/private_partial_predictions.jsonl').read_bytes()==failed_output.read_bytes()
            calls.append('release')
    compute=Compute()
    host=SimpleNamespace(host_compute=lambda:compute,
        artifacts=SimpleNamespace(resolve=lambda artifact:artifact),
        trajectory_journal=lambda:SimpleNamespace(append=lambda *args,**kwargs:None))
    bundle=SimpleNamespace(sha256='bundle-fixture',stage=lambda *args,**kwargs:'/protected/runtime')
    monkeypatch.setattr('rsiplat.score_backends.godel_lease.build_protected_runtime',lambda programs:bundle)
    class Rpc:
        def __init__(self,*args,**kwargs):pass
        def serve(self,*args,**kwargs):pass
        def close(self):pass
    monkeypatch.setattr('rsiplat.score_backends.godel_lease.FileToolRpcHost',Rpc)
    runner=GodelLeaseRunner(host,None,gpqa_data=tmp_path/'unused-gpqa',drop_data=tmp_path/'unused-drop',
        protocol={'execution':{'image':'fixture','timeout_s':120,'cpu':2,'mem_gb':8,'python':'python3'},
            'model':{'max_calls_per_row':1,'timeout_s':120}},model_call=lambda prompt:pytest.fail('no model call'),
        forbidden_agent_root=agent)
    return runner,source,calls


def test_queue_uses_public_lease_mapping_without_backend_private_attributes(tmp_path,monkeypatch):
    runner,source,calls=fixture(tmp_path,monkeypatch)
    with pytest.raises(RuntimeError,match='validating execution argv'):
        runner._trial(source,[('public fixture prompt','A')],task='gpqa',repeat=0,run_dir=tmp_path/'trial')
    argv=next(call for call in calls if isinstance(call,list))
    queue=argv[argv.index('--queue')+1]
    assert queue.startswith('/site/private-solver/') and queue.endswith('/queue')
    assert calls[-1]=='release'


@pytest.mark.parametrize('alias',['equal','descendant','ancestor'])
def test_agent_alias_rejected_before_copying_private_inputs(tmp_path,monkeypatch,alias):
    runner,source,calls=fixture(tmp_path,monkeypatch,alias=alias)
    with pytest.raises(BackendError,match='must be distinct'):
        runner._trial(source,[('public fixture prompt','A')],task='gpqa',repeat=0,run_dir=tmp_path/'trial')
    assert calls==['request','release']


def test_failed_worker_retains_real_partial_predictions_before_release(tmp_path,monkeypatch):
    from rsiplat.evaluation_backend import EvaluationExecutionError
    output=tmp_path/'worker-output.jsonl'
    output.write_bytes(b'{"index":0,"answer":"A","solver_sha256":"fixture"}\n')
    runner,source,calls=fixture(tmp_path,monkeypatch,failed_output=output)
    with pytest.raises(EvaluationExecutionError,match='offline solver execution failed') as caught:
        runner._trial(source,[('fixture prompt','A'),('second fixture prompt','B')],
            task='gpqa',repeat=0,run_dir=tmp_path/'trial')
    assert caught.value.failure.kind=='candidate'
    assert calls[-2:]==['get','release']
    assert (tmp_path/'trial/private_partial_predictions.jsonl').read_bytes()==output.read_bytes()
    assert not (tmp_path/'trial/metrics.json').exists()
