"""Lease-bound queue mapping; fixture execution is not isolation evidence."""
from types import SimpleNamespace
from pathlib import Path

import pytest
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import LeaseState
from multivac_rsi_evals_solvers.godel_lease import GodelLeaseRunner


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
    monkeypatch.setattr('multivac_rsi_evals_solvers.godel_lease.build_protected_runtime',lambda programs:bundle)
    class Rpc:
        def __init__(self,*args,**kwargs):pass
        def serve(self,*args,**kwargs):pass
        def close(self):pass
    monkeypatch.setattr('multivac_rsi_evals_solvers.godel_lease.FileToolRpcHost',Rpc)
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
    from multivac_rsi.evaluation_backend import EvaluationExecutionError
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


def test_provider_blocked_row_scores_wrong_and_other_rows_score_normally(tmp_path,monkeypatch):
    import json
    from multivac_rsi_evals_solvers.godel_eval import validate_solver_source
    from multivac_rsi_evals_solvers.godel_lease import ProviderBlocked
    source=tmp_path/'solver.py';source.write_text('def solve(task, model_call): return model_call(task)\n')
    shared=tmp_path/'private-solver';shared.mkdir()
    handlers={}
    output=tmp_path/'predictions.jsonl'
    class Compute:
        def request(self,spec):return 'private-lease'
        def wait(self,lease,**kwargs):return LeaseState.READY
        def host_mount_path(self,lease):return shared
        def agent_mount_path(self,lease):return '/site/private-solver'
        def put(self,*args):pass
        def exec(self,lease,argv,**kwargs):
            # Simulate the worker: each row asks the Host model once.
            prompts=['fixture A','fixture blocked','fixture C']
            rows=[{'index':i,'answer':handlers['model.complete']({'index':i,'prompt':p}),
                   'solver_sha256':validate_solver_source(source)} for i,p in enumerate(prompts)]
            output.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            return SimpleNamespace(ok=True,stdout='RSI_SOLVER_BOUNDARY {}\n',stderr='')
        def get(self,lease,path):return SimpleNamespace(path=output,sha256='predictions-fixture')
        def release(self,lease):pass
    charges=[]
    host=SimpleNamespace(host_compute=lambda:Compute(),
        artifacts=SimpleNamespace(resolve=lambda artifact:artifact.path),
        budget=SimpleNamespace(remaining=lambda:SimpleNamespace(wall_s=100,llm_tokens=None),
                               charge_tokens=lambda amount,ref,**facts:charges.append(ref)),
        trajectory_journal=lambda:SimpleNamespace(append=lambda *args,**kwargs:None))
    monkeypatch.setattr('multivac_rsi_evals_solvers.godel_lease.build_protected_runtime',
        lambda programs:SimpleNamespace(sha256='bundle-fixture',stage=lambda *args,**kwargs:'/protected/runtime'))
    class Rpc:
        def __init__(self,queue,private,table,**kwargs):handlers.update(table)
        def serve(self,*args,**kwargs):pass
        def close(self):pass
    monkeypatch.setattr('multivac_rsi_evals_solvers.godel_lease.FileToolRpcHost',Rpc)
    def model_call(prompt):
        if 'blocked' in prompt:
            raise ProviderBlocked('provider blocked solver prompt',kind='provider',retryable=False)
        return 'The answer is (A)',{'total_tokens':5}
    runner=GodelLeaseRunner(host,None,gpqa_data=tmp_path/'unused-gpqa',drop_data=tmp_path/'unused-drop',
        protocol={'execution':{'image':'fixture','timeout_s':120,'cpu':2,'mem_gb':8,'python':'python3'},
            'model':{'max_calls_per_row':1,'timeout_s':120,'max_tokens':64}},model_call=model_call)
    # Gold 'A' everywhere: a solver guess for the blocked row cannot score.
    result=runner._trial(source,[('fixture A','A'),('fixture blocked','A'),('fixture C','A')],
        task='gpqa',repeat=0,run_dir=tmp_path/'trial')
    assert result['scores']==[1.0,0.0,1.0] and result['blocked_rows']==1
    usage=json.loads((tmp_path/'trial/private_provider_usage.json').read_text())
    assert usage[1]['usage']=={'response_meta':{'provider_blocked':True}}
    assert json.loads((tmp_path/'trial/private_provider_failures.json').read_text())==[]
    assert any(ref.endswith('-1-conservative') for ref in charges)


def test_solver_rpc_timeout_outlasts_every_host_retry(tmp_path,monkeypatch):
    from multivac_rsi_evals_solvers.godel_lease import DEFAULT_RPC_MARGIN_S as RPC_MARGIN_S,provider_call_bound_s
    runner,source,calls=fixture(tmp_path,monkeypatch)
    runner.protocol['model']['transport_retries']=3
    with pytest.raises(RuntimeError,match='validating execution argv'):
        runner._trial(source,[('public fixture prompt','A')],task='gpqa',repeat=0,run_dir=tmp_path/'trial')
    argv=next(call for call in calls if isinstance(call,list))
    # Four 120 s attempts plus 2+4+8 s backoff, not a single call timeout.
    assert provider_call_bound_s(runner.protocol['model'])==4*120+14
    assert int(argv[argv.index('--rpc-timeout')+1])==4*120+14+RPC_MARGIN_S


def test_solver_rpc_timeout_follows_configured_backoff_and_margin(tmp_path,monkeypatch):
    from multivac_rsi_evals_solvers.godel_lease import provider_call_bound_s
    runner,source,calls=fixture(tmp_path,monkeypatch)
    runner.protocol['model'].update(transport_retries=3,transport_backoff_cap_s=3,rpc_margin_s=30)
    with pytest.raises(RuntimeError,match='validating execution argv'):
        runner._trial(source,[('public fixture prompt','A')],task='gpqa',repeat=0,run_dir=tmp_path/'trial')
    argv=next(call for call in calls if isinstance(call,list))
    # Backoff 2+3+3 s under the configured cap; margin from the protocol.
    assert provider_call_bound_s(runner.protocol['model'])==4*120+8
    assert int(argv[argv.index('--rpc-timeout')+1])==4*120+8+30


def _budget_fixture(tmp_path,monkeypatch,*,model,host_tokens):
    import json
    from multivac_rsi_evals_solvers.godel_eval import validate_solver_source
    source=tmp_path/'solver.py';source.write_text('def solve(task, model_call): return model_call(task)\n')
    shared=tmp_path/'private-solver';shared.mkdir()
    handlers={}
    output=tmp_path/'predictions.jsonl'
    class Compute:
        def request(self,spec):return 'private-lease'
        def wait(self,lease,**kwargs):return LeaseState.READY
        def host_mount_path(self,lease):return shared
        def agent_mount_path(self,lease):return '/site/private-solver'
        def put(self,*args):pass
        def exec(self,lease,argv,**kwargs):
            rows=[]
            for i in range(3):
                try:
                    answer=handlers['model.complete']({'index':i,'prompt':'fixture A'})
                except Exception:
                    return SimpleNamespace(ok=False,stdout='',stderr='fixture rpc failure')
                rows.append({'index':i,'answer':answer,'solver_sha256':validate_solver_source(source)})
            output.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            return SimpleNamespace(ok=True,stdout='RSI_SOLVER_BOUNDARY {}\n',stderr='')
        def get(self,lease,path):return SimpleNamespace(path=output,sha256='predictions-fixture')
        def release(self,lease):pass
    charged=[]
    host=SimpleNamespace(host_compute=lambda:Compute(),
        artifacts=SimpleNamespace(resolve=lambda artifact:artifact.path),
        budget=SimpleNamespace(remaining=lambda:SimpleNamespace(wall_s=100,llm_tokens=host_tokens),
                               charge_tokens=lambda amount,ref,**facts:charged.append(amount)),
        trajectory_journal=lambda:SimpleNamespace(append=lambda *args,**kwargs:None))
    monkeypatch.setattr('multivac_rsi_evals_solvers.godel_lease.build_protected_runtime',
        lambda programs:SimpleNamespace(sha256='bundle-fixture',stage=lambda *args,**kwargs:'/protected/runtime'))
    class Rpc:
        def __init__(self,queue,private,table,**kwargs):handlers.update(table)
        def serve(self,*args,**kwargs):pass
        def close(self):pass
    monkeypatch.setattr('multivac_rsi_evals_solvers.godel_lease.FileToolRpcHost',Rpc)
    runner=GodelLeaseRunner(host,None,gpqa_data=tmp_path/'unused-gpqa',drop_data=tmp_path/'unused-drop',
        protocol={'execution':{'image':'fixture','timeout_s':120,'cpu':2,'mem_gb':8,'python':'python3'},
            'model':{'max_calls_per_row':1,'timeout_s':120,'max_tokens':64,**model}},
        model_call=lambda prompt:('The answer is (A)',{'total_tokens':100}))
    return runner,source,charged


def test_evaluation_budget_scope_caps_each_evaluation_without_a_run_cap(tmp_path,monkeypatch):
    from multivac_rsi.evaluation_backend import EvaluationExecutionError
    # Each call reserves len('fixture A')+64+256=329 tokens and is charged 100.
    runner,source,charged=_budget_fixture(tmp_path,monkeypatch,host_tokens=None,
        model={'budget_scope':'evaluation','max_total_tokens':335})
    with pytest.raises(EvaluationExecutionError,match='solver inference failed'):
        runner._trial(source,[('fixture A','A')]*3,task='gpqa',repeat=0,run_dir=tmp_path/'trial')
    assert charged==[100]
    failures=(tmp_path/'trial/private_provider_failures.json').read_text()
    assert 'inference budget exhausted' in failures


def test_evaluation_budget_scope_resets_per_evaluation_and_run_scope_does_not_cap_by_evaluation(tmp_path,monkeypatch):
    runner,source,charged=_budget_fixture(tmp_path,monkeypatch,host_tokens=None,
        model={'budget_scope':'evaluation','max_total_tokens':700})
    runner._trial(source,[('fixture A','A')]*3,task='gpqa',repeat=0,run_dir=tmp_path/'first')
    assert runner._evaluation_tokens==300
    runner._evaluation_tokens=0  # what _run does when the next evaluation starts
    runner._trial(source,[('fixture A','A')]*3,task='gpqa',repeat=0,run_dir=tmp_path/'second')
    assert charged==[100]*6
    # Default scope: only the Host budget (here uncapped) applies.
    (tmp_path/'run').mkdir()
    runner,source,charged=_budget_fixture(tmp_path/'run',monkeypatch,host_tokens=None,
        model={'max_total_tokens':1})
    runner._trial(source,[('fixture A','A')]*3,task='gpqa',repeat=0,run_dir=tmp_path/'run/trial')
    assert charged==[100]*3
