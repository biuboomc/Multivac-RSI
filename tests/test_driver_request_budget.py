import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from multivac_rsi.budget import (Budget, Ledger, LedgerKind, LedgerIntegrityError,
                           TokenBudgetRejected, TokenBoundExceeded)
from multivac_rsi.driver_requests import (BudgetedDriverRequests, DriverRequestAlreadySent,
                                    DriverUsageUnavailable, openai_usage_tokens)
from multivac_rsi.spec import BudgetSpec


def create(tmp_path, tokens=100):
    path=tmp_path/'ledger.jsonl'
    return Budget(BudgetSpec(wall_s=600, llm_tokens=tokens), Ledger(path)), path


def restore(path, tokens=100):
    return Budget.resume(BudgetSpec(wall_s=600, llm_tokens=tokens), Ledger(path,load_existing=True))


def test_reserved_uncertain_and_settled_usage_survives_restart(tmp_path):
    budget,path=create(tmp_path)
    budget.reserve_tokens('request-a',40,ref='provider-binding')
    assert budget.remaining().llm_tokens==60
    assert budget.dispatch_token_request('request-a') is True
    budget=restore(path)
    assert budget.dispatch_token_request('request-a') is False
    budget.mark_token_request_uncertain('request-a')
    assert restore(path).remaining().llm_tokens==60
    budget.settle_token_request('request-a',13)
    budget=restore(path)
    assert budget.remaining().llm_tokens==87
    budget.settle_token_request('request-a',13)
    assert len(budget.ledger.of_kind(LedgerKind.LLM))==1
    with pytest.raises(LedgerIntegrityError,match='conflict'):
        budget.settle_token_request('request-a',14)
    with pytest.raises(LedgerIntegrityError):
        budget.reserve_tokens('request-a',41,ref='provider-binding')
    with pytest.raises(LedgerIntegrityError):
        budget.reserve_tokens('request-a',40,ref='different provider')


def test_released_before_dispatch_is_not_reusable_after_restart(tmp_path):
    budget,path=create(tmp_path)
    budget.reserve_tokens('not-sent',100)
    budget.release_token_request('not-sent')
    budget=restore(path)
    assert budget.remaining().llm_tokens==100
    assert budget.reserve_tokens('not-sent',100).state=='released'
    assert budget.dispatch_token_request('not-sent') is False


def test_uncertain_sent_request_cannot_release_reservation(tmp_path):
    budget,path=create(tmp_path)
    budget.reserve_tokens('sent',100)
    budget.dispatch_token_request('sent')
    budget.mark_token_request_uncertain('sent')
    with pytest.raises(LedgerIntegrityError,match='transition'):
        budget.release_token_request('sent')
    assert restore(path).remaining().llm_tokens==0
    with pytest.raises(TokenBudgetRejected):
        restore(path).reserve_tokens('new',1)


def test_concurrent_admission_cannot_oversubscribe(tmp_path):
    budget,path=create(tmp_path)
    def admit(i):
        try:budget.reserve_tokens('r-'+str(i),40);return True
        except TokenBudgetRejected:return False
    with ThreadPoolExecutor(max_workers=12) as pool:
        assert sum(pool.map(admit,range(30)))==2
    assert budget.remaining().llm_tokens==restore(path).remaining().llm_tokens==20


def test_concurrent_settlement_charges_once(tmp_path):
    budget,path=create(tmp_path)
    budget.reserve_tokens('once',100);budget.dispatch_token_request('once')
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda _:budget.settle_token_request('once',18),range(30)))
    assert len(budget.ledger.of_kind(LedgerKind.LLM))==1
    assert restore(path).remaining().llm_tokens==82


def test_overrun_is_recorded_and_freezes_future_admission(tmp_path):
    budget,path=create(tmp_path)
    budget.reserve_tokens('bad-bound',5);budget.dispatch_token_request('bad-bound')
    with pytest.raises(TokenBoundExceeded):budget.settle_token_request('bad-bound',9)
    assert budget.remaining().llm_tokens==91
    assert restore(path).token_request('bad-bound').actual_tokens==9
    with pytest.raises(TokenBudgetRejected):restore(path).reserve_tokens('next',1)


def test_zero_budget_denies_driver_request_without_ledger_admission(tmp_path):
    budget,path=create(tmp_path,0)
    with pytest.raises(TokenBudgetRejected):budget.reserve_tokens('zero',1)
    assert not budget.ledger.of_kind(LedgerKind.LLM_REQUEST)


@pytest.mark.parametrize('tokens,wall',[(float('nan'),600),(True,600),(-1,600),
    (100,float('nan')),(100,float('inf')),(100,True)])
def test_invalid_configured_budget_cannot_bypass_admission(tokens,wall):
    budget=Budget(BudgetSpec(wall_s=wall,llm_tokens=tokens),Ledger())
    with pytest.raises(LedgerIntegrityError,match='configured'):
        BudgetedDriverRequests(budget).execute(operation='responses',payload=b'bytes',token_bound=1,
            send=lambda:pytest.fail('invalid budget must not send'),usage=lambda _:0)


@pytest.mark.parametrize('bound',[0,-1,True,1.5,float('nan')])
def test_invalid_bounds_never_admit(tmp_path,bound):
    budget,_=create(tmp_path)
    with pytest.raises(LedgerIntegrityError):budget.reserve_tokens('invalid',bound)
    assert budget.remaining().llm_tokens==100


@pytest.mark.parametrize('tokens',[-1,True,1.5,float('nan')])
def test_invalid_usage_keeps_pending_bound(tmp_path,tokens):
    budget,_=create(tmp_path)
    budget.reserve_tokens('pending',20);budget.dispatch_token_request('pending')
    with pytest.raises(ValueError):budget.settle_token_request('pending',tokens)
    assert budget.remaining().llm_tokens==80


def test_malformed_state_history_refuses_resume(tmp_path):
    budget,path=create(tmp_path)
    budget.ledger.record(LedgerKind.LLM_REQUEST,ref='driver',charged=False,
        data={'request_budget':'v1','request_id':'absent','state':'dispatched','max_tokens':5})
    with pytest.raises(LedgerIntegrityError,match='missing'):restore(path)


def test_legacy_charge_identity_cannot_be_reserved(tmp_path):
    budget,path=create(tmp_path)
    budget.charge_tokens(5,charge_id='legacy')
    with pytest.raises(LedgerIntegrityError):restore(path).reserve_tokens('legacy',10)


def test_legacy_request_id_metadata_is_not_a_reservation_protocol(tmp_path):
    budget,path=create(tmp_path)
    budget.ledger.record(LedgerKind.LLM,tokens=12,data={'request_id':'legacy-provider-id'})
    assert restore(path).remaining().llm_tokens==88


def test_dispatch_rechecks_deadline_after_admission(tmp_path):
    elapsed=[0]
    budget=Budget(BudgetSpec(wall_s=10,llm_tokens=100),Ledger(tmp_path/'ledger'),clock=lambda:elapsed[0])
    budget.reserve_tokens('queued',20)
    elapsed[0]=11
    with pytest.raises(TokenBudgetRejected):budget.dispatch_token_request('queued')
    assert budget.token_request('queued').state=='reserved'
    budget.release_token_request('queued')
    assert budget.remaining().llm_tokens==100


def test_unreserved_legacy_usage_cannot_allow_a_now_overdrawn_dispatch(tmp_path):
    budget,_=create(tmp_path)
    budget.reserve_tokens('waiting',80)
    budget.charge_tokens(30)
    with pytest.raises(TokenBudgetRejected):budget.dispatch_token_request('waiting')
    assert budget.token_request('waiting').state=='reserved'


def test_reserved_identity_cannot_be_charged_via_legacy_receipt(tmp_path):
    budget,_=create(tmp_path)
    budget.reserve_tokens('protected',80)
    with pytest.raises(LedgerIntegrityError):budget.charge_tokens(1,charge_id='protected')


def test_sender_not_replayed_when_dispatched_usage_is_unknown(tmp_path):
    budget,path=create(tmp_path)
    calls=[]
    def fail():calls.append(1);raise TimeoutError('sent then disconnected')
    kwargs={'operation':'responses','payload':b'fixed bytes','token_bound':30,
        'usage':lambda response:response['tokens'],'request_id':'exact-request'}
    with pytest.raises(TimeoutError):BudgetedDriverRequests(budget).execute(send=fail,**kwargs)
    with pytest.raises(DriverRequestAlreadySent):
        BudgetedDriverRequests(restore(path)).execute(send=fail,**kwargs)
    assert calls==[1] and restore(path).remaining().llm_tokens==70


def test_changed_payload_under_same_id_never_sends(tmp_path):
    budget,_=create(tmp_path)
    budget.reserve_tokens('binding',10,ref='other-request-bytes')
    with pytest.raises(LedgerIntegrityError):
        BudgetedDriverRequests(budget).execute(operation='responses',payload=b'changed',
            token_bound=10,request_id='binding',send=lambda:pytest.fail('must not send'),usage=lambda _:0)


def test_fsync_failure_after_terminal_receipt_never_retries_network(tmp_path,monkeypatch):
    import os
    budget,path=create(tmp_path)
    original=os.fsync;count=[0];calls=[]
    def fsync(fd):
        count[0]+=1
        if count[0]==3:raise OSError('uncertain persistence after response')
        original(fd)
    monkeypatch.setattr(os,'fsync',fsync)
    kwargs={'operation':'responses','payload':b'bytes','token_bound':20,
        'request_id':'fsync-request','usage':lambda response:response['tokens']}
    def send():calls.append(1);return {'tokens':7}
    with pytest.raises(OSError):BudgetedDriverRequests(budget).execute(send=send,**kwargs)
    assert budget.remaining().llm_tokens==80
    restored=restore(path)
    assert restored.remaining().llm_tokens==93
    with pytest.raises(DriverRequestAlreadySent):BudgetedDriverRequests(restored).execute(send=send,**kwargs)
    assert calls==[1]


@pytest.mark.parametrize('protocol,usage',[
    ('responses',{'input_tokens':20,'output_tokens':5,'total_tokens':25,
        'input_tokens_details':{'cached_tokens':15},'output_tokens_details':{'reasoning_tokens':3}}),
    ('chat_completions',{'prompt_tokens':20,'completion_tokens':5,'total_tokens':25,
        'prompt_tokens_details':{'cached_tokens':15},'completion_tokens_details':{'reasoning_tokens':3}})])
def test_cache_and_reasoning_not_counted_twice(protocol,usage):
    assert openai_usage_tokens({'usage':usage},protocol=protocol)==25


@pytest.mark.parametrize('protocol,input_name,output_name',[
    ('responses','input_tokens','output_tokens'),('chat_completions','prompt_tokens','completion_tokens')])
@pytest.mark.parametrize('details',[None,{'cached_tokens':None,'reasoning_tokens':None}])
def test_nullable_optional_details_do_not_hide_known_total(protocol,input_name,output_name,details):
    usage={input_name:20,output_name:5,'total_tokens':25,
        input_name+'_details':details,output_name+'_details':details}
    assert openai_usage_tokens({'usage':usage},protocol=protocol)==25


@pytest.mark.parametrize('usage',[{}, {'input_tokens':True,'output_tokens':1},
    {'input_tokens':1,'output_tokens':2,'total_tokens':99},
    {'input_tokens':1,'output_tokens':2,'input_tokens_details':{'cached_tokens':3}}])
def test_untrustworthy_usage_remains_reserved(tmp_path,usage):
    budget,path=create(tmp_path)
    with pytest.raises(DriverUsageUnavailable):
        BudgetedDriverRequests(budget).execute(operation='responses',payload=b'bytes',token_bound=30,
            request_id='unknown',send=lambda:{'usage':usage},
            usage=lambda response:openai_usage_tokens(response,protocol='responses'))
    assert restore(path).remaining().llm_tokens==70


def test_real_loopback_driver_blocks_next_request_and_preserves_allowance(tmp_path):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from threading import Thread
    from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
    requests=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            raw=json.dumps({'output':[{'type':'message','content':[{'type':'output_text','text':'fixed'}]}],
                'usage':{'input_tokens':4,'output_tokens':3,'total_tokens':7}}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    budget,path=create(tmp_path,19)
    spec=AgentDriverSpec(kind='local_serve',base_url=f'http://127.0.0.1:{server.server_port}/v1',
        model='fixed-scripted-provider',api_protocol='responses',output_limit_parameter='max_output_tokens')
    # This scripted provider has fixed 4-input/3-output usage. Its exact bound
    # is not claimed to bound arbitrary real providers or arbitrary prompts.
    driver=OpenAICompatibleDriver(spec,budget=budget,request_token_bound=lambda path,raw:7)
    try:
        assert driver.complete('first',max_tokens=128000)=='fixed'
        assert driver.complete('second',max_tokens=128000)=='fixed'
        with pytest.raises(TokenBudgetRejected):driver.complete('third',max_tokens=128000)
        assert len(requests)==2 and all(r['max_output_tokens']==128000 for r in requests)
        assert restore(path,19).remaining().llm_tokens==5
        assert len(budget.ledger.of_kind(LedgerKind.LLM))==2
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)


def test_usage_charged_even_when_provider_has_no_valid_output(tmp_path):
    from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return b'{"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2}}'
    budget,_=create(tmp_path)
    driver=OpenAICompatibleDriver(AgentDriverSpec(kind='local_serve',base_url='http://localhost/v1',model='fixture'),
        budget=budget,request_token_bound=lambda path,raw:15,opener=lambda *args,**kwargs:Response())
    with pytest.raises(RuntimeError,match='choices'):driver.complete('bad content')
    assert budget.remaining().llm_tokens==90
    assert len(budget.ledger.of_kind(LedgerKind.LLM))==1


def test_duplicate_provider_usage_keys_do_not_create_a_false_receipt(tmp_path):
    from multivac_rsi.agent_driver import OpenAICompatibleDriver
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return b'{"usage":{"prompt_tokens":80,"prompt_tokens":0,"completion_tokens":0}}'
    budget,_=create(tmp_path)
    driver=OpenAICompatibleDriver.local_serve('http://localhost/v1',model='fixture',budget=budget,
        request_token_bound=lambda path,raw:100,opener=lambda *args,**kwargs:Response())
    with pytest.raises(ValueError,match='duplicate'):driver.complete('duplicate')
    assert budget.remaining().llm_tokens==0
    assert not budget.ledger.of_kind(LedgerKind.LLM)


def test_agent_context_does_not_add_an_estimate_to_exact_driver_usage(tmp_path):
    from multivac_rsi.agent import _MeteredLLM
    from multivac_rsi.agent_driver import OpenAICompatibleDriver
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return b'{"choices":[{"message":{"content":"done"}}],"usage":{"prompt_tokens":8,"completion_tokens":2}}'
    budget,_=create(tmp_path,10)
    driver=OpenAICompatibleDriver.local_serve('http://localhost/v1',model='fixture',budget=budget,
        request_token_bound=lambda path,raw:10,opener=lambda *args,**kwargs:Response())
    facade=_MeteredLLM(driver,budget)
    assert facade.complete('some very long text which should never be reestimated')=='done'
    assert budget.remaining().llm_tokens==0
    assert len(budget.ledger.of_kind(LedgerKind.LLM))==1
    with pytest.raises(TokenBudgetRejected):facade.complete('next')
    assert len(budget.ledger.of_kind(LedgerKind.REJECTED))==1
    assert not budget.ledger.of_kind(LedgerKind.PROVIDER_ERROR)
    other,_=create(tmp_path/'other')
    with pytest.raises(ValueError,match='different Agent context'):_MeteredLLM(driver,other)
    driver._request_budget.budget=other
    with pytest.raises(ValueError,match='changed during'):
        facade.complete('changed budget must not dispatch')
    assert other.remaining().llm_tokens==100


def test_unset_token_cap_meters_usage_without_a_cumulative_limit(tmp_path):
    budget,path=create(tmp_path,None)
    assert budget.remaining().llm_tokens is None and not budget.remaining().exhausted
    budget.reserve_tokens('large',10**9)
    assert budget.dispatch_token_request('large')
    budget.settle_token_request('large',123456)
    assert budget.token_request('large').actual_tokens==123456
    assert budget.remaining().llm_tokens is None
    assert restore(path,None).token_request('large').actual_tokens==123456
    assert budget.token_request('large').state=='settled'


def test_unset_token_cap_still_refuses_requests_after_the_deadline(tmp_path):
    clock=[0.0]
    budget=Budget(BudgetSpec(wall_s=10,llm_tokens=None),Ledger(tmp_path/'ledger.jsonl'),clock=lambda:clock[0])
    clock[0]=11
    with pytest.raises(TokenBudgetRejected):budget.reserve_tokens('late',1)


def test_example_task_packages_leave_the_token_cap_unset():
    from pathlib import Path
    from multivac_rsi.spec import TaskSpec
    for name in ("godel_gpqa_drop","rsibench_gpqa_diamond","posttrainbench_aime2025",
                 "anthropic_aar_sycophancy","ai4ai_dpo_preference_alignment"):
        raw=json.loads((Path(__file__).parents[1]/"examples/task_packages"/name/"task_spec.json").read_text())
        assert TaskSpec.from_dict(raw).budget.llm_tokens is None


def test_overrun_recorded_without_freezing_when_llm_tokens_uncapped(tmp_path):
    path = tmp_path / "ledger.jsonl"
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(path))
    budget.reserve_tokens("underestimated-bound", 5)
    budget.dispatch_token_request("underestimated-bound")
    saved = budget.settle_token_request("underestimated-bound", 9)
    assert saved.state == "overrun"
    assert saved.actual_tokens == 9
    restored = Budget.resume(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(path, load_existing=True))
    assert restored.token_request("underestimated-bound").state == "overrun"
    assert restored.token_request("underestimated-bound").actual_tokens == 9
    # Uncapped run must not freeze subsequent requests on bound underestimation.
    restored.reserve_tokens("next-request", 10)
    assert restored.dispatch_token_request("next-request") is True
