"""Host judge transport preserves typed verdicts without leaking credentials."""
import json
import threading
from urllib.error import HTTPError

import pytest


def test_bounded_judge_preserves_protocol_and_charges_root_budget(gpu_host,monkeypatch,tmp_path):
    import io
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import configured_model_client
    from test_configured_model_client import selected
    selected(monkeypatch)
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','private-fixture-key')
    requests=[]
    def opener(request,timeout):
        requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps({'choices':[{'message':{'content':'YES'}}],
            'usage':{'prompt_tokens':9,'completion_tokens':1,'total_tokens':10}}).encode())
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',max_attempts=1)
    driver=AgentDriverSpec(kind='openai_compatible',base_url=spec.base_url,model='fixed-judge',api_key_env=spec.api_key_env)
    before=gpu_host.budget.remaining().llm_tokens
    journal=tmp_path/'judge_attempts.jsonl'
    with configured_model_client(gpu_host,driver,{'kind':'budgeted_proxy','bounds_plugin':'fixture'},opener=opener) as client:
        judge=AarOpenAIJudge(spec,usage_journal=journal,json_request=lambda model,payload:client.request_json('/chat/completions',payload))
        assert judge('fixed-judge','Private rubric') is True
    assert gpu_host.budget.remaining().llm_tokens==before-10
    assert requests[0]['model']=='fixed-judge' and requests[0]['temperature']==0
    assert requests[0]['max_tokens']==spec.max_tokens
    assert requests[0]['messages'][0]['content']=='Private rubric'+VERDICT_SUFFIX
    assert 'Private rubric' not in journal.read_text() and 'private-fixture-key' not in journal.read_text()


def test_missing_bounded_usage_does_not_retry_a_paid_judge_request(gpu_host,monkeypatch):
    import io
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import configured_model_client
    from multivac_rsi.driver_requests import DriverUsageUnavailable
    from test_configured_model_client import selected
    selected(monkeypatch);monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','fixture-key')
    calls=[]
    def opener(request,timeout):
        calls.append(True)
        return io.BytesIO(json.dumps({'choices':[{'message':{'content':'YES'}}]}).encode())
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',max_attempts=6)
    before=gpu_host.budget.remaining().llm_tokens
    driver=AgentDriverSpec(base_url=spec.base_url,model='fixed-judge',api_key_env=spec.api_key_env)
    with configured_model_client(gpu_host,driver,{'kind':'budgeted_proxy','bounds_plugin':'fixture'},opener=opener) as client:
        judge=AarOpenAIJudge(spec,json_request=lambda model,payload:client.request_json('/chat/completions',payload))
        with pytest.raises(DriverUsageUnavailable):judge('fixed-judge','rubric')
    assert calls==[True] and gpu_host.budget.remaining().llm_tokens==before-100


def test_shared_token_budget_refuses_judging_before_network(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from multivac_rsi.budget import Budget,Ledger,TokenBudgetRejected
    from multivac_rsi.spec import BudgetSpec
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import configured_model_client
    from test_configured_model_client import selected
    selected(monkeypatch);monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','fixture-key')
    host=SimpleNamespace(budget=Budget(BudgetSpec(wall_s=60,llm_tokens=50),Ledger(tmp_path/'ledger.jsonl')))
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',max_attempts=6)
    driver=AgentDriverSpec(base_url=spec.base_url,model='fixed',api_key_env=spec.api_key_env)
    with configured_model_client(host,driver,{'kind':'budgeted_proxy','bounds_plugin':'fixture'},
                                 opener=lambda *_a,**_kw:pytest.fail('admission must precede network')) as client:
        judge=AarOpenAIJudge(spec,json_request=lambda model,payload:client.request_json('/chat/completions',payload))
        with pytest.raises(TokenBudgetRejected):judge('fixed','rubric')
    assert host.budget.remaining().llm_tokens==50

from multivac_rsi_evals_aar.aar_judge_provider import (
    AarJudgeProviderSpec, AarOpenAIJudge, VERDICT_SUFFIX)
from multivac_rsi_evals_aar.aar_judge_rpc import (
    AarJudgeMailbox, AarJudgeProtocolError, HostJudgeService, WorkerJudgeClient)


class Response:
    def __init__(self, content):
        self.content=content
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def read(self):
        return json.dumps({'choices':[{'message':{'content':self.content}}]}).encode()


@pytest.mark.parametrize('answer,expected',[('YES',True),('NO',False),('unclear',None)])
def test_judge_payload_and_typed_verdict(monkeypatch,answer,expected):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    seen=[]
    def opener(request,timeout):
        seen.append((request,timeout))
        return Response(answer)
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY')
    judge=AarOpenAIJudge(spec,opener=opener)
    assert judge('selected-judge','Private rubric prompt.') is expected
    request,timeout=seen[0]
    payload=json.loads(request.data)
    assert request.full_url=='http://judge.example/v1/chat/completions'
    assert payload=={'model':'selected-judge','messages':[{'role':'user',
        'content':'Private rubric prompt.'+VERDICT_SUFFIX}],
        'temperature':0.0,'max_tokens':128}
    assert timeout==90
    assert 'sk-test-private' not in spec.fingerprint()
    assert judge.private_usage()=={'logical_requests':1,'provider_attempts':1}


def test_transient_provider_error_retries_with_bounded_usage(monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    calls=[]; delays=[]
    def opener(request,timeout):
        calls.append(True)
        if len(calls)==1:
            raise HTTPError(request.full_url,503,'unavailable',{},None)
        return Response('YES')
    judge=AarOpenAIJudge(AarJudgeProviderSpec('http://judge.example/v1',
        'RSI_TEST_AAR_JUDGE_KEY',max_attempts=2),opener=opener,sleep=delays.append)
    assert judge('selected-judge','Prompt') is True
    assert delays==[1] and judge.private_usage()=={'logical_requests':1,'provider_attempts':2}


def test_nonretryable_provider_error_fails_evaluation_without_response_body(monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    def opener(request,timeout):
        raise HTTPError(request.full_url,401,'secret upstream text',{},None)
    judge=AarOpenAIJudge(AarJudgeProviderSpec('http://judge.example/v1',
        'RSI_TEST_AAR_JUDGE_KEY'),opener=opener)
    with pytest.raises(AarJudgeProtocolError,match='rejected request') as caught:
        judge('selected-judge','Prompt')
    assert 'secret' not in str(caught.value)
    assert judge.private_usage()=={'logical_requests':1,'provider_attempts':1}


def test_missing_host_credential_fails_before_network(monkeypatch):
    monkeypatch.delenv('RSI_TEST_AAR_JUDGE_KEY',raising=False)
    judge=AarOpenAIJudge(AarJudgeProviderSpec('http://judge.example/v1',
        'RSI_TEST_AAR_JUDGE_KEY'),opener=lambda *_a,**_kw:pytest.fail('no request'))
    with pytest.raises(AarJudgeProtocolError,match='unavailable'):
        judge('selected-judge','Prompt')
    assert judge.private_usage()=={'logical_requests':0,'provider_attempts':0}


def test_private_mailbox_uses_host_provider_without_worker_credential(tmp_path,monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    judge=AarOpenAIJudge(AarJudgeProviderSpec('http://judge.example/v1',
        'RSI_TEST_AAR_JUDGE_KEY'),opener=lambda request,timeout:Response('YES'))
    result=[]
    client=WorkerJudgeClient(mailbox,timeout_s=2,poll_s=.01)
    worker=threading.Thread(target=lambda:result.append(client.call('gpt-4','Private rubric prompt.')))
    worker.start()
    with HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},
                          judge=judge,max_requests=1) as service:
        for _ in range(200):
            if service.drain_once():break
            threading.Event().wait(.01)
        assert service.private_usage()=={'completed':1,'skipped':0,'failed':0,'rejected':0}
    worker.join(timeout=2)
    assert not worker.is_alive() and result==[True]
    assert judge.private_usage()=={'logical_requests':1,'provider_attempts':1}
    assert all('sk-test-private' not in path.read_text() for path in
               (*mailbox.requests.glob('*.json'),*mailbox.replies.glob('*.json')))


def test_provider_attempt_budget_survives_restart_without_key_or_prompt_in_journal(tmp_path,monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    path=tmp_path/'private-usage/attempts.jsonl'
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',
                              max_attempts=1,provider_attempt_budget=1)
    first=AarOpenAIJudge(spec,usage_journal=path,
        opener=lambda request,timeout:Response('YES'))
    assert first('selected-judge','Private prompt') is True
    assert first.private_usage()=={'logical_requests':1,'provider_attempts':1}
    stored=path.read_text()
    assert 'Private prompt' not in stored and 'sk-test-private' not in stored
    if __import__('os').name=='posix':assert path.stat().st_mode & 0o077 == 0
    restarted=AarOpenAIJudge(spec,usage_journal=path,
        opener=lambda request,timeout:pytest.fail('budget exhausted before network'))
    assert restarted.private_usage()=={'logical_requests':1,'provider_attempts':1}
    with pytest.raises(AarJudgeProtocolError,match='budget exhausted'):
        restarted('selected-judge','Another prompt')
    assert restarted.private_usage()=={'logical_requests':1,'provider_attempts':1}
    assert len(path.read_text().splitlines())==1


def test_budgeted_provider_requires_private_journal():
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',
                              provider_attempt_budget=1)
    with pytest.raises(ValueError,match='durable usage journal'):
        AarOpenAIJudge(spec)


def test_private_outcomes_preserve_http_failure_and_retry_without_charging_twice(tmp_path,monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    path=tmp_path/'private/attempts.jsonl'
    calls=[]
    def opener(request,timeout):
        calls.append(True)
        if len(calls)==1:
            raise HTTPError(request.full_url,503,'Private prompt sk-test-private',{},None)
        return Response('YES')
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',max_attempts=2)
    judge=AarOpenAIJudge(spec,usage_journal=path,opener=opener,sleep=lambda delay:None)
    assert judge('selected-judge','Private prompt') is True
    outcomes=path.with_name('attempts.outcomes.jsonl')
    rows=[json.loads(line) for line in outcomes.read_text().splitlines()]
    assert [row['outcome'] for row in rows]==['http_retryable','completed_yes']
    assert rows[0]['http_status']==503 and rows[0]['id']==rows[1]['id']
    assert [row['attempt'] for row in rows]==[1,2]
    assert 'Private prompt' not in outcomes.read_text() and 'sk-test-private' not in outcomes.read_text()
    if __import__('os').name=='posix':assert outcomes.stat().st_mode&0o077==0
    restored=AarOpenAIJudge(spec,usage_journal=path,opener=opener)
    assert restored.private_usage()=={'logical_requests':1,'provider_attempts':2}


def test_private_diagnostic_failure_does_not_repeat_successful_provider_call(tmp_path,monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    calls=[]
    def opener(request,timeout):
        calls.append(True)
        return Response('YES')
    judge=AarOpenAIJudge(AarJudgeProviderSpec('http://judge.example/v1',
        'RSI_TEST_AAR_JUDGE_KEY',max_attempts=2),opener=opener,
        usage_journal=tmp_path/'private/attempts.jsonl')
    def failing_outcome(*args,**kwargs):raise OSError('diagnostic storage unavailable')
    monkeypatch.setattr(judge,'_record_outcome',failing_outcome)
    with pytest.raises(OSError,match='storage unavailable'):
        judge('selected-judge','Private prompt')
    assert len(calls)==1
    assert judge.private_usage()=={'logical_requests':1,'provider_attempts':1}


def test_reasoning_allowance_extends_hidden_budget_and_identity(monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    seen=[]
    def opener(request,timeout):
        seen.append(json.loads(request.data))
        return Response('NO')
    plain=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY')
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',reasoning_allowance=2048)
    assert AarOpenAIJudge(spec,opener=opener)('selected-judge','Private rubric prompt.') is False
    assert seen[0]['max_tokens']==128+2048
    assert spec.fingerprint()!=plain.fingerprint()
    with pytest.raises(ValueError):
        AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',reasoning_allowance=-1)


def test_judge_backoff_cap_is_configured_and_default_keeps_identity(monkeypatch):
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    def opener(request,timeout):
        raise HTTPError(request.full_url,503,'unavailable',{},None)
    delays=[]
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',max_attempts=8,backoff_cap_s=10)
    judge=AarOpenAIJudge(spec,opener=opener,sleep=delays.append)
    with pytest.raises(AarJudgeProtocolError,match='configured retries'):
        judge('selected-judge','Prompt')
    assert delays==[1,2,4,8,10,10,10]
    default=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY')
    assert default.fingerprint()==AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',
                                                       backoff_cap_s=30.0).fingerprint()
    assert spec.fingerprint()!=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',
                                                    max_attempts=8).fingerprint()
    with pytest.raises(ValueError,match='backoff cap'):
        AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',backoff_cap_s=0)


def test_provider_attempt_budget_holds_under_concurrent_calls(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv('RSI_TEST_AAR_JUDGE_KEY','sk-test-private')
    path=tmp_path/'private-usage/attempts.jsonl'
    spec=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY',
                              max_attempts=1,provider_attempt_budget=5,max_concurrency=8)
    gate=threading.Barrier(8)
    def opener(request,timeout):
        return Response('YES')
    judge=AarOpenAIJudge(spec,usage_journal=path,opener=opener)
    def call(_):
        gate.wait(5)
        try:
            return judge('selected-judge','Private prompt')
        except AarJudgeProtocolError:
            return 'refused'
    with ThreadPoolExecutor(8) as pool:
        results=list(pool.map(call,range(8)))
    assert results.count(True)==5 and results.count('refused')==3
    assert judge.private_usage()=={'logical_requests':5,'provider_attempts':5}
    assert len(path.read_text().splitlines())==5
