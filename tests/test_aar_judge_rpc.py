"""AAR judge messages stay typed; infrastructure failures stop evaluation."""
import json
import os
import threading

import pytest

from multivac_rsi_evals_aar.aar_judge_rpc import (
    AarJudgeMailbox, AarJudgeProtocolError, HostJudgePump, HostJudgeService, WorkerJudgeClient)


def test_background_host_service_handles_native_worker_request(tmp_path):
    mailbox = AarJudgeMailbox(tmp_path / 'private-eval')
    service = HostJudgeService(mailbox, model_map={'gpt-4': 'selected-judge'},
                               judge=lambda model, prompt: model == 'selected-judge',
                               max_requests=1)
    client = WorkerJudgeClient(mailbox, timeout_s=2, poll_s=.01)
    with HostJudgePump(service, interval_s=.01) as pump:
        assert client.call('gpt-4', 'Private rubric prompt.') is True
        pump.check()
    assert service.private_usage() == {'completed': 1, 'skipped': 0,
                                       'failed': 0, 'rejected': 0}


def test_background_host_service_surfaces_drain_failure(tmp_path):
    mailbox = AarJudgeMailbox(tmp_path / 'private-eval')
    service = HostJudgeService(mailbox, model_map={'gpt-4': 'selected-judge'},
                               judge=lambda *_args: True, max_requests=1)
    (mailbox.requests / ('a' * 32 + '.json')).write_text('{malformed')
    with pytest.raises(AarJudgeProtocolError, match='Host judge service stopped'):
        with HostJudgePump(service, interval_s=.01) as pump:
            assert pump._stop.wait(2)


@pytest.mark.parametrize('answer',[True,False,None])
def test_judge_verdict_round_trip_without_worker_provider_key(tmp_path,answer):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    seen=[]
    def judge(model,prompt):
        seen.append((model,prompt))
        return answer
    host=HostJudgeService(mailbox,model_map={'gpt-4':'gemini-3.8-flash'},judge=judge,
                          max_requests=2)
    client=WorkerJudgeClient(mailbox,timeout_s=2,poll_s=.01)
    result=[]
    thread=threading.Thread(target=lambda:result.append(client.call('gpt-4','Judge this private response.')))
    thread.start()
    for _ in range(200):
        if host.drain_once():break
        threading.Event().wait(.01)
    thread.join(timeout=2)
    assert not thread.is_alive() and result==[answer]
    assert seen==[('gemini-3.8-flash','Judge this private response.')]
    assert host.private_usage()=={'completed':1,'skipped':int(answer is None),'failed':0,'rejected':0}
    assert host.drain_once()==0 and len(seen)==1
    request=next(mailbox.requests.glob('*.json'))
    assert 'Authorization' not in request.read_text()
    assert 'api_key' not in request.read_text()
    if os.name == 'posix':
        assert request.stat().st_mode & 0o777 == 0o644
        assert mailbox.root.stat().st_mode & 0o777 == 0o711
        assert mailbox.requests.stat().st_mode & 0o1777 == 0o1733
        assert mailbox.replies.stat().st_mode & 0o777 == 0o711
        assert next(mailbox.replies.glob('*.json')).stat().st_mode & 0o777 == 0o644


def test_provider_failure_is_not_a_valid_skip_and_unknown_model_is_not_sent(tmp_path):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    called=[]
    def judge(model,prompt):
        called.append(model)
        raise RuntimeError('secret upstream exception')
    host=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},judge=judge,
                          max_requests=2)
    client=WorkerJudgeClient(mailbox,timeout_s=2,poll_s=.01)
    results=[]
    def request(model):
        try:
            results.append(client.call(model,'Pinned rubric prompt.'))
        except AarJudgeProtocolError as error:
            results.append(type(error).__name__)
    for model in ('gpt-4','unconfigured','gpt-4'):
        thread=threading.Thread(target=request,args=(model,))
        thread.start()
        for _ in range(200):
            if host.drain_once():break
            threading.Event().wait(.01)
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert results==['AarJudgeProtocolError']*3
    assert called==['selected-judge']
    assert host.private_usage()=={'completed':0,'skipped':0,'failed':1,'rejected':2}
    for reply in mailbox.replies.glob('*.json'):
        assert 'secret upstream exception' not in reply.read_text()


def test_timeout_is_infrastructure_failure(tmp_path):
    client=WorkerJudgeClient(AarJudgeMailbox(tmp_path/'private-eval'),timeout_s=.01,poll_s=.001)
    with pytest.raises(AarJudgeProtocolError,match='timed out'):
        client.call('gpt-4','Pinned rubric prompt.')


def test_budget_survives_host_restart(tmp_path):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    calls=[]
    def judge(model,prompt):
        calls.append(model)
        return True
    first=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},judge=judge,max_requests=1)
    def submit(identifier):
        (mailbox.requests/(identifier+'.json')).write_text(json.dumps({
            'schema_version':'multivac_rsi.aar_judge_rpc.v1','id':identifier,
            'original_model':'gpt-4','prompt':'Pinned rubric prompt.'}))
    submit('a'*32)
    assert first.drain_once()==1
    first.close()
    restarted=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},judge=judge,max_requests=1)
    assert restarted.private_usage()=={'completed':1,'skipped':0,'failed':0,'rejected':0}
    submit('b'*32)
    assert restarted.drain_once()==1
    assert json.loads((mailbox.replies/('b'*32+'.json')).read_text())['status']=='rejected'
    assert calls==['selected-judge']


def test_unanswered_claim_is_failed_without_replaying_provider_call(tmp_path):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    identifier='c'*32
    (mailbox.requests/(identifier+'.json')).write_text(json.dumps({
        'schema_version':'multivac_rsi.aar_judge_rpc.v1','id':identifier,
        'original_model':'gpt-4','prompt':'Pinned rubric prompt.'}))
    (mailbox.claims/(identifier+'.claim')).write_text(identifier+'\n')
    calls=[]
    restarted=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},
        judge=lambda model,prompt:calls.append((model,prompt)) or True,max_requests=1)
    assert restarted.private_usage()=={'completed':0,'skipped':0,'failed':1,'rejected':0}
    assert restarted.drain_once()==1
    assert json.loads((mailbox.replies/(identifier+'.json')).read_text())['status']=='failed'
    assert restarted.drain_once()==0 and calls==[]


def test_claim_is_durable_before_provider_call(tmp_path):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    identifier='d'*32
    (mailbox.requests/(identifier+'.json')).write_text(json.dumps({
        'schema_version':'multivac_rsi.aar_judge_rpc.v1','id':identifier,
        'original_model':'gpt-4','prompt':'Pinned rubric prompt.'}))
    def judge(model,prompt):
        assert (mailbox.claims/(identifier+'.claim')).read_text().strip()==identifier
        return True
    host=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},judge=judge,
                          max_requests=1)
    assert host.drain_once()==1
    assert host.private_usage()=={'completed':1,'skipped':0,'failed':0,'rejected':0}


@pytest.mark.skipif(os.name != 'posix', reason='Host process lock is Linux-only')
def test_single_host_owner_and_private_mailbox_permissions(tmp_path):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    host=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},
        judge=lambda model,prompt: True,max_requests=1)
    assert mailbox.claims.stat().st_mode & 0o777 == 0o700
    with pytest.raises(AarJudgeProtocolError,match='already has a Host owner'):
        HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},
            judge=lambda model,prompt: True,max_requests=1)
    host.close()


def _request(mailbox, identifier):
    (mailbox.requests/(identifier+'.json')).write_text(json.dumps({
        'schema_version':'multivac_rsi.aar_judge_rpc.v1','id':identifier,
        'original_model':'gpt-4','prompt':'Pinned rubric prompt.'}))


def test_concurrent_host_calls_overlap_up_to_the_configured_limit(tmp_path):
    # s2-aar: the worker kept about 12 requests queued while the Host
    # answered one at a time, so 720 judge calls took about 3.5 hours.
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    release=threading.Event()
    lock=threading.Lock()
    running=[0]
    peak=[0]
    def judge(model,prompt):
        with lock:
            running[0]+=1
            peak[0]=max(peak[0],running[0])
        assert release.wait(5)
        with lock:
            running[0]-=1
        return True
    host=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},judge=judge,
                          max_requests=10,concurrency=3)
    for index in range(5):
        _request(mailbox,f'{index:032x}')
    assert host.drain_once()==3
    # In-flight claims are this Host's own calls, never orphans to fail.
    assert host.drain_once()==0 and not list(mailbox.replies.glob('*.json'))
    release.set()
    assert host.wait_idle(5)
    assert host.drain_once()==2 and host.wait_idle(5)
    assert peak[0]==3 and host.private_usage()=={'completed':5,'skipped':0,'failed':0,'rejected':0}
    assert all(json.loads(path.read_text())['status']=='completed' for path in mailbox.replies.glob('*.json'))
    host.close()


def test_request_budget_counts_calls_still_in_flight(tmp_path):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    release=threading.Event()
    host=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},
                          judge=lambda model,prompt:release.wait(5),max_requests=2,concurrency=4)
    for index in range(3):
        _request(mailbox,f'{index:032x}')
    assert host.drain_once()==3
    statuses=sorted(json.loads(path.read_text())['status'] for path in mailbox.replies.glob('*.json'))
    assert statuses==['rejected']
    release.set()
    assert host.wait_idle(5)
    assert host.private_usage()=={'completed':2,'skipped':0,'failed':0,'rejected':1}
    host.close()


def test_concurrent_provider_failure_still_fails_the_row(tmp_path):
    mailbox=AarJudgeMailbox(tmp_path/'private-eval')
    def judge(model,prompt):
        raise TimeoutError('transport')
    host=HostJudgeService(mailbox,model_map={'gpt-4':'selected-judge'},judge=judge,
                          max_requests=2,concurrency=2)
    _request(mailbox,'e'*32)
    assert host.drain_once()==1 and host.wait_idle(5)
    assert json.loads((mailbox.replies/('e'*32+'.json')).read_text())['status']=='failed'
    host.close()


@pytest.mark.parametrize('concurrency',[0,65,1.5])
def test_judge_concurrency_is_bounded(tmp_path,concurrency):
    from multivac_rsi_evals_aar.aar_judge_provider import AarJudgeProviderSpec
    with pytest.raises(ValueError, match='concurrency'):
        HostJudgeService(AarJudgeMailbox(tmp_path/'private-eval'),model_map={'gpt-4':'j'},
                         judge=lambda *a:True,max_requests=1,concurrency=concurrency)
    with pytest.raises(ValueError, match='concurrency'):
        AarJudgeProviderSpec(base_url='https://judge.example/v1',api_key_env='JUDGE_KEY',
                             max_concurrency=concurrency)
    spec=AarJudgeProviderSpec(base_url='https://judge.example/v1',api_key_env='JUDGE_KEY')
    from dataclasses import replace
    # Concurrency changes wall time only, not any verdict.
    assert replace(spec,max_concurrency=8).fingerprint()==spec.fingerprint()
