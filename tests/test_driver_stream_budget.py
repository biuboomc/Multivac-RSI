import json

import pytest

from multivac_rsi.budget import Budget,Ledger,LedgerKind,TokenBudgetRejected,TokenUsageUnresolved
from multivac_rsi.driver_requests import BudgetedDriverRequests,DriverRequestAlreadySent,DriverUsageUnavailable
from multivac_rsi.driver_streams import OpenAIStreamUsage
from multivac_rsi.spec import BudgetSpec


def frame(value,crlf=False):
    ending=b'\r\n' if crlf else b'\n'
    return b'data: '+json.dumps(value,ensure_ascii=False).encode()+ending+ending


def response_stream(status='completed'):
    return (b': heartbeat\r\n\r\n'+frame({'type':'response.created','response':{'id':'resp1','status':'in_progress'}},True)
        +frame({'type':'response.output_text.delta','delta':'中文 fragment'})
        +frame({'type':'response.'+status,'response':{'id':'resp1','status':status,
            'usage':{'input_tokens':20,'output_tokens':5,'total_tokens':25,
                'input_tokens_details':{'cached_tokens':10},'output_tokens_details':{'reasoning_tokens':3}}}}))


def chat_stream():
    return (frame({'id':'chat1','choices':[{'delta':{'content':'中文'}}],'usage':None})
        +frame({'id':'chat1','choices':[],'usage':{'prompt_tokens':20,'completion_tokens':5,'total_tokens':25,
            'prompt_tokens_details':None,'completion_tokens_details':{'reasoning_tokens':3}}})+b'data: [DONE]\n\n')


def gateway(tmp_path,tokens=100):
    path=tmp_path/'ledger.jsonl'
    budget=Budget(BudgetSpec(wall_s=600,llm_tokens=tokens),Ledger(path))
    return BudgetedDriverRequests(budget),budget,path


@pytest.mark.parametrize('protocol,wire',[('responses',response_stream()),('chat_completions',chat_stream())])
@pytest.mark.parametrize('size',[1,2,17,4096])
def test_every_chunk_boundary_preserves_bytes_and_charges_once(tmp_path,protocol,wire,size):
    gate,budget,path=gateway(tmp_path)
    calls=[]
    def send():calls.append(1);return [wire[i:i+size] for i in range(0,len(wire),size)]
    output=list(gate.execute_stream(operation=protocol,payload=b'input',token_bound=60,
        protocol=protocol,request_id='stream',send=send))
    assert b''.join(output)==wire and calls==[1]
    assert budget.remaining().llm_tokens==75
    assert len(budget.ledger.of_kind(LedgerKind.LLM))==1
    restored=Budget.resume(budget.spec,Ledger(path,load_existing=True))
    assert restored.remaining().llm_tokens==75
    with pytest.raises(DriverRequestAlreadySent):
        list(BudgetedDriverRequests(restored).execute_stream(operation=protocol,payload=b'input',token_bound=60,
            protocol=protocol,request_id='stream',send=send))
    assert calls==[1]


def test_admission_happens_before_sender_and_preserves_unused_allowance(tmp_path):
    gate,budget,_=gateway(tmp_path,59)
    iterator=gate.execute_stream(operation='responses',payload=b'input',token_bound=60,
        protocol='responses',send=lambda:pytest.fail('not affordable; must not send'))
    assert budget.remaining().llm_tokens==59
    with pytest.raises(TokenBudgetRejected):next(iterator)
    assert not budget.ledger.of_kind(LedgerKind.LLM_REQUEST)


@pytest.mark.parametrize('wire,protocol',[
    (frame({'type':'response.created','response':{'id':'resp1','usage':{'input_tokens':20,'output_tokens':5}}}), 'responses'),
    (chat_stream().removesuffix(b'data: [DONE]\n\n'),'chat_completions'),
    (b'data: [DONE]\n\n','chat_completions'),
    (response_stream().removesuffix(b'\n'),'responses')])
def test_partial_usage_never_becomes_a_terminal_receipt(tmp_path,wire,protocol):
    gate,budget,path=gateway(tmp_path)
    with pytest.raises(DriverUsageUnavailable):
        list(gate.execute_stream(operation=protocol,payload=b'input',token_bound=60,protocol=protocol,
            request_id='partial',send=lambda:[wire]))
    assert budget.token_request('partial').state=='uncertain'
    assert Budget.resume(budget.spec,Ledger(path,load_existing=True)).remaining().llm_tokens==40
    assert not budget.ledger.of_kind(LedgerKind.LLM)


def test_consumer_close_before_terminal_retains_bound_and_closes_sender(tmp_path):
    gate,budget,_=gateway(tmp_path);closed=[]
    def send():
        try:
            yield frame({'type':'response.created','response':{'id':'resp1'}})
            yield response_stream()
        finally:closed.append(True)
    iterator=gate.execute_stream(operation='responses',payload=b'input',token_bound=60,protocol='responses',
        request_id='disconnect',send=send)
    next(iterator);iterator.close()
    assert closed==[True] and budget.token_request('disconnect').state=='uncertain'
    assert budget.remaining().llm_tokens==40


def test_consumer_close_after_terminal_still_charges_known_usage(tmp_path):
    gate,budget,_=gateway(tmp_path)
    iterator=gate.execute_stream(operation='responses',payload=b'input',token_bound=60,protocol='responses',
        request_id='known',send=lambda:iter([response_stream(),b': late heartbeat\n\n']))
    next(iterator);iterator.close()
    assert budget.token_request('known').state=='settled'
    assert budget.remaining().llm_tokens==75


def test_transport_failure_after_terminal_does_not_discard_receipt(tmp_path):
    gate,budget,_=gateway(tmp_path);calls=[]
    def send():
        calls.append(True)
        yield response_stream()
        raise ConnectionResetError('after completed frame')
    with pytest.raises(ConnectionResetError):
        list(gate.execute_stream(operation='responses',payload=b'input',token_bound=60,protocol='responses',
            request_id='known-failure',send=send))
    assert calls==[True] and budget.remaining().llm_tokens==75
    assert budget.token_request('known-failure').state=='settled'


@pytest.mark.parametrize('status',['failed','incomplete'])
def test_failed_response_can_have_known_billable_usage(tmp_path,status):
    gate,budget,_=gateway(tmp_path)
    list(gate.execute_stream(operation='responses',payload=b'input',token_bound=60,protocol='responses',
        request_id='failure',send=lambda:[response_stream(status)]))
    assert budget.remaining().llm_tokens==75


@pytest.mark.parametrize('wire,protocol',[
    (b'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":50,"input_tokens":0,"output_tokens":0}}}\n\n','responses'),
    (frame({'type':'response.completed','response':{'status':'in_progress','usage':{'input_tokens':1,'output_tokens':2}}}),'responses'),
    (frame({'type':'response.created','response':{'id':'a'}})+response_stream(),'responses'),
    (chat_stream()+frame({'id':'chat1','usage':{'prompt_tokens':20,'completion_tokens':5}}),'chat_completions'),
    (frame({'id':'chat1','usage':{'prompt_tokens':1,'completion_tokens':2}})+chat_stream(),'chat_completions')])
def test_invalid_stream_is_poisoned_and_cannot_reuse_an_earlier_receipt(tmp_path,wire,protocol):
    gate,budget,_=gateway(tmp_path)
    with pytest.raises(DriverUsageUnavailable):
        list(gate.execute_stream(operation=protocol,payload=b'input',token_bound=60,protocol=protocol,
            request_id='invalid',send=lambda:[wire]))
    assert budget.token_request('invalid').state=='uncertain'
    assert not budget.ledger.of_kind(LedgerKind.LLM)


def test_sse_multiline_data_and_split_crlf():
    parser=OpenAIStreamUsage('chat_completions')
    wire=(b'data: {"id":"x",\r\ndata: "usage":{"prompt_tokens":20,"completion_tokens":5}}\r\n\r\n'
          b'data: [DONE]\r\n\r\n')
    for byte in wire:parser.feed(bytes([byte]))
    assert parser.finish()['usage']=={'prompt_tokens':20,'completion_tokens':5}


def test_event_and_chunk_bounds_are_independent():
    parser=OpenAIStreamUsage('responses',max_event_bytes=8)
    with pytest.raises(DriverUsageUnavailable):parser.feed(b'data: 12345')
    parser=OpenAIStreamUsage('responses',max_chunk_bytes=8)
    with pytest.raises(DriverUsageUnavailable):parser.feed(b':123456789\n\n')


def test_stream_settlement_fsync_failure_never_resends(tmp_path,monkeypatch):
    import os
    gate,budget,path=gateway(tmp_path);calls=[];count=[0];original=os.fsync
    def fsync(fd):
        count[0]+=1
        if count[0]==3:raise OSError('terminal fsync uncertainty')
        original(fd)
    monkeypatch.setattr(os,'fsync',fsync)
    def send():calls.append(True);return [response_stream()]
    options=dict(operation='responses',payload=b'input',token_bound=60,protocol='responses',request_id='fsync',send=send)
    with pytest.raises(OSError):list(gate.execute_stream(**options))
    restored=Budget.resume(budget.spec,Ledger(path,load_existing=True))
    assert restored.remaining().llm_tokens==75
    with pytest.raises(DriverRequestAlreadySent):list(BudgetedDriverRequests(restored).execute_stream(**options))
    assert calls==[True]


def test_real_http_stream_preserves_body_and_blocks_next_upstream(tmp_path):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from threading import Thread
    from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
    seen=[];wire=response_stream()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            seen.append(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200);self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(wire)));self.end_headers()
            for i in range(0,len(wire),17):
                self.wfile.write(wire[i:i+17]);self.wfile.flush()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    worker=Thread(target=server.serve_forever,daemon=True);worker.start()
    gate,budget,_=gateway(tmp_path,60)
    spec=AgentDriverSpec(kind='local_serve',model='scripted',base_url=f'http://127.0.0.1:{server.server_port}/v1',
        api_protocol='responses',output_limit_parameter='max_output_tokens',timeout_s=7200)
    driver=OpenAICompatibleDriver(spec,budget=budget,request_token_bound=lambda path,raw:40)
    payload=json.dumps({'model':'scripted','input':'fixed scripted input','stream':True,'max_output_tokens':128000}).encode()
    try:
        assert b''.join(driver.stream_request(payload))==wire
        assert budget.remaining().llm_tokens==35
        with pytest.raises(TokenBudgetRejected):list(driver.stream_request(payload))
        assert seen==[payload]
        assert json.loads(seen[0])['max_output_tokens']==128000
    finally:
        server.shutdown();server.server_close();worker.join(timeout=5)


def test_duplicate_request_model_is_rejected_before_admission(tmp_path):
    from multivac_rsi.agent_driver import OpenAICompatibleDriver
    _,budget,_=gateway(tmp_path)
    driver=OpenAICompatibleDriver.local_serve('http://localhost/v1',model='scripted',budget=budget,
        request_token_bound=lambda path,raw:pytest.fail('ambiguous request must not reach admission'),
        opener=lambda *args,**kwargs:pytest.fail('must not send'))
    with pytest.raises(ValueError,match='duplicate'):
        driver.stream_request(b'{"stream":true,"model":"other","model":"scripted"}')
    assert not budget.ledger.of_kind(LedgerKind.LLM_REQUEST)


def test_scoped_proxy_forwards_a_nonstreaming_visual_chat_request(tmp_path):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from threading import Thread
    from urllib.request import Request,urlopen
    from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy

    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            seen.append((self.headers.get('Authorization'),self.rfile.read(int(self.headers['Content-Length']))))
            body=json.dumps({'choices':[{'message':{'content':'accepted'}}],
                             'usage':{'prompt_tokens':4,'completion_tokens':2,'total_tokens':6}}).encode()
            self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    _,budget,_=gateway(tmp_path,100)
    spec=AgentDriverSpec(kind='local_serve',model='visual-model',base_url=f'http://127.0.0.1:{server.server_port}/v1',
        api_protocol='chat_completions',output_limit_parameter='max_tokens')
    driver=OpenAICompatibleDriver(spec,api_key='upstream-test-key',budget=budget,request_token_bound=lambda path,raw:30)
    image='data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLkYQAAAABJRU5ErkJggg=='
    payload=json.dumps({'model':'visual-model','max_tokens':8,'messages':[{'role':'user','content':[
        {'type':'text','text':'visual test'},{'type':'image_url','image_url':{'url':image,'detail':'low'}}]}]}).encode()
    try:
        with DriverStreamProxy(driver) as proxy:
            request=Request(proxy.base_url+'/chat/completions',data=payload,
                headers={'Authorization':'Bearer '+proxy.api_key,'Content-Type':'application/json'})
            with urlopen(request) as response:
                assert json.loads(response.read())['choices'][0]['message']['content']=='accepted'
        assert budget.remaining().llm_tokens==94
        assert seen==[('Bearer upstream-test-key',payload)]
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)


@pytest.mark.parametrize('protocol,wire,path',[
    ('responses',response_stream(),'/responses'),('chat_completions',chat_stream(),'/chat/completions')])
def test_scoped_http_proxy_hides_upstream_key_and_blocks_unaffordable_request(tmp_path,protocol,wire,path):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from threading import Thread
    from urllib.request import Request,urlopen
    from urllib.error import HTTPError
    from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            seen.append((self.headers.get('Authorization'),self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200);self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(wire)));self.end_headers();self.wfile.write(wire)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    _,budget,_=gateway(tmp_path,60)
    spec=AgentDriverSpec(kind='local_serve',model='scripted',base_url=f'http://127.0.0.1:{server.server_port}/v1',
        api_protocol=protocol,output_limit_parameter='max_output_tokens' if protocol=='responses' else 'max_tokens')
    driver=OpenAICompatibleDriver(spec,api_key='upstream-test-key',budget=budget,request_token_bound=lambda path,raw:40)
    payload=json.dumps({'model':'scripted','stream':True,'input':'fixed'}).encode()
    try:
        with DriverStreamProxy(driver) as proxy:
            def request(key):return Request(proxy.base_url+path,data=payload,
                headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
            with pytest.raises(HTTPError) as denied:urlopen(request('wrong-key'))
            assert denied.value.code==401 and not seen
            with urlopen(request(proxy.api_key)) as response:assert response.read()==wire
            assert budget.remaining().llm_tokens==35
            with pytest.raises(HTTPError) as exhausted:urlopen(request(proxy.api_key))
            assert exhausted.value.code==402
            assert json.load(exhausted.value)['error']['code']=='budget_exhausted'
            assert seen==[('Bearer upstream-test-key',payload)]
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)


def test_scoped_http_proxy_forwards_nonstreaming_chat_completion(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.request import Request, urlopen
    from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy

    seen = []
    response = {
        "choices": [{"message": {"role": "assistant", "content": "graded"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            seen.append((self.headers.get("Authorization"), self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _, budget, _ = gateway(tmp_path, 60)
    spec = AgentDriverSpec(kind="local_serve", model="scripted", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                           api_protocol="chat_completions", output_limit_parameter="max_tokens")
    driver = OpenAICompatibleDriver(spec, api_key="upstream-test-key", budget=budget,
                                    request_token_bound=lambda path, raw: 40)
    payload = json.dumps({"model": "scripted", "messages": [{"role": "user", "content": "grade"}],
                          "max_tokens": 8}).encode()
    try:
        with DriverStreamProxy(driver) as proxy:
            request = Request(proxy.base_url + "/chat/completions", data=payload,
                              headers={"Authorization": "Bearer " + proxy.api_key, "Content-Type": "application/json"})
            with urlopen(request) as result:
                assert json.load(result) == response
        assert seen == [("Bearer upstream-test-key", payload)]
        assert budget.remaining().llm_tokens == 55
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_scoped_http_proxy_normalizes_a_nonstreaming_judge_output_limit_dialect(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.request import Request, urlopen
    from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy

    seen = []
    response = {
        "choices": [{"message": {"role": "assistant", "content": "graded"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _, budget, _ = gateway(tmp_path, 60)
    spec = AgentDriverSpec(kind="local_serve", model="scripted", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                           api_protocol="chat_completions", output_limit_parameter="max_completion_tokens")
    driver = OpenAICompatibleDriver(spec, api_key="upstream-test-key", budget=budget,
                                    request_token_bound=lambda path, raw: 40)
    payload = json.dumps({"model": "scripted", "messages": [{"role": "user", "content": "grade"}],
                          "max_tokens": 8}).encode()
    try:
        with DriverStreamProxy(driver) as proxy:
            request = Request(proxy.base_url + "/chat/completions", data=payload,
                              headers={"Authorization": "Bearer " + proxy.api_key, "Content-Type": "application/json"})
            with urlopen(request) as result:
                assert json.load(result) == response
        assert seen == [{"model": "scripted", "messages": [{"role": "user", "content": "grade"}],
                         "max_completion_tokens": 8}]
        assert budget.remaining().llm_tokens == 55
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_uncertain_stream_quarantines_retries_even_with_changed_body_after_restart(tmp_path):
    gate,budget,path=gateway(tmp_path);calls=[]
    options=dict(operation='responses',payload=b'original',token_bound=30,protocol='responses',
        request_id='unknown',reject_unresolved=True)
    def send():calls.append(True);return [frame({'type':'response.created'})]
    with pytest.raises(DriverUsageUnavailable):list(gate.execute_stream(send=send,**options))
    restored=Budget.resume(budget.spec,Ledger(path,load_existing=True))
    with pytest.raises(TokenUsageUnresolved):
        list(BudgetedDriverRequests(restored).execute_stream(operation='responses',payload=b'changed retry metadata',
            token_bound=30,protocol='responses',reject_unresolved=True,
            send=lambda:pytest.fail('unknown use must block replay')))
    assert calls==[True] and restored.remaining().llm_tokens==70


def test_inflight_equal_payload_does_not_admit_another_send(tmp_path):
    gate,budget,_=gateway(tmp_path)
    wire=frame({'type':'response.created'})
    first=gate.execute_stream(operation='responses',payload=b'same',token_bound=30,protocol='responses',
        reject_unresolved=True,request_id='first',send=lambda:[wire])
    next(first)
    with pytest.raises(TokenUsageUnresolved):
        list(gate.execute_stream(operation='responses',payload=b'same',token_bound=30,protocol='responses',
            reject_unresolved=True,send=lambda:pytest.fail('same in-flight request must not send')))
    first.close()
    assert budget.token_request('first').state=='uncertain'


def test_completed_identical_requests_are_not_mistaken_for_uncertain_retry(tmp_path):
    gate,budget,_=gateway(tmp_path)
    for i in range(2):
        list(gate.execute_stream(operation='responses',payload=b'same',token_bound=30,protocol='responses',
            reject_unresolved=True,request_id='completed-'+str(i),send=lambda:[response_stream()]))
    assert budget.remaining().llm_tokens==50 and len(budget.ledger.of_kind(LedgerKind.LLM))==2


def test_uncapped_budget_admits_new_requests_after_uncertain_usage(tmp_path):
    path=tmp_path/'ledger.jsonl'
    budget=Budget(BudgetSpec(wall_s=600,llm_tokens=None),Ledger(path))
    gate=BudgetedDriverRequests(budget)
    def broken():return [frame({'type':'response.created'})]
    with pytest.raises(DriverUsageUnavailable):
        list(gate.execute_stream(operation='responses',payload=b'first',token_bound=30,protocol='responses',
            request_id='unknown',send=broken,reject_unresolved=True))
    assert budget.token_request('unknown').state=='uncertain'
    assert b''.join(gate.execute_stream(operation='responses',payload=b'next',token_bound=30,protocol='responses',
        reject_unresolved=True,send=lambda:[response_stream()]))==response_stream()
    # A client resend of a body still in flight upstream is a new request.
    first=gate.execute_stream(operation='responses',payload=b'slow',token_bound=30,protocol='responses',
        reject_unresolved=True,request_id='slow-1',send=lambda:[response_stream()])
    next(first)
    assert budget.token_request('slow-1').state=='dispatched'
    assert b''.join(gate.execute_stream(operation='responses',payload=b'slow',token_bound=30,protocol='responses',
        reject_unresolved=True,send=lambda:[response_stream()]))==response_stream()
    first.close()


def test_proxy_reports_upstream_failure_as_retryable_without_text(tmp_path):
    from urllib.request import Request,urlopen
    from urllib.error import HTTPError
    from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy
    budget=Budget(BudgetSpec(wall_s=600,llm_tokens=None),Ledger(tmp_path/'ledger.jsonl'))
    def opener(request,timeout):
        raise HTTPError(request.full_url,503,'private upstream text',{},None)
    spec=AgentDriverSpec(kind='local_serve',model='scripted',base_url='http://127.0.0.1:9/v1',
        api_protocol='chat_completions',output_limit_parameter='max_tokens')
    driver=OpenAICompatibleDriver(spec,api_key='upstream-test-key',budget=budget,
        request_token_bound=lambda path,raw:40,opener=opener)
    failures=[]
    payload=json.dumps({'model':'scripted','stream':True,'messages':[]}).encode()
    with DriverStreamProxy(driver,on_failure=lambda **fields:failures.append(fields)) as proxy:
        request=Request(proxy.base_url+'/chat/completions',data=payload,
            headers={'Authorization':'Bearer '+proxy.api_key,'Content-Type':'application/json'})
        with pytest.raises(HTTPError) as failed:urlopen(request)
        assert failed.value.code==502
        body=json.load(failed.value)
        assert body['error']['code']=='driver_upstream_failed' and 'private' not in json.dumps(body)
        with pytest.raises(HTTPError) as again:urlopen(request)
        assert again.value.code==502  # Admitted and sent again, not quarantined.
    assert failures==[{'error_type':'HTTPError','http_status':503,'response_started':False}]*2


def test_all_zero_placeholder_usage_before_the_terminal_receipt_is_not_metered():
    # MiniMax attaches {"total_tokens":0,...} to every chunk, then a complete usage.
    parser=OpenAIStreamUsage('chat_completions')
    placeholder={'total_tokens':0,'total_characters':0}
    final={'prompt_tokens':209,'completion_tokens':14,'total_tokens':223,'completion_tokens_details':{'reasoning_tokens':13}}
    for usage in (placeholder,placeholder,final):
        parser.feed(b'data: '+json.dumps({'id':'m','choices':[],'usage':usage}).encode()+b'\n\n')
    parser.feed(b'data: [DONE]\n\n')
    assert parser.finish()['usage']==final
    for partial in ({'total_tokens':5},{'prompt_tokens':0,'total_tokens':0}):
        parser=OpenAIStreamUsage('chat_completions')
        with pytest.raises(DriverUsageUnavailable):
            parser.feed(b'data: '+json.dumps({'id':'m','usage':partial}).encode()+b'\n\n')


def test_azure_content_filter_preamble_does_not_bind_the_response_identity():
    # Measured 2026-11-15 on gpt-5.4-mini-azure through the site gateway: the
    # first chunk is {"id":"","choices":[],"prompt_filter_results":[...]}.
    parser=OpenAIStreamUsage('chat_completions')
    parser.feed(b'data: '+json.dumps({'id':'','object':'','created':0,'model':'','choices':[],
                                      'prompt_filter_results':[{'prompt_index':0}]}).encode()+b'\n\n')
    parser.feed(b'data: '+json.dumps({'id':'chatcmpl-a','choices':[{'index':0,'delta':{'content':'OK'}}]}).encode()+b'\n\n')
    final={'prompt_tokens':13,'completion_tokens':2,'total_tokens':15}
    parser.feed(b'data: '+json.dumps({'id':'chatcmpl-a','choices':[],'usage':final}).encode()+b'\n\n')
    parser.feed(b'data: [DONE]\n\n')
    assert parser.finish()['usage']==final


@pytest.mark.parametrize('chunk',[
    {'id':'','choices':[]},                                            # no filter results: not the preamble
    {'id':'','choices':[{'index':0,'delta':{'content':'x'}}],'prompt_filter_results':[]},  # carries content
    {'id':'','choices':[],'prompt_filter_results':[],'usage':{'prompt_tokens':1,'completion_tokens':1}},
])
def test_an_empty_identity_that_is_not_the_azure_preamble_is_still_refused(chunk):
    parser=OpenAIStreamUsage('chat_completions')
    with pytest.raises(DriverUsageUnavailable):
        parser.feed(b'data: '+json.dumps(chunk).encode()+b'\n\n')


# ---------------------------------------------- a stream's own stop reason

def _settled_reply(tmp_path,protocol,wire):
    gate,budget,_=gateway(tmp_path)
    list(gate.execute_stream(operation=protocol,payload=b'input',token_bound=60,protocol=protocol,
        request_id='reason',send=lambda:[wire]))
    (row,)=budget.ledger.of_kind(LedgerKind.LLM)
    return row.data.get('reply') or {}


def test_a_chat_stream_settles_with_the_stop_reason_its_last_choice_named(tmp_path):
    # The reason rides on the last content chunk; the usage chunk after it has
    # no choices. Settling from usage alone recorded it as unknown.
    wire=(frame({'id':'chat1','choices':[{'index':0,'delta':{'content':'x'},'finish_reason':None}]})
        +frame({'id':'chat1','choices':[{'index':0,'delta':{},'finish_reason':'length'}]})
        +frame({'id':'chat1','choices':[],'usage':{'prompt_tokens':20,'completion_tokens':5,
            'completion_tokens_details':{'reasoning_tokens':5}}})+b'data: [DONE]\n\n')
    reply=_settled_reply(tmp_path,'chat_completions',wire)
    assert reply['finish_reason']=='length' and reply['reasoning_tokens']==5


def test_a_messages_stream_settles_with_its_delta_stop_reason(tmp_path):
    wire=(frame({'type':'message_start','message':{'id':'m1','usage':{'input_tokens':20,'output_tokens':1}}})
        +frame({'type':'content_block_delta','delta':{'type':'text_delta','text':'x'}})
        +frame({'type':'message_delta','delta':{'stop_reason':'max_tokens'},'usage':{'output_tokens':5}})
        +frame({'type':'message_stop'}))
    assert _settled_reply(tmp_path,'messages',wire)['finish_reason']=='max_tokens'


def test_a_responses_stream_settles_with_its_incomplete_reason(tmp_path):
    wire=frame({'type':'response.incomplete','response':{'id':'r1','status':'incomplete',
        'incomplete_details':{'reason':'max_output_tokens'},'usage':{'input_tokens':20,'output_tokens':5}}})
    assert _settled_reply(tmp_path,'responses',wire)['finish_reason']=='max_output_tokens'
    assert _settled_reply(tmp_path/'b','responses',response_stream())['finish_reason']=='completed'


def test_a_stream_that_names_no_reason_still_settles_with_its_counts(tmp_path):
    reply=_settled_reply(tmp_path,'chat_completions',chat_stream())
    assert 'finish_reason' not in reply and reply['completion_tokens']==5
