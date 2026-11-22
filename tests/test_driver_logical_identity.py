import json
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import pytest
from test_driver_stream_budget import gateway,response_stream
from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
from multivac_rsi.driver_proxy import DriverStreamProxy,validate_request_identity


def test_proxy_retry_and_restart_never_redispatch_same_identity(tmp_path,monkeypatch):
    _,budget,_=gateway(tmp_path,200)
    driver=OpenAICompatibleDriver(AgentDriverSpec(kind='local_serve',model='fixture',base_url='http://controlled.invalid/v1',
        api_protocol='responses',output_limit_parameter='max_output_tokens'),budget=budget,request_token_bound=lambda path,raw:40)
    sent=[]
    def send(path,raw):sent.append(raw);return iter([response_stream()])
    monkeypatch.setattr(driver,'_send_stream_request',send)
    payload=json.dumps({'model':'fixture','stream':True,'input':'test'}).encode()
    def request(proxy,key,raw=payload):
        headers={'Authorization':'Bearer '+proxy.api_key,'Content-Type':'application/json'}
        if key is not None:headers['Idempotency-Key']=key
        return Request(proxy.base_url+'/responses',data=raw,headers=headers)
    options={'request_identity_header':'Idempotency-Key','request_identity_namespace':'root-driver'}
    with DriverStreamProxy(driver,**options) as proxy:
        for key in (None,'invalid key'):
            with pytest.raises(HTTPError) as error:urlopen(request(proxy,key),timeout=5)
            assert error.value.code==400
        assert sent==[]
        urlopen(request(proxy,'logical-1'),timeout=5).read()
        remaining=budget.remaining().llm_tokens
        with pytest.raises(HTTPError) as error:urlopen(request(proxy,'logical-1'),timeout=5)
        assert error.value.code==409 and 'request_already_sent' in error.value.read().decode()
        altered=json.dumps({'model':'fixture','stream':True,'input':'changed'}).encode()
        with pytest.raises(HTTPError):urlopen(request(proxy,'logical-1',altered),timeout=5)
        assert len(sent)==1 and budget.remaining().llm_tokens==remaining
    with DriverStreamProxy(driver,**options) as proxy:
        with pytest.raises(HTTPError) as error:urlopen(request(proxy,'logical-1'),timeout=5)
        assert error.value.code==409 and len(sent)==1
        urlopen(request(proxy,'logical-2'),timeout=5).read()
        assert len(sent)==2 and budget.remaining().llm_tokens<remaining


@pytest.mark.parametrize('header,namespace',[('Authorization','root'),('Bad Header','root'),('Idempotency-Key',None),(None,'root'),('Idempotency-Key','bad namespace')])
def test_identity_config_requires_explicit_safe_namespace(header,namespace):
    with pytest.raises(ValueError):validate_request_identity(header,namespace)
