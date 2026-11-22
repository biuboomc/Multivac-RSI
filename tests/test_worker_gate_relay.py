"""Real TCP/Unix transport checks, without model-driven research claims."""
import json
import os
from pathlib import Path
import socket
import threading

import pytest

from multivac_rsi.agent_gate import call_gate, gate_endpoint_from_env
from multivac_rsi.gate_relay import WorkerGateRelay, worker_tool_gate_transport

pytestmark = pytest.mark.skipif(not hasattr(socket, 'AF_UNIX'), reason='worker relay requires Unix socket support')


def test_local_endpoint_forwards_fixed_agent_identity_and_restores_env(gpu_host,monkeypatch):
    gpu_host.start_agent_gate(listen_tcp='tcp://127.0.0.1:0',token='scoped-test-token',unix_socket=False)
    upstream=gpu_host._agent_gate.tcp_endpoint
    monkeypatch.setenv('RSI_AGENT_GATE',upstream)
    monkeypatch.setenv('RSI_AGENT_GATE_TOKEN','scoped-test-token')
    relay_path=None
    try:
        with worker_tool_gate_transport('unix_relay'):
            relay_path=Path(gate_endpoint_from_env())
            assert relay_path.exists() and relay_path.stat().st_mode & 0o777 == 0o600
            assert relay_path.parent.stat().st_mode & 0o777 == 0o700
            assert 'RSI_AGENT_GATE_TOKEN' not in os.environ
            # The tool's proposed token cannot change the upstream identity.
            assert call_gate(relay_path,{'op':'ping','gate_token':'forged-other-identity'})['ok']
            assert not call_gate(upstream,{'op':'ping'},token='forged-other-identity')['ok']
            denied=call_gate(relay_path,{'op':'lease.request','role':'heval','gpu':0,'timeout_s':60,
                'image':'registry.example/test@sha256:'+'a'*64,'requester':'host'})
            assert denied['ok'] is False and not gpu_host.backend.provisioned
            raise RuntimeError('harness failure')
    except RuntimeError as error:
        assert str(error)=='harness failure'
    finally:
        gpu_host.close()
    assert not relay_path.exists()
    assert os.environ['RSI_AGENT_GATE']==upstream
    assert os.environ['RSI_AGENT_GATE_TOKEN']=='scoped-test-token'


def test_relay_preserves_bidirectional_interactive_stream():
    upstream=socket.socket()
    upstream.bind(('127.0.0.1',0))
    upstream.listen()
    observed=[]
    def serve():
        client,_=upstream.accept()
        with client,client.makefile('rwb') as stream:
            request=json.loads(stream.readline())
            observed.append(request['gate_token']=='bound-test-token')
            stream.write(b'{"ok":true,"mode":"interactive"}\n');stream.flush()
            for _ in range(2):
                line=stream.readline()
                stream.write(line);stream.flush()
    worker=threading.Thread(target=serve,daemon=True)
    worker.start()
    relay=WorkerGateRelay('tcp://127.0.0.1:'+str(upstream.getsockname()[1]),'bound-test-token')
    path=relay.start()
    try:
        client=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        client.settimeout(3)
        client.connect(str(path))
        with client,client.makefile('rwb') as stream:
            stream.write(b'{"op":"lease.connect","gate_token":"forged"}\n');stream.flush()
            assert json.loads(stream.readline())['mode']=='interactive'
            for line in (b'echo first\n',b'echo second\n'):
                stream.write(line);stream.flush()
                assert stream.readline()==line
        worker.join(timeout=3)
        assert not worker.is_alive() and observed==[True]
    finally:
        relay.close();upstream.close()
    assert not path.exists() and not relay._connections


def test_invalid_and_oversized_requests_do_not_reach_upstream(monkeypatch):
    monkeypatch.setattr('multivac_rsi.gate_relay.MAX_REQUEST_BYTES',1024)
    upstream=socket.socket()
    upstream.bind(('127.0.0.1',0));upstream.listen();upstream.settimeout(.1)
    relay=WorkerGateRelay('tcp://127.0.0.1:'+str(upstream.getsockname()[1]),'never-disclosed-test-token')
    try:
        path=relay.start()
        for payload in (b'[]\n',b'{broken}\n',b'x'*2048):
            client=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
            client.settimeout(3);client.connect(str(path))
            with client:
                client.sendall(payload)
                response=client.recv(4096)
                assert b'GateTransportError' in response
                assert b'never-disclosed-test-token' not in response
            with pytest.raises(socket.timeout):upstream.accept()
    finally:
        relay.close();upstream.close()


def test_runner_uses_relay_before_harness_start_and_closes_on_stop(gpu_host,tmp_path,monkeypatch,capsys):
    from multivac_rsi.runner.harness import HarnessCapabilities,HarnessTurnResult
    from multivac_rsi.runner.main import main
    gpu_host.start_agent_gate(listen_tcp='tcp://127.0.0.1:0',token='runner-test-token',unix_socket=False)
    endpoint=gpu_host._agent_gate.tcp_endpoint
    monkeypatch.setenv('RSI_AGENT_GATE',endpoint)
    monkeypatch.setenv('RSI_AGENT_GATE_TOKEN','runner-test-token')
    monkeypatch.setenv('RSI_AGENT_TOOL_GATE_TRANSPORT','unix_relay')
    monkeypatch.setattr('multivac_rsi.runner.main.PLATFORM_MOUNT_ROOT',tmp_path/'missing-mount')
    calls=[]
    class Harness:
        def capabilities(self):return HarnessCapabilities('diagnostic',True,False,True,False)
        def start(self,*,workdir,config):
            calls.append('start')
            assert not config['agent_gate'].startswith('tcp://')
            assert 'RSI_AGENT_GATE_TOKEN' not in os.environ
        def run_turn(self,*args,**kwargs):
            calls.append('turn')
            assert call_gate(gate_endpoint_from_env(),{'op':'ping'})['ok']
            return HarnessTurnResult(messages=(),status='ok')
        def stop(self):calls.append('stop')
    monkeypatch.setattr('multivac_rsi.runner.main.load_harness',lambda name:Harness())
    try:
        assert main(['--harness','diagnostic','--workdir',str(tmp_path),'--prompt','infra ping'])==0
        assert calls==['start','turn','stop']
        assert os.environ['RSI_AGENT_GATE']==endpoint
        assert 'runner-test-token' not in capsys.readouterr().out
    finally:gpu_host.close()


@pytest.mark.parametrize('upstream,token',[('/tmp/host.sock','token'),('tcp://127.0.0.1:5','')])
def test_missing_upstream_identity_fails_before_harness(upstream,token):
    with pytest.raises(ValueError):WorkerGateRelay(upstream,token)
