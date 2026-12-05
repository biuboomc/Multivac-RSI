import pytest

from multivac_rsi import serve


def test_readiness_deadline_replaces_short_attempt_default(monkeypatch):
    now = [0.0]
    calls = []
    def health(url, **kwargs):
        calls.append(kwargs['timeout_s'])
        if len(calls) < 40:
            raise RuntimeError('still starting')
        return '/health'
    monkeypatch.setattr(serve,'health_check_serve',health)
    assert serve.wait_serve_healthy('http://local',deadline_s=7200,clock=lambda:now[0],
        sleep=lambda seconds:now.__setitem__(0,now[0]+seconds)) == '/health'
    assert len(calls) == 40


def test_readiness_stops_at_deadline_and_on_verified_exit(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(serve,'health_check_serve',lambda *a,**k: (_ for _ in ()).throw(RuntimeError('not ready')))
    with pytest.raises(RuntimeError,match='timed out'):
        serve.wait_serve_healthy('http://local',deadline_s=2.5,clock=lambda:now[0],
            sleep=lambda seconds:now.__setitem__(0,now[0]+seconds))
    assert now[0] == 2.5
    with pytest.raises(RuntimeError,match='process exited'):
        serve.wait_serve_healthy('http://local',deadline_s=7200,is_alive=lambda:False,sleep=lambda _:pytest.fail('must fail fast'))


def test_failed_process_observation_is_not_treated_as_exit(monkeypatch):
    calls=[]
    def health(*args,**kwargs):
        calls.append(True)
        if len(calls)==1: raise RuntimeError('not ready')
        return '/health'
    monkeypatch.setattr(serve,'health_check_serve',health)
    def observe(): raise OSError('observation unavailable')
    assert serve.wait_serve_healthy('http://local',deadline_s=7200,is_alive=observe,sleep=lambda _:None)=='/health'
    assert len(calls)==2


def test_host_distinguishes_worker_exit_from_observation_failure():
    from types import SimpleNamespace
    from multivac_rsi.host import Host
    from multivac_rsi.compute.lease import ExecResult
    for exit_code, output, expected in [(0,'{"alive":true}',True),(0,'{"alive":false}',False),(23,'',None)]:
        commands=[]
        compute=SimpleNamespace(connect_exec=lambda lid,argv,timeout_s:commands.append(argv) or ExecResult(exit_code,output,'',0))
        host=SimpleNamespace(host_compute=lambda:compute)
        if expected is None:
            with pytest.raises(RuntimeError,match='observation failed'):
                Host.serve_process_alive(host,'lease-test',port=8000)
        else:
            assert Host.serve_process_alive(host,'lease-test',port=8000) is expected
        assert commands[0][-1]=='/tmp/model-serve-8000.pid'
