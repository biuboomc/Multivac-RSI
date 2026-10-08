from types import SimpleNamespace
import pytest
from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rsiplat.compute.lease import ExecResult
from test_rjob_rlaunch import FakeTransport


@pytest.mark.parametrize('directory',[False,True])
def test_copy_in_transfers_full_frozen_model_directory(tmp_path,monkeypatch,directory):
    transport=FakeTransport()
    key=tmp_path/'key'
    key.write_text('test-key')
    source=tmp_path/'candidate'
    if directory:
        source.mkdir()
        (source/'model.safetensors').write_bytes(b'weights')
    else:
        source.write_bytes(b'weights')
    backend=RjobRlaunchBackend(transport=transport,identity_file=key)
    monkeypatch.setattr(backend,'_job',lambda _:SimpleNamespace(ssh_user='worker',ssh_host='cluster'))
    monkeypatch.setattr(backend,'_wait_running',lambda _:None)
    monkeypatch.setattr(backend,'_channel_for',lambda _:SimpleNamespace(run=lambda *a,**k:ExecResult(0,'','',0),close=lambda:None))
    monkeypatch.setattr(backend,'_log',lambda *a:None)
    backend.copy_in('lease',str(source),'/job/model')
    scp=transport.calls[-1]
    assert scp[0]=='scp'
    assert ('-r' in scp)==directory
    assert scp[-2:]==[str(source),'worker@cluster:/job/model']


def test_agent_logs_do_not_include_adapter_control_history(tmp_path,monkeypatch):
    transport=FakeTransport()
    backend=RjobRlaunchBackend(transport=transport)
    monkeypatch.setattr(backend,'_job',lambda _:SimpleNamespace(job_name='private-job'))
    monkeypatch.setattr(backend,'_run_rjob',lambda *a,**k:('loss=0.2\nworker completed',''))
    assert list(backend.agent_logs('lease')) == ['loss=0.2','worker completed']
