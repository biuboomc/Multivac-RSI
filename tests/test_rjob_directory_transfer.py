from types import SimpleNamespace
import tarfile
import pytest
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from multivac_rsi.compute.lease import ExecResult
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
    backend=RjobRlaunchBackend(**rjob_site(transport=transport,identity_file=key))
    monkeypatch.setattr(backend,'_job',lambda _:SimpleNamespace(ssh_user='worker',ssh_host='cluster'))
    monkeypatch.setattr(backend,'_wait_running',lambda _:None)
    seen = {}
    def stream(argv,timeout_s,*,input_path):
        with tarfile.open(input_path) as archive:
            seen['members'] = [item.name for item in archive]
            entry = 'payload/model.safetensors' if directory else 'payload'
            seen['bytes'] = archive.extractfile(entry).read()
        seen['argv'] = argv
        return ExecResult(0,'','',0)
    monkeypatch.setattr(backend,'_channel_for',lambda _:SimpleNamespace(run_io=stream,close=lambda:None))
    monkeypatch.setattr(backend,'_log',lambda *a:None)
    backend.copy_in('lease',str(source),'/job/model')
    assert seen['bytes'] == b'weights'
    assert seen['argv'][-1] == '/job/model'
    assert seen['members'] == (['payload','payload/model.safetensors'] if directory else ['payload'])
    assert not any(command[0]=='scp' for command in transport.calls)


def test_agent_logs_do_not_include_adapter_control_history(tmp_path,monkeypatch):
    transport=FakeTransport()
    backend=RjobRlaunchBackend(**rjob_site(transport=transport))
    monkeypatch.setattr(backend,'_job',lambda _:SimpleNamespace(job_name='private-job', namespace=''))
    monkeypatch.setattr(backend,'_run_rjob',lambda *a,**k:('loss=0.2\nworker completed',''))
    assert list(backend.agent_logs('lease')) == ['loss=0.2','worker completed']
