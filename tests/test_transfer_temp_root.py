import io
from pathlib import Path
import tarfile
from types import SimpleNamespace

from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from multivac_rsi.compute.lease import ExecResult


def test_binary_transfers_use_configured_staging_and_clean_packets(tmp_path,monkeypatch):
    staging=tmp_path/'large-disk-staging'
    backend=RjobRlaunchBackend(**rjob_site(transfer_temp_root=staging))
    source=tmp_path/'model.bin'
    source.write_bytes(b'weights')
    seen=[]
    def run_io(argv,timeout_s,**kwargs):
        packet=Path(kwargs.get('input_path') or kwargs['output_path'])
        assert packet.parent.parent==staging
        seen.append(packet)
        if 'input_path' in kwargs:
            with tarfile.open(packet) as archive:
                assert archive.extractfile('payload').read()==b'weights'
        else:
            with tarfile.open(packet,'w') as archive:
                member=tarfile.TarInfo('candidate/model.bin')
                member.size=7
                archive.addfile(member,io.BytesIO(b'weights'))
        return ExecResult(0,'','',0)
    monkeypatch.setattr(backend,'_channel_for',lambda job:SimpleNamespace(run_io=run_io,close=lambda:None))
    monkeypatch.setattr(backend,'_log',lambda *args:None)
    backend._confined_copy_in(object(),source,'/job/model.bin')
    output=tmp_path/'downloads'
    backend._confined_copy_out(object(),'/job/candidate',output)
    assert (output/'candidate/model.bin').read_bytes()==b'weights'
    assert len(seen)==2 and all(not path.exists() for path in seen)
    assert list(staging.iterdir())==[]
