from types import SimpleNamespace
import tarfile
import pytest
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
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


import io
import os
import stat
import subprocess
import sys
from multivac_rsi.compute.lease import LeaseRejected
from multivac_rsi_runtime_rjob.rjob_rlaunch import _RECEIVE_FILE


def _tar_payload(source) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        archive.add(source, arcname="payload", recursive=True)
    return buf.getvalue()


def _run_receive_file(dst, tar_bytes: bytes):
    return subprocess.run(
        [sys.executable, "-c", _RECEIVE_FILE, str(dst)],
        input=tar_bytes,
        capture_output=True,
        check=False,
    )


def test_receive_file_overwrites_readonly_file_twice_preserving_mode(tmp_path):
    dst = tmp_path / "unit" / "service_bound_probe.py"
    dst.parent.mkdir()
    v1 = tmp_path / "probe_v1.py"
    v1.write_bytes(b"print(1)\n")
    os.chmod(v1, 0o444)
    v2 = tmp_path / "probe_v2.py"
    v2.write_bytes(b"print(2)\n")
    os.chmod(v2, 0o444)

    first = _run_receive_file(dst, _tar_payload(v1))
    assert first.returncode == 0, first.stderr.decode()
    assert dst.read_bytes() == b"print(1)\n"
    assert stat.S_IMODE(dst.stat().st_mode) == 0o444

    second = _run_receive_file(dst, _tar_payload(v2))
    assert second.returncode == 0, second.stderr.decode()
    assert dst.read_bytes() == b"print(2)\n"
    assert stat.S_IMODE(dst.stat().st_mode) == 0o444


def test_receive_file_overwrites_directory_of_readonly_files_twice(tmp_path):
    dst = tmp_path / "unit" / "adapter"
    src1 = tmp_path / "a1"
    (src1 / "sub").mkdir(parents=True)
    (src1 / "adapter_config.json").write_bytes(b"{\"v\":1}")
    (src1 / "sub" / "adapter_model.safetensors").write_bytes(b"w1")
    for f in (src1 / "adapter_config.json", src1 / "sub" / "adapter_model.safetensors"):
        os.chmod(f, 0o444)

    src2 = tmp_path / "a2"
    (src2 / "sub").mkdir(parents=True)
    (src2 / "adapter_config.json").write_bytes(b"{\"v\":2}")
    (src2 / "sub" / "adapter_model.safetensors").write_bytes(b"w2-updated")
    for f in (src2 / "adapter_config.json", src2 / "sub" / "adapter_model.safetensors"):
        os.chmod(f, 0o444)

    first = _run_receive_file(dst, _tar_payload(src1))
    assert first.returncode == 0, first.stderr.decode()
    second = _run_receive_file(dst, _tar_payload(src2))
    assert second.returncode == 0, second.stderr.decode()
    assert (dst / "adapter_config.json").read_bytes() == b"{\"v\":2}"
    assert (dst / "sub" / "adapter_model.safetensors").read_bytes() == b"w2-updated"
    assert stat.S_IMODE((dst / "sub" / "adapter_model.safetensors").stat().st_mode) == 0o444


def test_receive_file_refuses_symlink_target_and_intermediate_symlink(tmp_path):
    src = tmp_path / "src.txt"
    src.write_bytes(b"evil")
    real = tmp_path / "real.txt"
    real.write_bytes(b"keep")
    link = tmp_path / "link.txt"
    link.symlink_to(real)

    res = _run_receive_file(link, _tar_payload(src))
    assert res.returncode != 0
    err = res.stderr.decode("utf-8", "replace")
    assert "unsafe artifact symlink" in err
    assert real.read_bytes() == b"keep"
    with pytest.raises(LeaseRejected, match="artifact transfer refused by filesystem boundary") as exc:
        RjobRlaunchBackend._stream_result(ExecResult(res.returncode, res.stdout.decode(), err, 0.1))
    assert exc.value.code == "authz"

    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "unit_root"
    root.mkdir()
    (root / "sub").symlink_to(outside)
    src_dir = tmp_path / "src_dir"
    (src_dir / "sub").mkdir(parents=True)
    (src_dir / "sub" / "escaped.txt").write_bytes(b"escape")

    res2 = _run_receive_file(root, _tar_payload(src_dir))
    assert res2.returncode != 0
    err2 = res2.stderr.decode("utf-8", "replace")
    assert "unsafe artifact symlink" in err2
    assert not (outside / "escaped.txt").exists()
    with pytest.raises(LeaseRejected, match="artifact transfer refused by filesystem boundary") as exc2:
        RjobRlaunchBackend._stream_result(ExecResult(res2.returncode, res2.stdout.decode(), err2, 0.1))
    assert exc2.value.code == "authz"


def test_receive_file_refuses_unwritable_parent_directory(tmp_path):
    parent = tmp_path / "readonly_parent"
    parent.mkdir()
    src = tmp_path / "probe.py"
    src.write_bytes(b"x")
    os.chmod(parent, 0o555)
    try:
        res = _run_receive_file(parent / "probe.py", _tar_payload(src))
    finally:
        os.chmod(parent, 0o755)
    assert res.returncode != 0
    err = res.stderr.decode("utf-8", "replace")
    assert "permission" in err.lower()
    with pytest.raises(LeaseRejected, match="artifact transfer refused by filesystem boundary") as exc:
        RjobRlaunchBackend._stream_result(ExecResult(res.returncode, res.stdout.decode(), err, 0.1))
    assert exc.value.code == "authz"
