import hashlib
import io
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from multivac_rsi.compute import runtime_install
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.gateway import PolicyGateway
from multivac_rsi.compute.lease import LeaseState, Requester, Role
from multivac_rsi.protected_runtime import build_protected_runtime


@pytest.fixture(autouse=True)
def nofollow_fixture_for_logic_checks(monkeypatch):
    # Only model archive logic on Windows; actual no-follow and filesystem
    # protection are checked on Linux and in the real worker diagnostic.
    if not hasattr(runtime_install.os, 'O_NOFOLLOW'):
        monkeypatch.setattr(runtime_install.os, 'O_NOFOLLOW', 0, raising=False)


def locations(tmp_path, monkeypatch, payload):
    digest = hashlib.sha256(payload).hexdigest()
    uploaded = tmp_path / 'uploaded.tar.gz'
    uploaded.write_bytes(payload)
    target = tmp_path / 'protected'
    original = Path
    paths = {'/tmp/multivac-rsi-runtime-' + digest[:16] + '.tar.gz': uploaded,
             '/opt/multivac-rsi-runtime-' + digest[:16]: target, '/job': tmp_path / 'mutable'}
    monkeypatch.setattr(runtime_install, 'Path', lambda value: paths.get(str(value), original(value)))
    return digest, uploaded, target, next(key for key in paths if key.startswith('/tmp/')), next(key for key in paths if key.startswith('/opt/'))


def test_bundle_is_deterministic_and_sensitive_to_bytes():
    files = {'src/multivac_rsi/runtime/a.py': b'a=1\n', 'src/multivac_rsi/runtime/b.py': b'b=2\n'}
    first = build_protected_runtime(files)
    assert build_protected_runtime(dict(reversed(list(files.items())))) == first
    assert build_protected_runtime({**files, 'src/multivac_rsi/runtime/a.py': b'a=3\n'}).sha256 != first.sha256


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'src/multivac_rsi/../../escape', 'src/multivac_rsi//file', 'src/multivac_rsi/a\\b', 1])
def test_invalid_bundle_paths_rejected(name):
    with pytest.raises(ValueError):
        build_protected_runtime({name: b'data'})


def test_install_verifies_digest_and_is_write_once(tmp_path, monkeypatch):
    bundle = build_protected_runtime({'src/multivac_rsi/runtime/grader.py': b'fixed grader'})
    digest, uploaded, target, archive, destination = locations(tmp_path, monkeypatch, bundle.payload)
    runtime_install.install(archive, digest, destination, ['/job'], ['/.auth'])
    assert (target / 'src/multivac_rsi/runtime/grader.py').read_bytes() == b'fixed grader'
    assert not uploaded.exists()
    uploaded.write_bytes(bundle.payload)
    with pytest.raises(ValueError, match='already exists'):
        runtime_install.install(archive, digest, destination, ['/job'], ['/.auth'])


def test_digest_mismatch_does_not_extract(tmp_path, monkeypatch):
    bundle = build_protected_runtime({'src/multivac_rsi/runtime/grader.py': b'fixed grader'})
    digest, uploaded, target, archive, destination = locations(tmp_path, monkeypatch, bundle.payload)
    uploaded.write_bytes(b'changed archive')
    with pytest.raises(ValueError, match='digest differs'):
        runtime_install.install(archive, digest, destination, ['/job'], ['/.auth'])
    assert not target.exists()


def test_protected_destination_cannot_resolve_into_mutable_tree(tmp_path, monkeypatch):
    bundle = build_protected_runtime({'src/multivac_rsi/runtime/grader.py': b'fixed grader'})
    digest, uploaded, target, archive, destination = locations(tmp_path, monkeypatch, bundle.payload)
    with pytest.raises(ValueError, match='mutable/private'):
        runtime_install.install(archive, digest, destination, [str(tmp_path)], ['/.auth'])
    assert not target.exists()


def test_matching_digest_cannot_authorize_link_members(tmp_path, monkeypatch):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode='w:gz') as archive:
        link = tarfile.TarInfo('src/multivac_rsi/runtime/link')
        link.type, link.linkname = tarfile.SYMTYPE, '/outside'
        archive.addfile(link)
    digest, uploaded, target, archive, destination = locations(tmp_path, monkeypatch, output.getvalue())
    with pytest.raises(ValueError, match='unsafe'):
        runtime_install.install(archive, digest, destination, ['/job'], ['/.auth'])
    assert not target.exists()


@pytest.mark.skipif(__import__('os').name != 'posix', reason='Actual Linux no-follow open')
def test_symlink_upload_refused_without_reading_target(tmp_path, monkeypatch):
    bundle = build_protected_runtime({'src/multivac_rsi/runtime/grader.py': b'fixed grader'})
    digest, uploaded, target, archive, destination = locations(tmp_path, monkeypatch, bundle.payload)
    real = tmp_path / 'real.tar.gz'
    real.write_bytes(bundle.payload)
    uploaded.unlink()
    uploaded.symlink_to(real)
    with pytest.raises(OSError):
        runtime_install.install(archive, digest, destination, ['/job'], ['/.auth'])
    assert not target.exists()


def test_required_protected_runtime_never_falls_back_to_research_exec(tmp_path):
    bundle = build_protected_runtime({'src/multivac_rsi/runtime/grader.py': b'fixed grader'})
    compute = SimpleNamespace(put=lambda *args: None, install_platform_runtime=lambda *args: None,
                             exec=lambda *args: pytest.fail('must not stage protected programs by research exec'))
    with pytest.raises(BackendError, match='required protected runtime'):
        bundle.stage(compute, 'lease', directory=tmp_path)


def test_host_owned_deploy_can_initialize_but_agent_owned_lease_cannot():
    calls = []
    live = SimpleNamespace(rec=SimpleNamespace(requester=Requester.HOST, spec=SimpleNamespace(role=Role.DEPLOY), state=LeaseState.READY), lock=__import__('threading').RLock())
    gateway = SimpleNamespace(_live_of=lambda lid: live, _require_ready=lambda value: 'owned-handle',
        backend=SimpleNamespace(install_platform_runtime=lambda *args: calls.append(args) or SimpleNamespace(exit_code=0)),
        budget=SimpleNamespace(ledger=SimpleNamespace(record=lambda *args, **kwargs: None)))
    gateway.backend.capabilities = lambda: SimpleNamespace(protected_runtime=True)
    PolicyGateway.install_platform_runtime(gateway, 'lease', 'archive', 'digest', 'destination', Requester.HOST)
    assert len(calls) == 1
    live.rec.requester = Requester.AGENT
    from multivac_rsi.compute.lease import LeaseRejected
    with pytest.raises(LeaseRejected, match='Host-owned'):
        PolicyGateway.install_platform_runtime(gateway, 'lease', 'archive', 'digest', 'destination', Requester.HOST)
    assert len(calls) == 1


def test_runtime_install_accepts_running_host_lease_after_parent_ssh_grant():
    # v02acc-a3-20261111a: the parent layer's ssh grant moved the child's Host-owned
    # agent lease READY -> RUNNING before the session staged its runtime, and the
    # install was refused although the lease was live and Host-owned.
    calls = []
    live = SimpleNamespace(rec=SimpleNamespace(requester=Requester.HOST, spec=SimpleNamespace(role=Role.AGENT), state=LeaseState.RUNNING), lock=__import__('threading').RLock())
    gateway = SimpleNamespace(_live_of=lambda lid: live, _require_ready=lambda value: 'owned-handle',
        backend=SimpleNamespace(install_platform_runtime=lambda *args: calls.append(args) or SimpleNamespace(exit_code=0)),
        budget=SimpleNamespace(ledger=SimpleNamespace(record=lambda *args, **kwargs: None)))
    gateway.backend.capabilities = lambda: SimpleNamespace(protected_runtime=True)
    PolicyGateway.install_platform_runtime(gateway, 'lease', 'archive', 'digest', 'destination', Requester.HOST)
    assert len(calls) == 1
    from multivac_rsi.compute.lease import LeaseRejected
    live.rec.state = LeaseState.RELEASED
    with pytest.raises(LeaseRejected, match='Host-owned'):
        PolicyGateway.install_platform_runtime(gateway, 'lease', 'archive', 'digest', 'destination', Requester.HOST)
    assert len(calls) == 1



def test_install_accepts_a_plugin_package_beside_multivac_rsi(tmp_path, monkeypatch):
    """A plugin's worker package is staged beside multivac_rsi under src/ (plugin_trees)."""
    bundle = build_protected_runtime({'src/multivac_rsi/runtime/grader.py': b'fixed grader',
                                      'src/multivac_rsi_evals_harness_support/dsh_harness_worker.py': b'worker'})
    digest, _uploaded, target, archive, destination = locations(tmp_path, monkeypatch, bundle.payload)
    runtime_install.install(archive, digest, destination, ['/job'], ['/.auth'])
    assert (target / 'src/multivac_rsi_evals_harness_support/dsh_harness_worker.py').read_bytes() == b'worker'


@pytest.mark.parametrize('name', ['src/top_level.py', 'src/not-a-package/x.py', 'lib/multivac_rsi/x.py', 'src/.hidden/x.py'])
def test_install_refuses_members_outside_a_package_under_src(tmp_path, monkeypatch, name):
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode='w:gz') as packed:
        for member, data in (('src/multivac_rsi/runtime/grader.py', b'fixed grader'), (name, b'x')):
            info = tarfile.TarInfo(member)
            info.size = len(data)
            packed.addfile(info, io.BytesIO(data))
    payload = archive_bytes.getvalue()
    digest, _uploaded, target, archive, destination = locations(tmp_path, monkeypatch, payload)
    with pytest.raises(ValueError, match='unsafe protected runtime member'):
        runtime_install.install(archive, digest, destination, ['/job'], ['/.auth'])
    assert not target.exists()
