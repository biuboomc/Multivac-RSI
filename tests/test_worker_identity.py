"""Actual UID/socket/privilege checks; requires an explicitly privileged runner."""
import json
import os
import socket
import sys
import threading
import time
import tempfile
from pathlib import Path
import shutil
import ctypes

import pytest

from multivac_rsi.compute.execution import ExecutionRequest
from multivac_rsi.compute.execution_admission import DurableExecutionAdmission
from multivac_rsi.compute.worker_control import WorkerControlServer, WorkerControlClient
from multivac_rsi.compute.worker_identity import ResearchIdentityLauncher
from multivac_rsi.compute.worker_supervisor import WorkerExecutionSupervisor


pytestmark = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0,
    reason='actual different UID requires privileged validation')


def _terminal(supervisor, handle):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        observed = supervisor.observe('identity-worker', handle)
        if observed.terminal:
            return observed
        time.sleep(.01)
    pytest.fail('identity command did not exit')


def _children(pid):
    # /proc/<pid>/task/<pid>/children requires kernel checkpoint/restore support.
    # Ordinary stat PPID works on kernels without that optional proc entry.
    children = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            status = (path/'stat').read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if int(status[1]) == pid:
            children.append(path.name)
    return children


def _descendants(pid):
    found = set()
    pending = [pid]
    while pending:
        for child in _children(pending.pop()):
            if int(child) not in found:
                found.add(int(child))
                pending.append(int(child))
    return found


def test_research_identity_cannot_regain_control_or_inherit_controller_environment(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    monkeypatch.setenv('RSI_DRIVER_KEY', 'controller-only-sentinel')
    launcher = ResearchIdentityLauncher(python=sys.executable, uid=65534, gid=65534)
    supervisor = WorkerExecutionSupervisor(DurableExecutionAdmission(tmp_path, authority_sha256='a'*64), launcher=launcher)
    script = '''import json,os
assert 'RSI_DRIVER_KEY' not in os.environ
assert os.environ['VALUE']=='research-environment'
assert os.getresuid()==(65534,65534,65534) and os.getresgid()==(65534,65534,65534)
assert os.getgroups()==[]
try: os.setuid(0)
except PermissionError: pass
else: raise AssertionError('regained controller identity')
try: open('/proc/'+str(os.getppid())+'/environ','rb')
except PermissionError: pass
else: raise AssertionError('read controller environment')
status=open('/proc/self/status').read()
assert 'NoNewPrivs:\\t1' in status
for name in ['CapEff','CapPrm','CapInh']:
 assert int(status.split(name+':')[1].split()[0],16)==0
print('identity-boundary-verified')
'''
    try:
        handle = supervisor.begin('identity-worker', ExecutionRequest('identity', (sys.executable, '-c', script),
            {'VALUE': 'research-environment'}, 5))
        result = _terminal(supervisor, handle)
        assert result.result.ok and result.result.stdout.strip() == 'identity-boundary-verified'
    finally:
        supervisor.close()


def test_kernel_peer_uid_rejects_research_even_when_socket_path_is_exposed(tmp_path):
    temporary = tempfile.TemporaryDirectory(prefix='multivac-rsi-uid-peer-')
    tmp_path = Path(temporary.name)
    tmp_path.chmod(0o700)
    launcher = ResearchIdentityLauncher(python=sys.executable, uid=65534, gid=65534)
    supervisor = WorkerExecutionSupervisor(DurableExecutionAdmission(tmp_path, authority_sha256='a'*64), launcher=launcher)
    server = WorkerControlServer(tmp_path/'control.sock', supervisor, resource='identity-worker')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Deliberately expose the pathname to test kernel peer rejection separately
    # from the normal 0700/0600 deployment permissions.
    tmp_path.chmod(0o755)
    (tmp_path/'control.sock').chmod(0o666)
    script = '''import json,socket,struct,sys
body=json.dumps({'schema':'multivac_rsi.worker_control.v1','authority':'a'*64,
 'resource':'identity-worker','method':'lookup','payload':{'request_id':'research'}}).encode()
with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
 s.settimeout(5);s.connect(sys.argv[1]);s.sendall(struct.pack('!I',len(body))+body)
 header=s.recv(4)
 assert len(header)==4
 size=struct.unpack('!I',header)[0];response=json.loads(s.recv(size));assert response['ok'] is False
print('research-control-peer-rejected')
'''
    try:
        command = launcher('identity-worker', ExecutionRequest('peer-probe', (sys.executable, '-c', script,
            str(tmp_path/'control.sock')), {}, 5))
        stdout, stderr = command.communicate(timeout=10)
        assert command.returncode == 0, stderr.decode()
        assert stdout.strip() == b'research-control-peer-rejected'
        client = WorkerControlClient(tmp_path/'control.sock', resource='identity-worker', authority_sha256='a'*64)
        assert client.lookup('research') is None
    finally:
        server.shutdown()
        thread.join(5)
        server.server_close()
        supervisor.close()
        temporary.cleanup()


def test_same_identity_configuration_is_rejected():
    with pytest.raises(ValueError, match='positive'):
        ResearchIdentityLauncher(python=sys.executable, uid=0, gid=65534)


@pytest.mark.parametrize('termination', ['cancel', 'timeout'])
def test_pid_namespace_terminates_detached_descendants(termination):
    unshare = shutil.which('unshare')
    assert unshare, 'privileged validation requires configured unshare'
    with tempfile.TemporaryDirectory(prefix='multivac-rsi-pid-fence-') as temporary:
        root = Path(temporary)
        root.chmod(0o755)
        private = root/'control'
        private.mkdir(mode=0o700)
        research = root/'research'
        research.mkdir(mode=0o700)
        os.chown(research, 65534, 65534)
        launched = []
        launcher = ResearchIdentityLauncher(python=sys.executable, uid=65534, gid=65534,
            pid_namespace_unshare=unshare)
        def launch(resource, request):
            process = launcher(resource, request)
            launched.append(process)
            return process
        supervisor = WorkerExecutionSupervisor(DurableExecutionAdmission(private, authority_sha256='a'*64), launcher=launch)
        script = '''import os,time,sys
from pathlib import Path
assert os.getpid()>1 and os.getppid()==1
if os.fork()==0:
 os.setsid()
 if os.fork()!=0: os._exit(0)
 # A detached descendant closes output; EOF alone cannot prove it died.
 os.close(0);os.close(1);os.close(2)
 Path(sys.argv[1]).write_text(str(os.getpid()))
 time.sleep(120)
 os._exit(0)
while True: time.sleep(.1)
'''
        try:
            handle = supervisor.begin('identity-worker', ExecutionRequest('tree-'+termination,
                (sys.executable, '-c', script, str(research/'ready')), {}, 5 if termination=='timeout' else 15))
            deadline = time.monotonic()+2
            while not (research/'ready').exists() and time.monotonic()<deadline:
                time.sleep(.01)
            detached_namespace_pid = int((research/'ready').read_text())
            # Control /proc belongs to the outer namespace. Pin observations to
            # the original Popen and its actual kernel children, not namespace PIDs.
            init = _children(launched[0].pid)
            assert len(init)==1
            descendants = _descendants(int(init[0]))
            assert descendants, 'detached descendant was not observed live'
            original_pids = [int(init[0]), *descendants]
            original_start = {}
            detached_pid = None
            for pid in original_pids:
                try:
                    status = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
                    namespace_ids = Path(f'/proc/{pid}/status').read_text().split('NSpid:')[1].splitlines()[0].split()
                except FileNotFoundError:
                    continue
                if status[0] not in {'Z','X'}:
                    original_start[pid] = status[19]
                    if int(namespace_ids[-1]) == detached_namespace_pid:
                        detached_pid = pid
            assert len(original_start)>=2
            assert detached_pid in original_start, 'actual detached descendant was not pinned live'
            if termination=='cancel':
                supervisor.cancel('identity-worker', handle)
            observed = _terminal(supervisor, handle)
            if termination=='cancel':
                assert observed.state=='cancelled'
            else:
                assert observed.result.timed_out and not observed.result.ok
            deadline = time.monotonic()+5
            while time.monotonic()<deadline:
                alive = []
                for pid, started in original_start.items():
                    try:
                        status = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
                    except FileNotFoundError:
                        continue
                    if status[19]==started and status[0] not in {'Z','X'}:
                        alive.append(pid)
                if not alive:
                    break
                time.sleep(.02)
            assert not alive, 'original namespace descendants survived termination'
            assert len(launched)==1
        finally:
            supervisor.cancel('identity-worker', handle)
            supervisor.close()


def test_identity_pid_filesystem_and_network_share_one_boundary():
    if ctypes.CDLL(None, use_errno=True).syscall(444,0,0,1)<1:
        pytest.skip('this management kernel lacks Landlock; native worker probe must prove combined boundary')
    with tempfile.TemporaryDirectory(prefix='multivac-rsi-combined-boundary-') as temporary:
        root = Path(temporary)
        root.chmod(0o777)  # DAC permits writes; Landlock must deny outside grants.
        control = root/'control'
        control.mkdir(mode=0o755)
        secret = control/'guarded'
        secret.write_text('private-fixture-content')
        secret.chmod(0o644)  # DAC permits reads; Landlock must deny this path.
        work = root/'work'
        policy = {'deny_read_roots': [str(control)], 'writable_roots': [str(work)],
            'prepare_roots': [str(work)], 'home': str(work/'home'), 'network': 'none'}
        launcher = ResearchIdentityLauncher(python=sys.executable, uid=65534, gid=65534,
            pid_namespace_unshare=shutil.which('unshare'), boundary_policy=policy)
        script = '''import errno,os,socket,sys
from pathlib import Path
assert os.getuid()==65534 and os.getppid()==1
assert Path(os.environ['HOME']).stat().st_uid==65534
Path(os.environ['HOME'],'allowed').write_text('research-write')
for path in [sys.argv[1], '/proc/self/root'+sys.argv[1]]:
 try: Path(path).read_bytes()
 except PermissionError: pass
 else: raise AssertionError('read outside boundary')
try: Path(sys.argv[2]).write_text('outside')
except PermissionError: pass
else: raise AssertionError('write outside boundary')
with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as connection:
 connection.settimeout(.2)
 try: connection.connect(('203.0.113.2',53))
 except OSError as error: assert error.errno in [errno.ENETUNREACH,errno.EHOSTUNREACH]
 else: raise AssertionError('external network reachable')
print('combined-boundary-verified')
'''
        process = launcher('combined-worker', ExecutionRequest('combined',
            (sys.executable, '-c', script, str(secret), str(root/'outside')), {}, 10))
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode==0, stderr.decode()
        assert stdout.strip()==b'combined-boundary-verified'
        assert (work/'home'/'allowed').read_text()=='research-write'
        assert not (root/'outside').exists()


def test_invalid_configured_boundary_never_executes_unconfined():
    with tempfile.TemporaryDirectory(prefix='multivac-rsi-boundary-refusal-') as temporary:
        root = Path(temporary)
        root.chmod(0o777)
        launcher = ResearchIdentityLauncher(python=sys.executable, uid=65534, gid=65534,
            boundary_policy={'deny_read_roots': [], 'writable_roots': [str(root)]})
        process = launcher('refused-worker', ExecutionRequest('refused', (sys.executable, '-c',
            f"from pathlib import Path;Path({str(root/'should-not-exist')!r}).touch()"),
            {'PRIVATE_SENTINEL': 'must-not-echo'}, 5))
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode==125 and not (root/'should-not-exist').exists()
        assert b'must-not-echo' not in stdout+stderr
