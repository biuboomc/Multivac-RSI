"""Independent CPU worker stays alive across an actual controller exit."""
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import struct
import sys
import time

import pytest

from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.execution import ExecutionRequest
from multivac_rsi.compute.execution_admission import DurableExecutionAdmission
from multivac_rsi.compute.worker_control import WorkerControlClient, WorkerControlServer, _send, _receive, SCHEMA
from multivac_rsi.compute.worker_supervisor import WorkerExecutionSupervisor
from multivac_rsi.compute.worker_control_ssh import SshWorkerControlClient
from multivac_rsi.compute.lease import ExecResult


def _with_src_on_path(env):
    """Child interpreters import this checkout's src/, not whatever multivac_rsi the host may have installed.

    pyproject's ``pythonpath = ["src"]`` only reaches the pytest process itself.
    """
    src = str(Path(__file__).resolve().parents[1] / "src")
    return {**env, "PYTHONPATH": src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")}


def _worker(root, ready, stop):
    root = Path(root)
    def launch(resource, request):
        with (root / 'dispatches').open('a') as stream:
            stream.write(request.request_id + '\n')
        return subprocess.Popen(request.argv, env={**os.environ, **dict(request.env)},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True)
    supervisor = WorkerExecutionSupervisor(DurableExecutionAdmission(root, authority_sha256='a'*64),
        launcher=launch)
    server = WorkerControlServer(root / 'control.sock', supervisor, resource='original-worker')
    server.timeout = .1
    ready.set()
    try:
        while not stop.is_set():
            server.handle_request()
    finally:
        server.server_close()
        supervisor.close()


@pytest.fixture
def worker(tmp_path):
    tmp_path.chmod(0o700)
    context = multiprocessing.get_context('spawn')
    ready, stop = context.Event(), context.Event()
    process = context.Process(target=_worker, args=(str(tmp_path), ready, stop))
    process.start()
    assert ready.wait(10), 'independent worker did not start'
    client = WorkerControlClient(tmp_path / 'control.sock', resource='original-worker', authority_sha256='a'*64)
    try:
        yield client, tmp_path, process
    finally:
        stop.set()
        process.join(15)
        if process.is_alive():
            process.kill()
            process.join()
        assert process.exitcode == 0


def _terminal(client, handle):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        observed = client.observe(handle)
        if observed.terminal:
            return observed
        time.sleep(.02)
    pytest.fail('original worker command remained unfinished')


def test_new_controller_collects_original_command_after_abrupt_controller_exit(worker):
    client, root, process = worker
    command = "from pathlib import Path; import time; p=Path(%r)\nwhile not p.exists(): time.sleep(.02)\nprint('original result')" % str(root / 'release')
    script = '''import os,sys
from multivac_rsi.compute.worker_control import WorkerControlClient
from multivac_rsi.compute.execution import ExecutionRequest
c=WorkerControlClient(sys.argv[1],resource='original-worker',authority_sha256='a'*64)
c.begin(ExecutionRequest('original',(sys.executable,'-c',sys.argv[2]),{'SECRET_SENTINEL':'memory-only'},10))
os._exit(23)
'''
    controller = subprocess.run([sys.executable, '-c', script, str(root / 'control.sock'), command], timeout=10,
                                env=_with_src_on_path(os.environ))
    assert controller.returncode == 23 and process.is_alive()
    # A fresh client/controller performs only original lookup/observation.
    fresh = WorkerControlClient(root / 'control.sock', resource='original-worker', authority_sha256='a'*64)
    handle = fresh.lookup('original')
    assert fresh.observe(handle).state == 'running'
    (root / 'release').touch()
    result = _terminal(fresh, handle)
    assert result.state == 'completed' and result.result.stdout.strip() == 'original result'
    assert fresh.observe(handle) == result
    assert (root / 'dispatches').read_text().splitlines() == ['original']
    for path in root.rglob('*'):
        if path.is_file():
            assert b'memory-only' not in path.read_bytes()


def test_lost_acknowledgement_can_lookup_without_another_dispatch(worker):
    client, root, _ = worker
    request = ExecutionRequest('lost-ack', (sys.executable, '-c', "print('once')"), {}, 5)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.connect(str(root / 'control.sock'))
        _send(stream, {'schema': SCHEMA, 'authority': 'a'*64, 'resource': 'original-worker',
            'method': 'begin', 'payload': {'request_id': request.request_id, 'argv': list(request.argv),
                'env': {}, 'timeout_s': 5}}, 33554432)
        # Deliberately close without reading the acknowledgement.
    deadline = time.monotonic() + 5
    handle = None
    while handle is None and time.monotonic() < deadline:
        handle = client.lookup('lost-ack')
        time.sleep(.01)
    assert handle is not None
    assert client.begin(request) == handle
    assert _terminal(client, handle).result.stdout.strip() == 'once'
    assert (root / 'dispatches').read_text().splitlines() == ['lost-ack']


def test_control_binding_rejection_and_cancellation(worker):
    client, root, _ = worker
    request = ExecutionRequest('cancel', (sys.executable, '-c', 'import time;time.sleep(10)'), {}, 15)
    for resource, authority in [('different-worker', 'a'*64), ('original-worker', 'b'*64)]:
        wrong = WorkerControlClient(root / 'control.sock', resource=resource, authority_sha256=authority)
        with pytest.raises(BackendObservationError):
            wrong.begin(request)
    assert not (root / 'dispatches').exists()
    handle = client.begin(request)
    client.cancel(handle)
    assert _terminal(client, handle).state == 'cancelled'
    assert (root / 'control.sock').stat().st_mode & 0o777 == 0o600
    with pytest.raises(BackendObservationError):
        WorkerControlClient(root / 'missing.sock', resource='original-worker', authority_sha256='a'*64).lookup('cancel')
    assert (root / 'dispatches').read_text().splitlines() == ['cancel']


def test_server_requires_private_directory_and_refuses_existing_endpoint(tmp_path):
    supervisor = WorkerExecutionSupervisor(DurableExecutionAdmission(tmp_path, authority_sha256='a'*64),
        launcher=lambda *args: pytest.fail('no dispatch'))
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match='private'):
        WorkerControlServer(tmp_path / 'control.sock', supervisor, resource='worker')
    tmp_path.chmod(0o700)
    (tmp_path / 'control.sock').touch()
    with pytest.raises(ValueError, match='already exists'):
        WorkerControlServer(tmp_path / 'control.sock', supervisor, resource='worker')
    supervisor.close()


def test_oversized_frame_and_invalid_request_do_not_dispatch_or_echo_payload(worker):
    _, root, _ = worker
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(5)
        stream.connect(str(root / 'control.sock'))
        stream.sendall(struct.pack('!I', 33554433))
        assert _receive(stream, 1024) == {'schema': SCHEMA, 'ok': False}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(5)
        stream.connect(str(root / 'control.sock'))
        _send(stream, {'schema': SCHEMA, 'authority': 'a'*64, 'resource': 'original-worker',
            'method': 'begin', 'payload': {'secret': 'must-not-echo'}}, 1024)
        assert _receive(stream, 1024) == {'schema': SCHEMA, 'ok': False}
    assert not (root / 'dispatches').exists()


class _CpuRelayChannel:
    """Explicit local relay fixture, not a claim of real SSH validation."""
    def __init__(self):
        self.calls = []

    def run(self, argv, timeout_s, *, stdin_text):
        self.calls.append((argv, stdin_text))
        started = time.monotonic()
        result = subprocess.run(argv, input=stdin_text, text=True, capture_output=True, timeout=timeout_s)
        return ExecResult(result.returncode, result.stdout, result.stderr, time.monotonic()-started)


def test_isolated_relay_transports_request_only_on_stdin(worker):
    _, root, _ = worker
    channel = _CpuRelayChannel()
    relay = SshWorkerControlClient(channel, root / 'control.sock', python=sys.executable,
        resource='original-worker', authority_sha256='a'*64)
    request = ExecutionRequest('relay', (sys.executable, '-c', "import os;print(os.environ['VALUE'])"),
        {'VALUE': 'secret-stdin-sentinel'}, 5)
    handle = relay.begin(request)
    assert relay.lookup('relay') == handle
    result = _terminal(relay, handle)
    assert result.result.stdout.strip() == 'secret-stdin-sentinel'
    assert len(channel.calls) >= 3
    for argv, body in channel.calls:
        assert argv[1:4] == ['-I', '-S', '-c']
        assert 'secret-stdin-sentinel' not in ' '.join(argv)
    assert 'secret-stdin-sentinel' in channel.calls[0][1]
    assert (root / 'dispatches').read_text().splitlines() == ['relay']


def test_relay_failure_does_not_echo_or_retry_begin(worker):
    _, root, _ = worker
    channel = _CpuRelayChannel()
    relay = SshWorkerControlClient(channel, root / 'missing.sock', python=sys.executable,
        resource='original-worker', authority_sha256='a'*64)
    with pytest.raises(BackendObservationError) as error:
        relay.begin(ExecutionRequest('missing', (sys.executable, '-c', 'pass'), {'KEY': 'must-not-echo'}, 5))
    assert 'must-not-echo' not in str(error.value) and len(channel.calls) == 1
    assert not (root / 'dispatches').exists()
