"""Operator CPU probe of real SSH; no scheduler, GPU, API or research execution.

Run start remotely, controller on the control host, then stop remotely. The
caller supplies a unique private root and configures PYTHONPATH on both hosts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from multivac_rsi.compute.execution import ExecutionRequest
from multivac_rsi.compute.execution_admission import DurableExecutionAdmission
from multivac_rsi.compute.ssh_channel import SshSessionChannel, SshTarget
from multivac_rsi.compute.worker_control import WorkerControlServer
from multivac_rsi.compute.worker_control_ssh import SshWorkerControlClient
from multivac_rsi.compute.worker_supervisor import WorkerExecutionSupervisor


def serve(root):
    def launch(resource, request):
        with (root / 'dispatches').open('a') as stream:
            stream.write(request.request_id + '\n')
        return subprocess.Popen(request.argv, env={**os.environ, **dict(request.env)},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True)
    supervisor = WorkerExecutionSupervisor(DurableExecutionAdmission(root, authority_sha256='a'*64), launcher=launch)
    server = WorkerControlServer(root / 'control.sock', supervisor, resource='ssh-cpu-probe')
    server.timeout = .1
    try:
        while not (root / 'stop').exists():
            server.handle_request()
    finally:
        server.server_close()
        supervisor.close()


def controller(args):
    channel = SshSessionChannel(SshTarget(host=args.host, user=args.user,
        extra_ssh_args=('-o', 'ClearAllForwardings=yes', '-o', 'ConnectTimeout=15')))
    client = SshWorkerControlClient(channel, args.root + '/control.sock', python=args.python,
        resource='ssh-cpu-probe', authority_sha256='a'*64)
    if args.mode == 'crash':
        script = ("import os,time\nfrom pathlib import Path\n"
            "assert os.environ['RSI_PROBE_VALUE']=='stdin-only-sentinel'\n"
            f"while not Path({(args.root+'/release')!r}).exists(): time.sleep(.05)\n"
            "print('original-ssh-output')")
        client.begin(ExecutionRequest('original-ssh', (args.python, '-c', script),
            {'RSI_PROBE_VALUE': 'stdin-only-sentinel'}, 120))
        os._exit(23)
    original = client.lookup('original-ssh')
    assert original is not None and client.observe(original).state == 'running'
    released = channel.run([args.python, '-I', '-S', '-c',
        'import pathlib,sys;pathlib.Path(sys.argv[1]).touch()', args.root+'/release'], 30)
    assert released.ok
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        observed = client.observe(original)
        if observed.terminal:
            break
        time.sleep(.1)
    assert observed.state == 'completed' and observed.result.exit_code == 0
    assert observed.result.stdout.strip() == 'original-ssh-output'
    assert client.observe(original) == observed
    count = channel.run([args.python, '-I', '-S', '-c',
        'import pathlib,sys;print(pathlib.Path(sys.argv[1]).read_text())', args.root+'/dispatches'], 30)
    assert count.ok and count.stdout.split() == ['original-ssh']
    channel.close()
    print(json.dumps({'transport': 'real-ssh', 'original_handle': original.id,
        'original_request_sha256': original.request_sha256, 'state': observed.state,
        'dispatch_count': 1, 'stdout': observed.result.stdout.strip(),
        'controller_crash_recovered': True, 'gpu_requests': 0, 'paid_api_requests': 0}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['start', 'serve', 'crash', 'observe', 'stop'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--host')
    parser.add_argument('--user')
    parser.add_argument('--python', default='/usr/bin/python3')
    args = parser.parse_args()
    root = Path(args.root)
    if args.mode == 'start':
        root.mkdir(mode=0o700)  # Refuse reuse of an old validation directory.
        process = subprocess.Popen([sys.executable, __file__, 'serve', '--root', str(root)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
        deadline = time.monotonic() + 10
        while not (root / 'control.sock').exists() and time.monotonic() < deadline:
            assert process.poll() is None
            time.sleep(.05)
        assert (root / 'control.sock').exists()
        print(json.dumps({'worker_pid': process.pid, 'root': str(root)}))
    elif args.mode == 'serve':
        serve(root)
    elif args.mode == 'stop':
        # Release a blocked probe even if the controller failed midway.
        (root / 'release').touch()
        (root / 'stop').touch()
    else:
        if not args.host or not args.user:
            parser.error('controller requires --host and --user')
        controller(args)


if __name__ == '__main__':
    main()
