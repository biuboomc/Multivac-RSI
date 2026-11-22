"""Stdlib CPU probe on a worker with actual Landlock and namespace support."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def main():
    sys.path.insert(0, sys.argv[1]+'/src')
    from multivac_rsi.compute.execution import ExecutionRequest
    from multivac_rsi.compute.worker_identity import ResearchIdentityLauncher
    abi = ctypes.CDLL(None, use_errno=True).syscall(444, 0, 0, 1)
    assert abi > 0, 'worker kernel does not support required Landlock'
    with tempfile.TemporaryDirectory(prefix='multivac-rsi-node-boundary-') as temporary:
        root = Path(temporary)
        root.chmod(0o777)
        control = root/'control'
        control.mkdir(mode=0o755)
        private = control/'guarded'
        private.write_text('fixture-only')
        private.chmod(0o644)
        work = root/'work'
        launcher = ResearchIdentityLauncher(python=sys.executable, uid=65534, gid=65534,
            pid_namespace_unshare=shutil.which('unshare'), boundary_policy={
                'deny_read_roots': [str(control)], 'writable_roots': [str(work)],
                'prepare_roots': [str(work)], 'home': str(work/'home'), 'network': 'none'})
        source = '''import errno,os,socket,sys
from pathlib import Path
assert os.getuid()==65534 and os.getppid()==1
assert Path(os.environ['HOME']).stat().st_uid==65534
Path(os.environ['HOME'],'allowed').write_text('authorized')
for path in [sys.argv[1],'/proc/self/root'+sys.argv[1]]:
 try: Path(path).read_bytes()
 except PermissionError: pass
 else: raise AssertionError('private read permitted')
try: Path(sys.argv[2]).write_text('outside')
except PermissionError: pass
else: raise AssertionError('outside write permitted')
with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as connection:
 connection.settimeout(.2)
 try: connection.connect(('203.0.113.2',53))
 except OSError as error: assert error.errno in [errno.ENETUNREACH,errno.EHOSTUNREACH]
 else: raise AssertionError('external network reachable')
print('combined-boundary-verified')
'''
        process = launcher('native-cpu-probe', ExecutionRequest('combined',
            (sys.executable, '-c', source, str(private), str(root/'outside')), {}, 10))
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode==0, stderr.decode()
        assert stdout.strip()==b'combined-boundary-verified' and not (root/'outside').exists()
        assert (work/'home'/'allowed').read_text()=='authorized'
    print(json.dumps({'landlock_abi': abi, 'combined_boundary_passed': True,
        'uid_drop': True, 'pid_namespace': True, 'private_read_denied': True,
        'outside_write_denied': True, 'authorized_write': True, 'external_network_denied': True,
        'gpu_requests': 0, 'paid_api_requests': 0}))


if __name__ == '__main__':
    main()
