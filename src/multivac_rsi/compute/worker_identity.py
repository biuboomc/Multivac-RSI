"""Backend-private launcher separating research uid from control uid.

This grants no filesystem/network policy. Optional trusted unshare places the
trusted init at PID 1; its exit kills all namespace descendants, including
processes that change sessions. The backend supplies mounts and other policies.
"""
import json
import os
from pathlib import Path
import subprocess
from collections.abc import Mapping
from multivac_rsi.config_snapshot import freeze_json, thaw_json

from multivac_rsi.compute.execution import ExecutionRequest


class ResearchIdentityLauncher:
    def __init__(self, *, python, uid, gid, pid_namespace_unshare=None, boundary_policy=None):
        if not hasattr(os, 'setresuid') or not hasattr(os, 'setresgid'):
            raise ValueError('research identity launcher requires a Linux worker')
        if not isinstance(python, str) or not python.startswith('/') or '\0' in python:
            raise ValueError('research bootstrap requires an absolute trusted interpreter')
        if type(uid) is not int or type(gid) is not int or uid < 1 or gid < 1:
            raise ValueError('research uid/gid must be positive integers')
        if uid == os.geteuid():
            raise ValueError('research uid must differ from control uid')
        if pid_namespace_unshare is not None and (not isinstance(pid_namespace_unshare, str)
                or not pid_namespace_unshare.startswith('/') or '\0' in pid_namespace_unshare):
            raise ValueError('PID namespace requires an absolute trusted unshare executable')
        if boundary_policy is not None and not isinstance(boundary_policy, Mapping):
            raise ValueError('research process boundary must be a trusted policy mapping')
        self.python, self.uid, self.gid = python, uid, gid
        self.pid_namespace_unshare = pid_namespace_unshare
        self._source = Path(__file__).with_name('worker_identity_bootstrap.py').read_text(encoding='utf-8')
        self.boundary_policy = None if boundary_policy is None else freeze_json(boundary_policy)
        if boundary_policy is not None:
            source = Path(__file__).with_name('process_boundary.py').read_text(encoding='utf-8')
            self._source = self._source.replace('BOUNDARY_SOURCE = None', 'BOUNDARY_SOURCE = '+repr(source))
        self._init_source = Path(__file__).with_name('worker_namespace_init.py').read_text(encoding='utf-8')

    def __call__(self, resource, request):
        if not isinstance(request, ExecutionRequest):
            raise TypeError('research launcher requires a typed request')
        argv = [self.python, '-I', '-S', '-c', self._source, str(self.uid), str(self.gid)]
        if self.pid_namespace_unshare is not None:
            argv = [self.pid_namespace_unshare, '--mount', '--pid', '--fork', '--mount-proc',
                '--kill-child=SIGKILL', '--', self.python, '-I', '-S', '-c', self._init_source, *argv]
        process = subprocess.Popen(argv,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={}, start_new_session=True, umask=0o077)
        try:
            body = json.dumps({'argv': list(request.argv), 'env': dict(request.env),
                'boundary_policy': None if self.boundary_policy is None else thaw_json(self.boundary_policy)},
                separators=(',', ':'), allow_nan=False).encode()
            process.stdin.write(body)
            process.stdin.close()
        except BrokenPipeError:
            # Return the original measurable refusal, never an unconfined retry.
            pass
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            process.stdin = None
        return process
