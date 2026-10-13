"""Stdlib-only irreversible identity drop before applying research environment."""
import ctypes
import json
import os
import sys


BOUNDARY_SOURCE = None  # Replaced only by the trusted launcher's frozen source.


def main():
    try:
        uid, gid = int(sys.argv[1]), int(sys.argv[2])
        if uid < 1 or gid < 1 or uid == os.geteuid():
            raise ValueError('research identity must differ from controller')
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict) or set(payload) != {'argv', 'env', 'boundary_policy'}:
            raise ValueError('invalid research command')
        argv, environment = payload['argv'], payload['env']
        if (not isinstance(argv, list) or not argv or any(not isinstance(v, str) or '\0' in v for v in argv)
                or not isinstance(environment, dict)
                or any(not isinstance(k, str) or not isinstance(v, str) for k, v in environment.items())):
            raise ValueError('invalid research command')
        boundary = payload['boundary_policy']
        if BOUNDARY_SOURCE is not None:
            if not isinstance(boundary, dict):
                raise ValueError('configured process boundary missing')
            scope = {'__name__': 'trusted_process_boundary'}
            exec(compile(BOUNDARY_SOURCE, '<trusted-process-boundary>', 'exec'), scope)
            scope['apply_boundary'](boundary, identity=(uid, gid))
        else:
            if boundary is not None:
                raise ValueError('untrusted process boundary')
            # All three identities are dropped; no saved root uid/gid survives.
            os.setgroups([])
            os.setresgid(gid, gid, gid)
            os.setresuid(uid, uid, uid)
            libc = ctypes.CDLL(None, use_errno=True)
            class Header(ctypes.Structure):
                _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]
            class Data(ctypes.Structure):
                _fields_ = [('effective', ctypes.c_uint32), ('permitted', ctypes.c_uint32),
                    ('inheritable', ctypes.c_uint32)]
            if libc.capset(ctypes.byref(Header(0x20080522, 0)), ctypes.byref((Data * 2)())) != 0:
                raise ValueError('capability drop failed')
            if libc.prctl(38, 1, 0, 0, 0) != 0:
                raise ValueError('no-new-privileges failed')
        if os.getresuid() != (uid, uid, uid) or os.getresgid() != (gid, gid, gid) or os.getgroups():
            raise ValueError('identity drop incomplete')
        # Research values (including dynamic loader settings) are applied only
        # after the irreversible drop. Bootstrap itself starts with empty env.
        os.closerange(3, 1048576)
        defaults = {name: os.environ[name] for name in ('HOME', 'XDG_CACHE_HOME', 'PATH') if name in os.environ}
        os.execvpe(argv[0], argv, {**defaults, **environment})
    except Exception:
        sys.stderr.write('research identity bootstrap refused execution\n')
        return 125


if __name__ == '__main__':
    sys.exit(main())
