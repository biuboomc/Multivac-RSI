"""Trusted namespace PID 1; never changes uid or applies research environment.

unshare's parent-death SIGKILL therefore stays armed. Identity-changing research
bootstrap runs as a child. PID 1 exit terminates every namespace descendant.
"""
import os
import subprocess
import sys


def main():
    try:
        if os.getpid() != 1 or not sys.argv[1:]:
            raise ValueError('trusted PID namespace init required')
        child = subprocess.Popen(sys.argv[1:], stdin=sys.stdin.buffer, env={}, close_fds=True)
        result = child.wait()
        return result if result >= 0 else 128-result
    except Exception:
        sys.stderr.write('research PID namespace bootstrap refused execution\n')
        return 125


if __name__ == '__main__':
    sys.exit(main())
