"""Stdlib-only private socket relay, suitable for isolated SSH Python startup.

Request bodies arrive on stdin; neither argv nor disk stores execution env.
The relay connects only to an existing endpoint and never starts a worker.
"""
import json
import socket
import struct
import sys


def _exact(stream, length):
    output = bytearray()
    while len(output) < length:
        chunk = stream.recv(length - len(output))
        if not chunk:
            raise ValueError('incomplete worker response')
        output.extend(chunk)
    return bytes(output)


def main():
    try:
        if len(sys.argv) != 4:
            raise ValueError('relay configuration required')
        path, timeout, limit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        if timeout < 1 or not 1 <= limit <= 2**32 - 1:
            raise ValueError('relay bounds invalid')
        payload = sys.stdin.buffer.read(limit + 1)
        if not 0 < len(payload) <= limit:
            raise ValueError('request exceeds relay bound')
        json.loads(payload)  # Malformed bodies do not reach the worker.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(timeout)
            stream.connect(path)
            stream.sendall(struct.pack('!I', len(payload)) + payload)
            length = struct.unpack('!I', _exact(stream, 4))[0]
            if not 0 < length <= limit:
                raise ValueError('response exceeds relay bound')
            response = _exact(stream, length)
        json.loads(response)
        sys.stdout.buffer.write(response)
        return 0
    except Exception:
        # Never echo a command, credential, provider output or request body.
        sys.stderr.write('worker control relay unresolved; retain original identity\n')
        return 1


if __name__ == '__main__':
    sys.exit(main())
