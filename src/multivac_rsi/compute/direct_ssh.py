"""Unit-side pieces of direct ssh (``Policy.direct_ssh``), shared by adapters.

The agent logs in to the unit's own sshd with a per-lease key it generated; the
Host installs only the public key, with a forced command that records each
session in the unit, and relays the connection's bytes (``DIRECT_SSH_RELAY``).
Revoking a grant removes the key and returns the unit-side record.

The record is written inside the unit, where the agent is root: it documents
the session but is not tamper-proof. The Host-side ledger (grant, connection
byte counts and durations, record digest) is.
"""

from __future__ import annotations

import re
import shlex

GRANT_ID = re.compile(r"ssh-[a-f0-9]{16}")
RECORD_DIR = ".ssh/multivac-rsi"  # relative to the login user's home

# Forced command: run what was asked, record it first. ``$1`` is the grant id.
RECORDER = r"""#!/bin/sh
grant=$1
dir="$HOME/.ssh/multivac-rsi"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
if [ -n "$SSH_ORIGINAL_COMMAND" ]; then
  printf '%s\tcommand\t%s\n' "$(now)" "$SSH_ORIGINAL_COMMAND" >> "$dir/$grant.log"
  case "$SSH_ORIGINAL_COMMAND" in
    internal-sftp*)
      for server in /usr/lib/openssh/sftp-server /usr/libexec/openssh/sftp-server /usr/lib/ssh/sftp-server; do
        [ -x "$server" ] && exec "$server"
      done ;;
  esac
  exec /bin/sh -c "$SSH_ORIGINAL_COMMAND"
fi
printf '%s\tinteractive\n' "$(now)" >> "$dir/$grant.log"
shell=$(getent passwd "$(id -un)" 2>/dev/null | cut -d: -f7)
[ -x "$shell" ] || shell=/bin/sh
if [ -t 0 ] && command -v script >/dev/null 2>&1; then
  exec script -qfa "$dir/$grant.tty" -c "$shell -l"
fi
exec "$shell" -l
"""

# Runs in the unit with the TCP port as argv[1]; stdin/stdout carry the ssh bytes.
DIRECT_SSH_RELAY = r"""
import os, socket, sys, threading
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
def up():
    try:
        while True:
            data = os.read(0, 65536)
            if not data:
                break
            s.sendall(data)
    finally:
        try:
            s.shutdown(socket.SHUT_WR)
        except OSError:
            pass
threading.Thread(target=up, daemon=True).start()
while True:
    data = s.recv(65536)
    if not data:
        break
    while data:
        data = data[os.write(1, data):]
"""

_RECORD_LIMIT = 1 << 20


def _grant(grant_id: str) -> str:
    if not isinstance(grant_id, str) or not GRANT_ID.fullmatch(grant_id):
        raise ValueError("invalid ssh grant id")
    return grant_id


def direct_ssh_authorized_line(grant_id: str, public_key: str) -> str:
    """``authorized_keys`` line: forced recorder, pty allowed, no agent or X11 forwarding."""
    _grant(grant_id)
    parts = public_key.split()
    if len(parts) != 2 or not re.fullmatch(r"[a-z0-9-]+", parts[0]) or not re.fullmatch(r"[A-Za-z0-9+/=]+", parts[1]):
        raise ValueError("public key must be canonical '<type> <base64>'")
    return (f'command="/bin/sh $HOME/{RECORD_DIR}/record {grant_id}",pty,no-agent-forwarding,no-X11-forwarding '
            f"{parts[0]} {parts[1]} multivac-rsi:{grant_id}")


def direct_ssh_install_script(line: str) -> str:
    """Shell script (run by the Host channel) installing the recorder and one key line."""
    grant_id = _grant(line.rsplit("multivac-rsi:", 1)[-1])
    return "\n".join([
        "umask 077",
        f'mkdir -p "$HOME/{RECORD_DIR}" || exit 1',
        f'printf "%s" {shlex.quote(RECORDER)} > "$HOME/{RECORD_DIR}/record" || exit 1',
        'keys="$HOME/.ssh/authorized_keys"',
        f'{{ [ -f "$keys" ] && grep -v " multivac-rsi:{grant_id}$" "$keys"; printf "%s\\n" {shlex.quote(line)}; }} '
        '> "$keys.multivac-rsi" || exit 1',
        'mv "$keys.multivac-rsi" "$keys"',
    ])


def direct_ssh_revoke_script(grant_id: str) -> str:
    """Remove the grant's key line; print and delete its record (bounded)."""
    _grant(grant_id)
    return "\n".join([
        'keys="$HOME/.ssh/authorized_keys"',
        f'if [ -f "$keys" ]; then grep -v " multivac-rsi:{grant_id}$" "$keys" > "$keys.multivac-rsi"; '
        'mv "$keys.multivac-rsi" "$keys" || exit 1; fi',
        f'for x in "$HOME/{RECORD_DIR}/{grant_id}.log" "$HOME/{RECORD_DIR}/{grant_id}.tty"; do',
        f'  if [ -f "$x" ]; then echo "== ${{x##*/}}"; tail -c {_RECORD_LIMIT} "$x"; rm -f "$x"; fi',
        "done",
        "exit 0",
    ])
