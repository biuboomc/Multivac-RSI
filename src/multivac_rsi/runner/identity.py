"""Can the Gate tell the runner's calls from the Agent's? (Q8 A, ``runner_identity``)

The worker relay stamps the runner's calls (``multivac_rsi.gate_relay``), and
the Gate trusts that stamp because only the relay holds the Gate token. That
holds while no Agent tool can act as the runner or read the token:

* ``protected``: relay transport, no CAP_SYS_PTRACE in the runner's
  effective set, and a probe child finds the token's name nowhere it can read;
* ``unprotected:direct``: the tools hold the token (``tool_gate_transport:
  direct``), so a tool can stamp itself;
* ``unprotected:cap_sys_ptrace``: a tool with that capability could act inside
  the runner;
* ``unprotected:token_readable``: the probe read the token's name in some other
  process's environment or command line.

The probe is a forked child -- another pid, the tools' credentials -- run
after the token is popped and the runner made non-dumpable. It skips its own
pid and the runner's: both carry the runner's initial environment strings,
which neither pop nor unsetenv overwrites. The runner's own environ must be
unreadable to it (``runner_environ: unreadable``), which is the check that
the non-dumpable mark took.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os

TOKEN_NAME = "RSI_AGENT_GATE_TOKEN"
CAP_SYS_PTRACE = 19
PR_SET_DUMPABLE = 4


def effective_capabilities(status_path: str = "/proc/self/status") -> int | None:
    try:
        with open(status_path, encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("CapEff:"):
                    return int(line.split()[1], 16)
    except (OSError, ValueError, IndexError):
        return None
    return None


def set_not_dumpable() -> bool:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def count_name(name: str = TOKEN_NAME, *, skip=(), proc: str = "/proc") -> dict:
    """Readable occurrences of ``name`` across ``/proc/*/environ`` and ``/proc/*/cmdline``."""
    needle = name.encode()
    counts = {"environ": 0, "cmdline": 0}
    try:
        pids = [entry for entry in os.listdir(proc) if entry.isdigit() and int(entry) not in skip]
    except OSError:
        return counts
    for pid in pids:
        for kind in counts:
            try:
                with open(os.path.join(proc, pid, kind), "rb") as handle:
                    if needle in handle.read():
                        counts[kind] += 1
            except OSError:
                continue
    return counts


def _readable(path: str) -> str:
    try:
        with open(path, "rb") as handle:
            handle.read(1)
        return "readable"
    except PermissionError:
        return "unreadable"
    except OSError as error:
        return "unreadable" if error.errno in (errno.EACCES, errno.EPERM) else "missing"


def probe(name: str = TOKEN_NAME) -> dict:
    """Run the count in a forked child, so it reads /proc as a tool would."""
    runner = os.getpid()
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:  # pragma: no cover - the child's coverage is not collected
        try:
            os.close(read_end)
            found = {"counts": count_name(name, skip=(os.getpid(), runner)),
                     "runner_environ": _readable(f"/proc/{runner}/environ")}
            os.write(write_end, json.dumps(found).encode())
        finally:
            os._exit(0)
    os.close(write_end)
    chunks = []
    try:
        while True:
            chunk = os.read(read_end, 65536)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(read_end)
        os.waitpid(child, 0)
    try:
        return json.loads(b"".join(chunks) or b"{}")
    except ValueError:
        return {}


def runner_identity(transport: str, *, name: str = TOKEN_NAME) -> dict:
    """The session report's ``runner_identity`` and the evidence for it."""
    if transport != "unix_relay":
        return {"runner_identity": "unprotected:direct", "transport": transport}
    dumpable_off = set_not_dumpable()
    capabilities = effective_capabilities()
    found = probe(name) if hasattr(os, "fork") else {}
    counts = found.get("counts") or {}
    record = {"transport": transport, "not_dumpable": dumpable_off,
              "cap_eff": None if capabilities is None else format(capabilities, "x"),
              "token_name_readable": counts, "runner_environ": found.get("runner_environ")}
    if capabilities is None or capabilities & (1 << CAP_SYS_PTRACE):
        identity = "unprotected:cap_sys_ptrace"
    elif any(counts.values()):
        identity = "unprotected:token_readable"
    else:
        identity = "protected"
    return {"runner_identity": identity, **record}
