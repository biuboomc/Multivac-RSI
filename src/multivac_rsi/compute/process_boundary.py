"""Linux process filesystem boundary; no scheduler or benchmark knowledge.

Runs as an inline trusted launcher before arbitrary worker commands. Landlock
rules and no-new-privileges are inherited by children. This is a filesystem
boundary, not a network or complete adversarial sandbox.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import platform
import sys


class ProcessBoundaryError(RuntimeError):
    pass


def _enable_loopback():
    """Allow local IPC only inside the newly created network namespace."""
    import fcntl
    import socket
    import struct
    request = bytearray(40)  # Linux ifreq; enough space for its native union.
    request[:2] = b'lo'
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
            fcntl.ioctl(control.fileno(), 0x8913, request, True)  # SIOCGIFFLAGS
            flags = struct.unpack_from('H', request, 16)[0]
            struct.pack_into('H', request, 16, flags | 1)  # IFF_UP; no external device.
            fcntl.ioctl(control.fileno(), 0x8914, request, True)  # SIOCSIFFLAGS
    except OSError as error:
        raise ProcessBoundaryError('cannot enable isolated loopback, errno=' + str(error.errno)) from error


def _enter_network_namespace(mode, *, loopback=False):
    """Trusted launch preparation, before privileges are dropped permanently."""
    if mode not in ('open', 'none'):
        raise ProcessBoundaryError('controlled network mode must be open or none')
    if not isinstance(loopback, bool):
        raise ProcessBoundaryError('offline_loopback must be boolean')
    if mode == 'none':
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.unshare(0x40000000) != 0:  # CLONE_NEWNET; no interfaces/routes inherited.
            raise ProcessBoundaryError('cannot create offline network namespace, errno=' + str(ctypes.get_errno()))
        if loopback:
            _enable_loopback()


class Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _call(libc, number, *args):
    result = libc.syscall(number, *args)
    if result < 0:
        raise ProcessBoundaryError("boundary syscall failed, errno=" + str(ctypes.get_errno()))
    return result


def _paths(values):
    if not isinstance(values, (list, tuple)) or not all(isinstance(value, str) and value.startswith("/") for value in values):
        raise ProcessBoundaryError("boundary paths must be absolute")
    return tuple(Path(value).resolve() for value in values)


def _check_proc_runtime_mounts():
    # Existing proc files include thread names needed by CUDA, but also kernel
    # controls. The provider must mount those controls read-only before this
    # compatibility policy is enabled; capabilities alone are insufficient.
    for value in ("/proc/sys", "/proc/sysrq-trigger", "/proc/irq", "/proc/fs", "/proc/bus"):
        if not os.statvfs(value).f_flag & getattr(os, "ST_RDONLY", 1):
            raise ProcessBoundaryError("proc runtime writes require read-only mount: " + value)


def apply_boundary(policy: dict, *, identity: tuple[int, int] | None = None) -> int:
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise ProcessBoundaryError("process boundary requires a supported Linux architecture")
    _enter_network_namespace(policy.get('network', 'open'), loopback=policy.get('offline_loopback', False))
    if identity is not None:
        if (not isinstance(identity, tuple) or len(identity) != 2
                or any(type(value) is not int or value < 1 for value in identity)
                or identity[0] == os.geteuid()):
            raise ProcessBoundaryError('research identity must be distinct positive uid/gid')
    owner = identity if identity is not None else (os.getuid(), os.getgid())
    denied = _paths(policy.get("deny_read_roots", []))
    proc_writes = policy.get("proc_runtime_writes", False)
    if not isinstance(proc_writes, bool):
        raise ProcessBoundaryError("proc_runtime_writes must be boolean")
    if proc_writes:
        _check_proc_runtime_mounts()
    writable = _paths(policy.get("writable_roots", []))
    if not denied or not writable or Path("/") in denied or Path("/") in writable:
        raise ProcessBoundaryError("boundary requires explicit private and writable roots")
    if any(root == private or root.is_relative_to(private) or private.is_relative_to(root)
           for root in writable for private in denied):
        raise ProcessBoundaryError("writable roots overlap private paths")
    for root in writable:
        root.mkdir(parents=True, exist_ok=True)
    for root in _paths(policy.get("prepare_roots", [])):
        if root not in writable:
            raise ProcessBoundaryError("prepared directory must be an explicit writable root")
        if root.stat().st_uid != owner[0] or root.stat().st_gid != owner[1]:
            os.chown(root, *owner)
    home = policy.get("home")
    if home:
        home_path = Path(home).resolve()
        if not any(home_path == root or home_path.is_relative_to(root) for root in writable):
            raise ProcessBoundaryError("boundary home must be writable")
        home_path.mkdir(parents=True, exist_ok=True)
        if identity is not None:
            os.chown(home_path, *owner)
        os.environ["HOME"] = str(home_path)
        os.environ.setdefault("XDG_CACHE_HOME", str(home_path / ".cache"))
    for name in policy.get("scrub_environment", []):
        os.environ.pop(name, None)
    if policy.get("path"):
        os.environ["PATH"] = str(policy["path"])
    libc = ctypes.CDLL(None, use_errno=True)
    abi = _call(libc, 444, 0, 0, 1)
    # ABI 1 covers the essential rights. Later ABI additions are declared
    # when available, so a newer runtime cannot silently permit those writes.
    read = (1 << 0) | (1 << 2)  # execute/read-file; listing metadata is public.
    write = (1 << 1) | sum(1 << bit for bit in range(4, 13))
    if abi >= 2:
        write |= 1 << 13  # cross-directory refer
    if abi >= 3:
        write |= 1 << 14  # truncate
    handled = read | write
    rules = Ruleset(handled)
    rules_fd = _call(libc, 444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    def allow(path, rights):
        fd = os.open(str(path), os.O_PATH | os.O_CLOEXEC)
        try:
            if not path.is_dir():
                rights &= (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14)
            if rights:
                rule = PathRule(rights, fd)
                _call(libc, 445, rules_fd, 1, ctypes.byref(rule), 0)
        finally:
            os.close(fd)
    seen = set()
    def allow_public(path):
        path = path.resolve()
        if path in seen or any(path == private or path.is_relative_to(private) for private in denied):
            return
        seen.add(path)
        if any(private.is_relative_to(path) for private in denied):
            if not path.is_dir():
                raise ProcessBoundaryError("private path has a non-directory ancestor")
            for child in path.iterdir():
                allow_public(child)
        else:
            allow(path, read)
    try:
        allow_public(Path("/"))
        for root in writable:
            allow(root, handled)
        if proc_writes:
            # Only existing-file writes; no proc entry creation/removal, no
            # extra read grants. Covers child processes and future threads.
            allow(Path("/proc"), (1 << 1) | ((1 << 14) if abi >= 3 else 0))
        # Device access is an explicit adapter policy; no device is invented.
        for value in policy.get("writable_devices", []):
            device = Path(value)
            if device.exists():
                allow(device, read | (1 << 1))
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise ProcessBoundaryError("cannot set no-new-privileges")
        if identity is not None:
            # Namespace/rules setup needs bootstrap privileges. Drop every
            # identity before clearing capabilities and executing research.
            os.setgroups([])
            os.setresgid(identity[1], identity[1], identity[1])
            os.setresuid(identity[0], identity[0], identity[0])
        # Keep root ownership compatibility while dropping privileged actions.
        class CapHeader(ctypes.Structure):
            _fields_ = [("version",ctypes.c_uint32),("pid",ctypes.c_int)]
        class CapData(ctypes.Structure):
            _fields_ = [("effective",ctypes.c_uint32),("permitted",ctypes.c_uint32),("inheritable",ctypes.c_uint32)]
        caps = (CapData * 2)()
        header = CapHeader(0x20080522,0)
        if libc.capset(ctypes.byref(header),ctypes.byref(caps)) != 0:
            raise ProcessBoundaryError("cannot drop process capabilities")
        _call(libc, 446, rules_fd, 0)
    finally:
        os.close(rules_fd)
    # Do not carry pre-boundary descriptors into research processes.
    os.closerange(3, 1048576)
    return abi


def main():
    try:
        policy = json.loads(sys.argv[1])
        argv = sys.argv[2:]
        if not argv:
            raise ProcessBoundaryError("worker command is required")
        apply_boundary(policy)
        os.execvpe(argv[0], argv, os.environ)
    except Exception as error:
        print("Process boundary refused execution: " + str(error), file=sys.stderr)
        return 125


if __name__ == "__main__":
    sys.exit(main())
