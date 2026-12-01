"""Linux process filesystem boundary; no scheduler or benchmark knowledge.

Runs as an inline trusted launcher before arbitrary worker commands. Landlock
rules and no-new-privileges are inherited by children. This is a filesystem
boundary, not a network or complete adversarial sandbox.

A worker that has already been through this launcher holds no capability at
all, and it may still narrow itself further for a child it starts:
:func:`tighten_argv` builds the command line for that, and every right it can
ask for is one the kernel grants without privilege. Landlock domains nest and
intersect, so such a child domain can only take access away, never return it.
What needs a capability -- a network namespace, another identity, preparing or
owning a directory -- is deliberately not reachable that way, so the residue a
tightened child keeps is the network and the signals it already had.

A tightened child is an **allow list**, and the worker policy a deny list.
The difference is not a preference. A deny list is complete only in whoever
wrote it: it grants everything else, which means walking the tree above each
private path to grant its siblings one by one -- over directories another
attempt or another episode is creating and removing while the walk runs. An
allow list grants the child's own sandbox, this runtime's own files and two
devices, and denies the rest by default, so nothing is walked, nothing can
vanish mid-walk, and a path nobody thought of is denied rather than granted.
Which also means a mistake in that list stops the child from starting, where
a mistake in a deny list would have been silent.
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


class LandlockUnavailable(ProcessBoundaryError):
    """This kernel has no Landlock, so no rule asked for was installed.

    Separate from every other refusal because a caller must be able to tell
    "this host cannot confine the child" from "the policy was wrong", and
    answer the first by refusing its own work rather than running unconfined.
    """


#: ``main`` leaves by one of these, so a parent reading an exit status learns
#: which of the two happened without parsing the message.
EXIT_REFUSED = 125
EXIT_NO_LANDLOCK = 126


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
        number = ctypes.get_errno()
        failure = ProcessBoundaryError("boundary syscall failed, errno=" + str(number))
        failure.errno = number
        raise failure
    return result


def _paths(values):
    if not isinstance(values, (list, tuple)) or not all(isinstance(value, str) and value.startswith("/") for value in values):
        raise ProcessBoundaryError("boundary paths must be absolute")
    return tuple(Path(value).resolve() for value in values)


def _check_roots(denied, writable):
    """The shape both the launcher and a tightening caller must satisfy."""
    if not denied or not writable or Path("/") in denied or Path("/") in writable:
        raise ProcessBoundaryError("boundary requires explicit private and writable roots")
    if any(root == private or root.is_relative_to(private) or private.is_relative_to(root)
           for root in writable for private in denied):
        raise ProcessBoundaryError("writable roots overlap private paths")


def _rights(abi, deny_listing=False):
    """Which rights are declared, hence which absences are refusals.

    Listing a directory is public by default: a denied root gives up the
    contents of its files and keeps its names. ``deny_listing`` declares that
    right too, so the names go as well -- and because it is declared, every
    public directory has to be granted it explicitly or nothing could be
    listed anywhere.
    """
    read = (1 << 0) | (1 << 2)  # execute/read-file
    if deny_listing:
        read |= 1 << 3  # read-dir
    write = (1 << 1) | sum(1 << bit for bit in range(4, 13))
    if abi >= 2:
        write |= 1 << 13  # cross-directory refer
    if abi >= 3:
        write |= 1 << 14  # truncate
    return read, read | write


def _check_proc_runtime_mounts():
    # Existing proc files include thread names needed by CUDA, but also kernel
    # controls. The provider must mount those controls read-only before this
    # compatibility policy is enabled; capabilities alone are insufficient.
    for value in ("/proc/sys", "/proc/sysrq-trigger", "/proc/irq", "/proc/fs", "/proc/bus"):
        if not os.statvfs(value).f_flag & getattr(os, "ST_RDONLY", 1):
            raise ProcessBoundaryError("proc runtime writes require read-only mount: " + value)


#: The devices a tightened child is given, fixed here rather than asked for:
#: a child domain declares WRITE_FILE, so without a rule even ``/dev/null``
#: answers EACCES and a program that writes to ``os.devnull`` fails, and a
#: caller that had to list devices would be choosing policy. ``/dev/urandom``
#: is read-only and is here because an interpreter may seed from it at
#: startup; writing to it is nobody's need.
TIGHTENED_DEVICES_RW = ("/dev/null", "/dev/zero")
TIGHTENED_DEVICES_RO = ("/dev/urandom",)
#: Keys that belong to a worker policy and need a capability or an ownership
#: this runtime no longer has. Refused beside an allow list rather than
#: quietly ignored, so a caller cannot believe it asked for one of them.
WORKER_ONLY_KEYS = ("deny_read_roots", "prepare_roots", "home", "scrub_environment",
                    "proc_runtime_writes", "writable_devices", "network",
                    "offline_loopback", "path")


def runtime_read_roots():
    """This runtime's own files, so a tightened child can still start.

    Chosen here and not by the caller: a task package naming these would be
    guessing at the runtime's layout, and a package that guessed wrong would
    get a child that cannot import ``json``. Everything is resolved, so a
    ``/lib`` that is a link to ``/usr/lib`` is one root and not two.
    """
    import sysconfig
    wanted = [sys.executable, sys.base_prefix, sys.prefix,
              sysconfig.get_config_var("LIBDIR"), "/lib", "/lib64", "/usr/lib", "/usr/lib64"]
    wanted += [sysconfig.get_paths().get(name) for name in
               ("stdlib", "platstdlib", "purelib", "platlib")]
    if sys.executable:
        # Under -S, site.venv() is skipped so sys.prefix stays at base_prefix;
        # inspect the unresolved executable directory (and parent) for pyvenv.cfg.
        exe_dir = Path(os.path.abspath(sys.executable)).parent
        for candidate in (exe_dir, exe_dir.parent):
            try:
                if (candidate / "pyvenv.cfg").is_file():
                    wanted.append(str(candidate))
                    break
            except OSError:
                continue
    roots = []
    for value in wanted:
        if not value:
            continue
        try:
            root = Path(value).resolve()
        except OSError:
            continue
        if root.exists() and root not in roots and root != Path("/"):
            roots.append(root)
    return roots


def landlock_abi():
    """Which Landlock this kernel speaks, or minus the errno that refused it.

    One syscall; no ruleset is created and no rule installed, so a caller may
    ask before deciding whether it can confine a child at all, and a record
    can say which version confined it. Negative means it cannot: ``-38`` is a
    kernel without the feature.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    answer = libc.syscall(444, 0, 0, 1)
    return answer if answer >= 0 else -ctypes.get_errno()


def apply_boundary(policy: dict, *, identity: tuple[int, int] | None = None) -> int:
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise ProcessBoundaryError("process boundary requires a supported Linux architecture")
    # First, because the keys below are acted on and not merely read: a
    # network namespace is entered and the proc mounts are checked before any
    # root is looked at, so a policy that mixes the two shapes has to be
    # refused here rather than after half of it has happened.
    allow_mode = "allow_read_roots" in policy
    if allow_mode:
        named = [key for key in WORKER_ONLY_KEYS if key in policy]
        if named:
            raise ProcessBoundaryError(
                "an allow list cannot be combined with a worker policy key: " + ", ".join(named))
    _enter_network_namespace(policy.get('network', 'open'), loopback=policy.get('offline_loopback', False))
    if identity is not None:
        if (not isinstance(identity, tuple) or len(identity) != 2
                or any(type(value) is not int or value < 1 for value in identity)
                or identity[0] == os.geteuid()):
            raise ProcessBoundaryError('research identity must be distinct positive uid/gid')
    owner = identity if identity is not None else (os.getuid(), os.getgid())
    denied = _paths(policy.get("deny_read_roots", []))
    # ``allow_mode`` is decided above, by the key's presence and not by its
    # contents: an allow list naming nothing beyond the writable sandbox is
    # the tightest policy there is, and the most likely one a caller wants.
    allowed = _paths(policy.get("allow_read_roots", []))
    deny_listing = policy.get("deny_listing", False)
    if not isinstance(deny_listing, bool):
        raise ProcessBoundaryError("deny_listing must be boolean")
    proc_writes = policy.get("proc_runtime_writes", False)
    if not isinstance(proc_writes, bool):
        raise ProcessBoundaryError("proc_runtime_writes must be boolean")
    if proc_writes:
        _check_proc_runtime_mounts()
    writable = _paths(policy.get("writable_roots", []))
    if allow_mode:
        if not writable or Path("/") in allowed or Path("/") in writable:
            raise ProcessBoundaryError("an allow list requires explicit roots, and not /")
        # Listing is part of an allow list: a root nobody granted is not
        # listable either, or the names of every case file would still be
        # readable through a denied directory.
        deny_listing = True
    else:
        _check_roots(denied, writable)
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
    try:
        abi = _call(libc, 444, 0, 0, 1)
    except ProcessBoundaryError as failure:
        # A kernel without Landlock is not a policy mistake, and the caller
        # has to be able to refuse on it instead of continuing unconfined.
        if getattr(failure, "errno", None) in (38, 95):  # ENOSYS, EOPNOTSUPP
            raise LandlockUnavailable(
                "landlock is unavailable on this kernel, errno=" + str(failure.errno)) from None
        raise
    # ABI 1 covers the essential rights. Later ABI additions are declared
    # when available, so a newer runtime cannot silently permit those writes.
    read, handled = _rights(abi, deny_listing)
    rules = Ruleset(handled)
    rules_fd = _call(libc, 444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    def allow(path, rights):
        # An entry can be removed between the listing that found it and this
        # call: the deny-list walk runs over directories other attempts and
        # episodes write. A path that is gone needs no rule; a path that
        # appears after the walk has none, which is a denial, so either way
        # this stays closed rather than open.
        try:
            fd = os.open(str(path), os.O_PATH | os.O_CLOEXEC)
        except (FileNotFoundError, NotADirectoryError):
            return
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
        # Only a deny list walks. Every ancestor of a private path is walked
        # and never granted, so with ``deny_listing`` those ancestors (``/``,
        # ``/job``) cannot be listed either; a lookup by a known name still
        # works, and that is the fail-closed direction.
        try:
            path = path.resolve()
        except OSError:
            return
        if path in seen or any(path == private or path.is_relative_to(private) for private in denied):
            return
        seen.add(path)
        try:
            is_ancestor = any(private.is_relative_to(path) for private in denied)
            if is_ancestor and not path.is_dir():
                raise ProcessBoundaryError("private path has a non-directory ancestor")
            children = list(path.iterdir()) if is_ancestor else None
        except (FileNotFoundError, NotADirectoryError):
            return
        if children is not None:
            for child in children:
                allow_public(child)
        else:
            allow(path, read)
    try:
        device_rw = read | (1 << 1) | ((1 << 14) if abi >= 3 else 0)
        if allow_mode:
            for root in list(allowed) + runtime_read_roots():
                allow(root, read)
            for value in TIGHTENED_DEVICES_RW:
                allow(Path(value), device_rw)
            for value in TIGHTENED_DEVICES_RO:
                allow(Path(value), read)
        else:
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
                allow(device, device_rw)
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


def tighten_argv(allow_read_roots, writable_roots, *, python=None):
    """A command line that runs its argument inside a narrower domain.

    The caller appends its own command, and names only what that command may
    read and where it may write. Everything else is denied, listing included,
    and this runtime's own files and two devices are added here so the child
    can start at all. Nothing that needs a capability or an ownership -- an
    identity, a network namespace, a prepared or owned directory, proc writes
    -- is reachable through this door, and naming a worker policy key beside
    an allow list is refused rather than ignored.

    The interpreter is this runtime's own by default, because a caller that
    chose one would be choosing which code the trusted launcher is. A caller
    may pass one, and it must be an absolute path.

    The child's domain is the intersection of this one with whatever the
    caller already has, so this can only tighten.

    **Read the result by whether the command came up, not by its exit code.**
    Once the rules are installed this process *becomes* the command, so after
    that the code belongs to the command: a child that exits 126 of its own
    accord is indistinguishable from a refusal. ``EXIT_NO_LANDLOCK`` and
    ``EXIT_REFUSED`` are for the message a caller writes down, and the only
    sound reading of a non-zero code is that the command did not run -- a
    container's own seccomp answering EPERM, or more than sixteen nested
    domains, refuse with ``EXIT_REFUSED`` and no Landlock at all refuses with
    ``EXIT_NO_LANDLOCK``.
    """
    python = sys.executable if python is None else python
    if not isinstance(python, str) or not python.startswith("/") or "\0" in python:
        raise ProcessBoundaryError("tightening requires an absolute trusted interpreter")
    allowed, writable = _paths(allow_read_roots), _paths(writable_roots)
    if not writable or Path("/") in allowed or Path("/") in writable:
        raise ProcessBoundaryError("an allow list requires explicit roots, and not /")
    policy = {"allow_read_roots": [str(path) for path in allowed],
              "writable_roots": [str(path) for path in writable]}
    return [python, "-I", "-S", str(Path(__file__).resolve()),
            json.dumps(policy, separators=(",", ":"), allow_nan=False)]


def main():
    try:
        policy = json.loads(sys.argv[1])
        argv = sys.argv[2:]
        if not argv:
            raise ProcessBoundaryError("worker command is required")
        apply_boundary(policy)
        os.execvpe(argv[0], argv, os.environ)
    except LandlockUnavailable as error:
        print("Process boundary refused execution: " + str(error), file=sys.stderr)
        return EXIT_NO_LANDLOCK
    except Exception as error:
        print("Process boundary refused execution: " + str(error), file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
