"""OS-level process identity primitives for controller ownership and liveness.

Keeps OS-specific kernel reads (Linux ``/proc`` and macOS ``sysctl``) behind a
single narrow adapter so :mod:`multivac_rsi.run_takeover` stays portable
without weakening its ownership invariants.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
import struct
import sys

# macOS (Darwin 64-bit) ABI constants from <sys/sysctl.h> and <sys/proc.h>.
_DARWIN_CTL_KERN = 1
_DARWIN_KERN_PROC = 14
_DARWIN_KERN_PROC_PID = 1
_DARWIN_KINFO_PROC_SIZE = 648
_DARWIN_P_STAT_OFFSET = 36
_DARWIN_P_PID_OFFSET = 40
_DARWIN_SZOMB = 5
_DARWIN_P_STAT_MAP = {
    1: "I",  # SIDL
    2: "R",  # SRUN
    3: "S",  # SSLEEP
    4: "T",  # SSTOP
    5: "Z",  # SZOMB
}

_DARWIN_LIBC = None


def _darwin_libc():
    global _DARWIN_LIBC
    if _DARWIN_LIBC is not None:
        return _DARWIN_LIBC
    path = ctypes.util.find_library("c") or "/usr/lib/libSystem.B.dylib"
    libc = ctypes.CDLL(path, use_errno=True)
    libc.sysctlbyname.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    libc.sysctlbyname.restype = ctypes.c_int
    libc.sysctl.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    libc.sysctl.restype = ctypes.c_int
    _DARWIN_LIBC = libc
    return libc


def _darwin_boot_id() -> str | None:
    try:
        libc = _darwin_libc()
        buf = ctypes.create_string_buffer(128)
        size = ctypes.c_size_t(len(buf))
        if libc.sysctlbyname(b"kern.bootsessionuuid", buf, ctypes.byref(size), None, 0) != 0:
            return None
        value = buf.value.decode("ascii", errors="strict").strip().lower()
        return value or None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _darwin_kinfo(pid: int) -> tuple[int, int, int] | None:
    """Return ``(tv_sec, tv_usec, p_stat)`` for ``pid`` on 64-bit Darwin, or None."""
    if sys.maxsize <= 2**32 or pid <= 0:
        return None
    try:
        libc = _darwin_libc()
        mib = (ctypes.c_int * 4)(_DARWIN_CTL_KERN, _DARWIN_KERN_PROC, _DARWIN_KERN_PROC_PID, pid)
        buf = ctypes.create_string_buffer(_DARWIN_KINFO_PROC_SIZE)
        size = ctypes.c_size_t(_DARWIN_KINFO_PROC_SIZE)
        if libc.sysctl(mib, 4, buf, ctypes.byref(size), None, 0) != 0:
            return None
        if size.value < _DARWIN_P_PID_OFFSET + 4:
            return None
        raw = buf.raw
        tv_sec, tv_usec = struct.unpack_from("<qi", raw, 0)
        p_stat = raw[_DARWIN_P_STAT_OFFSET]
        (p_pid,) = struct.unpack_from("<i", raw, _DARWIN_P_PID_OFFSET)
        if p_pid != pid:
            return None
        return tv_sec, tv_usec, p_stat
    except (OSError, ValueError, struct.error):
        return None


def boot_id(*, platform: str | None = None) -> str | None:
    """Per-boot random kernel UUID, or None where the platform does not expose one."""
    plat = sys.platform if platform is None else platform
    if plat.startswith("linux"):
        try:
            return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip() or None
        except OSError:
            return None
    if plat == "darwin":
        return _darwin_boot_id()
    return None


def pid_namespace(*, platform: str | None = None) -> str | None:
    """Identifier for the PID space this process observes.

    Linux returns ``pid:[<inode>]`` from ``/proc/self/ns/pid``. Darwin has no
    PID namespaces -- every host process within one ``kern.bootsessionuuid``
    shares a single host PID table -- so ``"darwin:host"`` names that space.
    """
    plat = sys.platform if platform is None else platform
    if plat.startswith("linux"):
        try:
            return os.readlink("/proc/self/ns/pid")
        except OSError:
            return None
    if plat == "darwin":
        return "darwin:host"
    return None


def process_start_ticks(pid: int | None = None, *, platform: str | None = None) -> str | None:
    """Immutable start-time identity for a live process, or None if dead/unreadable.

    Linux returns field 22 of ``/proc/<pid>/stat`` (kernel ticks since boot)
    and rejects zombie/dead states (``Z``, ``X``, ``x``). Darwin reads
    ``kp_proc.p_starttime`` via ``sysctl(KERN_PROC_PID)`` (readable across
    users without ``EPERM``) and rejects ``SZOMB``.
    """
    try:
        target = int(os.getpid() if pid is None else pid)
    except (TypeError, ValueError):
        return None
    if target <= 0:
        return None
    plat = sys.platform if platform is None else platform
    if plat.startswith("linux"):
        try:
            fields = (Path("/proc") / str(target) / "stat").read_text(
                encoding="utf-8").rsplit(")", 1)[1].split()
        except (OSError, IndexError, TypeError, ValueError):
            return None
        if fields[0] in {"Z", "X", "x"}:
            return None
        return fields[19]
    if plat == "darwin":
        info = _darwin_kinfo(target)
        if info is None:
            return None
        tv_sec, tv_usec, p_stat = info
        if p_stat == _DARWIN_SZOMB:
            return None
        return f"{tv_sec}.{tv_usec:06d}"
    return None


def process_condition(pid: int | None = None, *, platform: str | None = None) -> dict[str, object]:
    """Diagnostic kernel state for a process. Evidence only, never a verdict."""
    condition: dict[str, object] = {"state": None, "wchan": None}
    try:
        target = int(os.getpid() if pid is None else pid)
    except (TypeError, ValueError):
        return condition
    if target <= 0:
        return condition
    plat = sys.platform if platform is None else platform
    if plat.startswith("linux"):
        where = Path("/proc") / str(target)
        try:
            condition["state"] = where.joinpath("stat").read_text(
                encoding="utf-8").rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError, TypeError, ValueError):
            pass
        try:
            symbol = where.joinpath("wchan").read_text(encoding="utf-8").strip()
            condition["wchan"] = symbol or None
        except (OSError, TypeError, ValueError):
            pass
        return condition
    if plat == "darwin":
        info = _darwin_kinfo(target)
        if info is not None:
            condition["state"] = _DARWIN_P_STAT_MAP.get(info[2])
        return condition
    return condition


__all__ = ["boot_id", "pid_namespace", "process_condition", "process_start_ticks"]
