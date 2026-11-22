"""Where a unix socket may live: one rule, and the Host sockets held to it.

AF_UNIX paths are bounded and the bind failure names only the socket, so a run
whose directory is a little longer than today's convention fails before its
first turn with nothing pointing at the cause. child_runs protected its own
control socket this way from the start; these tests hold the rule itself, and
the Agent gate, to the same thing.
"""
import os
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import unix_socket


def test_the_limit_leaves_room_under_the_kernels_bound():
    """108 is the kernel's; the rule stops short so a caller may still append."""
    assert unix_socket.LIMIT == 100
    assert unix_socket.fits("x" * 100) and not unix_socket.fits("x" * 101)


def test_a_folder_under_a_long_tmpdir_falls_back_to_a_short_one(tmp_path, monkeypatch):
    """TMPDIR is tried first because that is where the caller asked for files."""
    long_tmp = tmp_path / ("d" * 90)
    long_tmp.mkdir()
    # tempfile caches the directory it resolved, so the env var is not the
    # lever here; the attribute is what mkdtemp actually reads.
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    folder = unix_socket.private_folder("rsit-", "control.sock")
    try:
        assert unix_socket.fits(folder / "control.sock")
        assert not str(folder).startswith(str(long_tmp))
        assert oct(folder.stat().st_mode)[-3:] == "700"
    finally:
        folder.rmdir()


def test_a_folder_under_a_short_tmpdir_stays_there(monkeypatch):
    """The fallback is for the case that does not fit, and only for it.

    The base is made short on purpose rather than taken from ``tmp_path``: a
    pytest basetemp on this host is itself long enough that a socket under it
    exceeds the limit, which is how the suite found this in the first place.
    """
    base = Path(tempfile.mkdtemp(prefix="rsishort-", dir="/tmp"))
    try:
        assert unix_socket.fits(base / "rsit-xxxxxxxx" / "control.sock")
        monkeypatch.setattr(tempfile, "tempdir", str(base))
        folder = unix_socket.private_folder("rsit-", "control.sock")
        try:
            assert str(folder).startswith(str(base))
        finally:
            folder.rmdir()
    finally:
        base.rmdir()


def test_nothing_short_enough_raises_the_callers_own_error(tmp_path, monkeypatch):
    """A caller names the error so its own callers keep catching what they caught."""
    class _Mine(Exception):
        pass

    long_tmp = tmp_path / ("d" * 90)
    long_tmp.mkdir()
    # tempfile caches the directory it resolved, so the env var is not the
    # lever here; the attribute is what mkdtemp actually reads.
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    monkeypatch.setattr(unix_socket, "short_dirs", lambda: [])
    with pytest.raises(_Mine, match="no directory can hold control.sock"):
        unix_socket.private_folder("rsit-", "control.sock", error=_Mine)


def test_a_candidate_that_refuses_does_not_end_the_search(tmp_path, monkeypatch):
    """/tmp is a small tmpfs on some hosts and runs out of inodes, not bytes."""
    long_tmp = tmp_path / ("d" * 90)
    long_tmp.mkdir()
    # tempfile caches the directory it resolved, so the env var is not the
    # lever here; the attribute is what mkdtemp actually reads.
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    monkeypatch.setattr(unix_socket, "short_dirs", lambda: ["/nonexistent-refuses", "/tmp"])
    folder = unix_socket.private_folder("rsit-", "control.sock")
    try:
        assert str(folder).startswith("/tmp")
    finally:
        folder.rmdir()


def test_the_error_names_every_directory_that_refused(tmp_path, monkeypatch):
    long_tmp = tmp_path / ("d" * 90)
    long_tmp.mkdir()
    # tempfile caches the directory it resolved, so the env var is not the
    # lever here; the attribute is what mkdtemp actually reads.
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    monkeypatch.setattr(unix_socket, "short_dirs", lambda: ["/nonexistent-a", "/nonexistent-b"])
    with pytest.raises(OSError) as raised:
        unix_socket.private_folder("rsit-", "control.sock")
    assert "/nonexistent-a" in str(raised.value) and "/nonexistent-b" in str(raised.value)


def test_child_runs_still_raises_its_own_error_type(tmp_path, monkeypatch):
    """The move kept the name and the error the callers there already expect."""
    from multivac_rsi import child_runs
    long_tmp = tmp_path / ("d" * 90)
    long_tmp.mkdir()
    # tempfile caches the directory it resolved, so the env var is not the
    # lever here; the attribute is what mkdtemp actually reads.
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    monkeypatch.setattr(unix_socket, "short_dirs", lambda: [])
    with pytest.raises(child_runs.ChildRunError):
        child_runs._socket_folder()


def _host(run_dir):
    """A Host whose run directory is exactly the one under test."""
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.host import Host
    from conftest import make_task
    return Host.create(make_task(strict=False, train_gpu=0),
                       LocalProcessBackend(run_dir / "units"), run_dir)


def _journalled(run_dir, event):
    """The recorded fields of ``event``, read from whichever journal holds it.

    Read off disk rather than by replacing the journal's method: the Host hands
    out its journal through a call, so a replaced attribute need not be the one
    the gate uses.
    """
    import json
    found = []
    for line in sorted(run_dir.rglob("*.jsonl")):
        for raw in line.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if row.get("event") == event:
                found.append(row)
    return found


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no AF_UNIX")
def test_the_gate_opens_although_the_run_directory_is_too_long_for_its_socket(tmp_path):
    """The failure this prevents: OSError AF_UNIX path too long at bind().

    With this site's runs root the default gate socket is 93 bytes, so a run id
    about fifteen characters longer than today's convention is enough. Before
    this the run ended at gate start and the error named only the socket.
    """
    run_dir = tmp_path / ("r" * 90)
    run_dir.mkdir()
    assert not unix_socket.fits(run_dir / "agent.gate.sock")
    host = _host(run_dir)
    try:
        path = host.start_agent_gate()
        assert unix_socket.fits(path)
        assert path.exists() and path != run_dir / "agent.gate.sock"
        rows = _journalled(run_dir, "agent_gate_socket_relocated")
        assert rows, "the socket moved and nothing in the run says where"
        assert rows[0]["limit"] == unix_socket.LIMIT
        assert rows[0]["declared_bytes"] > unix_socket.LIMIT
        assert rows[0]["socket"] == str(path)
    finally:
        host.close()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no AF_UNIX")
def test_a_short_run_directory_keeps_the_socket_where_it_always_was(tmp_path):
    """Every path that fits today is unchanged, so no run and no reader moves."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    host = _host(run_dir)
    try:
        path = host.start_agent_gate()
        assert path == run_dir / "agent.gate.sock"
        assert not _journalled(run_dir, "agent_gate_socket_relocated")
    finally:
        host.close()


def test_an_explicit_socket_path_is_the_callers_decision(tmp_path, monkeypatch):
    """A caller that names a path gets it, long or short: only the default is guarded."""
    from multivac_rsi import host as host_module
    moved = []
    monkeypatch.setattr(unix_socket, "private_folder",
                        lambda *a, **k: moved.append(a) or tmp_path)
    run_dir = tmp_path / "run2"
    run_dir.mkdir()
    host = _host(run_dir)
    try:
        asked = tmp_path / ("s" * 90) / "mine.sock"
        host.start_agent_gate(sock_path=asked, unix_socket=False, listen_tcp="")
    except Exception:
        pass
    finally:
        host.close()
    assert not moved, "an explicitly named socket path was rewritten"
