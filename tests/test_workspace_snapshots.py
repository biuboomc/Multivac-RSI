"""Tests for Primitive 3: multivac-rsi workspace snapshot|list|checkout|delete."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from multivac_rsi import agent_cli, workspace_snapshots


def _populate_protected(ws: Path) -> dict[Path, bytes]:
    protected_files = {
        ws / ".rsi" / "start.json": b'{"session":"s1"}\n',
        ws / ".home" / ".bashrc": b"export HOME_OK=1\n",
        ws / "eval" / "task.json": b'{"task":"sealed"}\n',
        ws / "adapters" / "adapter.py": b"# adapter\n",
        ws / "layer" / "history.json": b'{"activations":[]}\n',
        ws / "harness" / "AGENTS.md": b"# harness\n",
        ws / "mount_space" / "mount.txt": b"mounted\n",
        ws / "observations" / "index.json": b"{}\n",
    }
    for path, content in protected_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return protected_files


def test_snapshot_list_checkout_delete_preserves_protected_and_modes(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    protected = _populate_protected(ws)

    (ws / "main.py").write_text("v = 1\n", encoding="utf-8")
    (ws / "run.sh").write_text("#!/bin/sh\necho 1\n", encoding="utf-8")
    (ws / "run.sh").chmod(0o755)
    (ws / "sub" / "ro.txt").parent.mkdir(parents=True)
    (ws / "sub" / "ro.txt").write_text("readonly v1\n", encoding="utf-8")
    (ws / "sub" / "ro.txt").chmod(0o444)

    created = workspace_snapshots.create_snapshot(ws, "snap-1", note="baseline")
    assert created["name"] == "snap-1"
    assert created["files"] == 3
    assert (ws / ".rsi" / "snapshots" / "snap-1" / "main.py").read_text() == "v = 1\n"
    for pdir in workspace_snapshots.PROTECTED_TOP_LEVEL:
        assert not (ws / ".rsi" / "snapshots" / "snap-1" / pdir).exists()

    listed = workspace_snapshots.list_snapshots(ws)
    assert listed["count"] == 1
    assert listed["snapshots"][0]["name"] == "snap-1"
    assert listed["snapshots"][0]["note"] == "baseline"

    # Mutate workspace + protected dirs, add extra files, make files read-only.
    (ws / "main.py").write_text("v = 2\n", encoding="utf-8")
    (ws / "main.py").chmod(0o444)
    (ws / "extra" / "temp.py").parent.mkdir()
    (ws / "extra" / "temp.py").write_text("junk\n", encoding="utf-8")
    (ws / "run.sh").unlink()

    # Without --force, overwriting existing snapshot fails.
    with pytest.raises(FileExistsError):
        workspace_snapshots.create_snapshot(ws, "snap-1")

    checked = workspace_snapshots.checkout_snapshot(ws, "snap-1")
    assert checked["checked_out"] == "snap-1"
    assert checked["restored_files"] == 3
    assert checked["removed_files"] == 1
    assert (ws / "main.py").read_text(encoding="utf-8") == "v = 1\n"
    assert (ws / "run.sh").read_text(encoding="utf-8") == "#!/bin/sh\necho 1\n"
    assert ((ws / "run.sh").stat().st_mode & 0o777) == 0o755
    assert ((ws / "sub" / "ro.txt").stat().st_mode & 0o777) == 0o444
    assert not (ws / "extra").exists()

    # Protected files byte-identical before & after checkout.
    for path, expected in protected.items():
        assert path.read_bytes() == expected

    # Force overwrite of snapshot containing 0o444 files, then delete.
    forced = workspace_snapshots.create_snapshot(ws, "snap-1", force=True, note="updated")
    assert forced["note"] == "updated"
    deleted = workspace_snapshots.delete_snapshot(ws, "snap-1")
    assert deleted == {"deleted": "snap-1"}
    assert workspace_snapshots.list_snapshots(ws)["count"] == 0
    with pytest.raises(FileNotFoundError):
        workspace_snapshots.checkout_snapshot(ws, "snap-1")


def test_snapshot_name_validation_and_symlinks(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")

    for bad in ("", ".", "..", ".meta", ".tmp-x", "a/b", "a\\b", "a..b", "-bad", "a\x00b", "x" * 65):
        with pytest.raises(ValueError):
            workspace_snapshots.validate_snapshot_name(bad)
        with pytest.raises(ValueError):
            workspace_snapshots.create_snapshot(ws, bad)

    # Symlink in mutable workspace is skipped during snapshot and untouched on checkout.
    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE", encoding="utf-8")
    (ws / "link.txt").symlink_to(outside)
    res = workspace_snapshots.create_snapshot(ws, "s1")
    assert res["files"] == 1
    assert res["skipped_symlinks"] == 1
    assert not (ws / ".rsi" / "snapshots" / "s1" / "link.txt").exists()

    workspace_snapshots.checkout_snapshot(ws, "s1")
    assert (ws / "link.txt").is_symlink() and outside.read_text() == "OUTSIDE"

    # Symlink planted inside snapshot tree is refused on checkout.
    (ws / ".rsi" / "snapshots" / "s1" / "evil").symlink_to(outside)
    with pytest.raises(PermissionError):
        workspace_snapshots.checkout_snapshot(ws, "s1")
    (ws / ".rsi" / "snapshots" / "s1" / "evil").unlink()

    # Symlinked workspace root is refused.
    ws_link = tmp_path / "ws_link"
    ws_link.symlink_to(ws)
    with pytest.raises(PermissionError):
        workspace_snapshots.list_snapshots(ws_link)

    # Symlinked .rsi/snapshots is refused.
    snaps = ws / ".rsi" / "snapshots"
    snaps_bak = tmp_path / "snaps_bak"
    snaps.rename(snaps_bak)
    snaps.symlink_to(snaps_bak)
    with pytest.raises(PermissionError):
        workspace_snapshots.list_snapshots(ws)


def test_snapshot_caps_enforced(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "a.txt").write_text("12345", encoding="utf-8")
    (ws / "b.txt").write_text("67890", encoding="utf-8")

    with pytest.raises(ValueError, match="max_files"):
        workspace_snapshots.create_snapshot(ws, "too-many-files", max_files=1)

    with pytest.raises(ValueError, match="max_snapshot_bytes"):
        workspace_snapshots.create_snapshot(ws, "too-big", max_snapshot_bytes=9)

    workspace_snapshots.create_snapshot(ws, "s1", max_snapshots=2, max_total_bytes=20)
    workspace_snapshots.create_snapshot(ws, "s2", max_snapshots=2, max_total_bytes=20)

    # Replacing s2 with --force works even at cap=2 and total=20.
    workspace_snapshots.create_snapshot(ws, "s2", force=True, max_snapshots=2, max_total_bytes=20)

    with pytest.raises(ValueError, match="max_snapshots"):
        workspace_snapshots.create_snapshot(ws, "s3", max_snapshots=2, max_total_bytes=100)

    with pytest.raises(ValueError, match="max_total_bytes"):
        workspace_snapshots.create_snapshot(ws, "s3", max_snapshots=5, max_total_bytes=25)


def test_agent_cli_workspace_commands_use_rsi_workdir_and_json_errors(tmp_path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "code.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("RSI_WORKDIR", str(ws))

    assert agent_cli.main(["workspace", "snapshot", "init", "-m", "v1"]) == 0
    snap_out = json.loads(capsys.readouterr().out)
    assert snap_out["name"] == "init" and snap_out["note"] == "v1"

    assert agent_cli.main(["workspace", "list"]) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out["count"] == 1

    # Duplicate without --force returns non-zero and prints JSON error on stderr.
    assert agent_cli.main(["workspace", "snapshot", "init"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "FileExistsError" in captured.err

    (ws / "code.py").write_text("x = 99\n", encoding="utf-8")
    assert agent_cli.main(["workspace", "checkout", "init"]) == 0
    assert json.loads(capsys.readouterr().out)["checked_out"] == "init"
    assert (ws / "code.py").read_text(encoding="utf-8") == "x = 1\n"

    assert agent_cli.main(["workspace", "delete", "init"]) == 0
    assert json.loads(capsys.readouterr().out) == {"deleted": "init"}


def test_checkout_handles_readonly_mutable_subdirs_and_force_rollback(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    ws.mkdir()
    protected = _populate_protected(ws)
    (ws / ".rsi" / "ro_protected").mkdir(parents=True)
    (ws / ".rsi" / "ro_protected").chmod(0o555)

    (ws / "ro_dir" / "keep.txt").parent.mkdir(parents=True)
    (ws / "ro_dir" / "keep.txt").write_text("v1\n", encoding="utf-8")
    workspace_snapshots.create_snapshot(ws, "s1")

    # Mutate file, add extra file inside 0o555 subdir, and create an empty 0o555 subdir to prune.
    (ws / "ro_dir" / "keep.txt").write_text("v2\n", encoding="utf-8")
    (ws / "ro_dir" / "extra.txt").write_text("extra\n", encoding="utf-8")
    (ws / "ro_dir").chmod(0o555)
    (ws / "ro_empty").mkdir()
    (ws / "ro_empty").chmod(0o555)

    try:
        checked = workspace_snapshots.checkout_snapshot(ws, "s1")
        assert checked["restored_files"] == 1
        assert checked["removed_files"] == 1
        assert (ws / "ro_dir" / "keep.txt").read_text(encoding="utf-8") == "v1\n"
        assert not (ws / "ro_dir" / "extra.txt").exists()
        assert not (ws / "ro_empty").exists()
        # Protected 0o555 dir untouched.
        assert ((ws / ".rsi" / "ro_protected").stat().st_mode & 0o777) == 0o555
        for path, expected in protected.items():
            assert path.read_bytes() == expected

        # Verify failed --force replace restores old snapshot instead of dropping it.
        orig_replace = workspace_snapshots.os.replace

        def fail_second_replace(src, dst):
            if ".tmp-" in str(src) and ".tmp-old-" not in str(src) and Path(dst).name == "s1":
                raise OSError("injected replace failure")
            return orig_replace(src, dst)

        monkeypatch.setattr(workspace_snapshots.os, "replace", fail_second_replace)
        (ws / "ro_dir" / "keep.txt").write_text("v3\n", encoding="utf-8")
        with pytest.raises(OSError, match="injected replace failure"):
            workspace_snapshots.create_snapshot(ws, "s1", force=True)
        assert (ws / ".rsi" / "snapshots" / "s1" / "ro_dir" / "keep.txt").read_text(encoding="utf-8") == "v1\n"
        assert not any(p.name.startswith(".tmp-") for p in (ws / ".rsi" / "snapshots").iterdir())
    finally:
        if (ws / ".rsi" / "ro_protected").exists():
            (ws / ".rsi" / "ro_protected").chmod(0o755)
        if (ws / "ro_dir").exists():
            (ws / "ro_dir").chmod(0o755)
        if (ws / "ro_empty").exists():
            (ws / "ro_empty").chmod(0o755)


def test_checkout_replaces_0555_nonempty_dir_with_file_and_deletes_0555_snapshot(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "dir").write_text("file-v1\n", encoding="utf-8")
    workspace_snapshots.create_snapshot(ws, "file-snap")

    # Replace file `dir` with a nested 0o555 directory containing a 0o444 file (and a second variant with a symlink).
    (ws / "dir").unlink()
    inner = ws / "dir" / "inner"
    inner.mkdir(parents=True)
    ro_file = inner / "file.txt"
    ro_file.write_text("locked\n", encoding="utf-8")
    ro_file.chmod(0o444)
    inner.chmod(0o555)
    (ws / "dir").chmod(0o555)

    # Also prepare a snapshot that itself contains 0o555 subdirs for delete_snapshot coverage.
    ro_snap_dir = ws / ".rsi" / "snapshots" / "ro-snap" / "locked" / "nested"
    ro_snap_dir.mkdir(parents=True)
    snap_ro_file = ro_snap_dir / "item.txt"
    snap_ro_file.write_text("snap\n", encoding="utf-8")
    snap_ro_file.chmod(0o444)
    ro_snap_dir.chmod(0o555)
    ro_snap_dir.parent.chmod(0o555)

    try:
        checked = workspace_snapshots.checkout_snapshot(ws, "file-snap")
        assert checked["restored_files"] == 1
        assert (ws / "dir").is_file()
        assert (ws / "dir").read_text(encoding="utf-8") == "file-v1\n"

        # Now hit _rmtree_safe(dst) directly during checkout when a 0o555 dir still holds a skipped symlink.
        (ws / "dir").unlink()
        inner2 = ws / "dir" / "inner"
        inner2.mkdir(parents=True)
        outside = tmp_path / "outside.txt"
        outside.write_text("keep-me\n", encoding="utf-8")
        (inner2 / "link").symlink_to(outside)
        ro_file2 = inner2 / "file.txt"
        ro_file2.write_text("locked2\n", encoding="utf-8")
        ro_file2.chmod(0o444)
        inner2.chmod(0o555)
        (ws / "dir").chmod(0o555)

        workspace_snapshots.checkout_snapshot(ws, "file-snap")
        assert (ws / "dir").is_file()
        assert (ws / "dir").read_text(encoding="utf-8") == "file-v1\n"
        assert outside.read_text(encoding="utf-8") == "keep-me\n"

        deleted = workspace_snapshots.delete_snapshot(ws, "ro-snap")
        assert deleted == {"deleted": "ro-snap"}
        assert not (ws / ".rsi" / "snapshots" / "ro-snap").exists()
    finally:
        for root, dirs, files in os.walk(ws, topdown=True, followlinks=False):
            root_p = Path(root)
            if not root_p.is_symlink():
                try:
                    os.chmod(root_p, 0o755)
                except OSError:
                    pass
            for name in files:
                fp = root_p / name
                if not fp.is_symlink():
                    try:
                        os.chmod(fp, 0o644)
                    except OSError:
                        pass


def test_protected_top_level_preserves_live_engine_runtime_roots(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    runtime_files = {
        ws / ".codex" / "sessions" / "rollout.jsonl": b'{"turn":1}\n',
        ws / ".xdg" / "config" / "opencode" / "opencode.json": b'{"provider":"newapi"}\n',
        ws / ".rsi-harness" / "state.json": b'{"engine":"codex"}\n',
        ws / ".rsi-last-message.txt": b"last assistant output\n",
    }
    for path, content in runtime_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    (ws / "algo.py").write_text("v = 1\n", encoding="utf-8")
    created = workspace_snapshots.create_snapshot(ws, "baseline")
    assert created["files"] == 1

    snap_root = ws / ".rsi" / "snapshots" / "baseline"
    for protected_name in (".codex", ".xdg", ".rsi-harness", ".rsi-last-message.txt"):
        assert protected_name in workspace_snapshots.PROTECTED_TOP_LEVEL
        assert not (snap_root / protected_name).exists()

    (ws / "algo.py").write_text("v = 2\n", encoding="utf-8")
    (ws / "extra.txt").write_text("remove me\n", encoding="utf-8")
    workspace_snapshots.checkout_snapshot(ws, "baseline")

    assert (ws / "algo.py").read_text(encoding="utf-8") == "v = 1\n"
    assert not (ws / "extra.txt").exists()
    for path, expected in runtime_files.items():
        assert path.read_bytes() == expected
