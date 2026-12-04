"""Tests for Primitive 1: multivac-rsi layer diff + objective brief facts."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import agent_cli, gate_ops, round_diff
from multivac_rsi.layer_link import AgentProfile, LayerAction, LayerError, LayerLink
from multivac_rsi.loop_operations.layer import LayerCoordinator, declare


def _write_trajectory(run_dir: Path, attempts: list[tuple[str, float]]) -> None:
    lines = []
    for aid, score in attempts:
        lines.append(
            json.dumps(
                {
                    "event": "submit",
                    "ok": True,
                    "attempt_id": aid,
                    "aggregate": score,
                    "ts": "2026-12-03T00:00:00Z",
                }
            )
        )
    (run_dir / "monitor_trajectory.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_snapshot(run_dir: Path, attempt_id: str, files: dict[str, bytes | str]) -> Path:
    snap = run_dir / "heval" / "frozen_candidates" / attempt_id
    snap.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = snap / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    return snap


def test_round_diff_resolves_round_numbers_and_attempt_ids_and_scrubs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_trajectory(run, [("att-1", 0.5), ("att-2", 0.8)])
    _make_snapshot(
        run,
        "att-1",
        {
            "solve.py": "def f():\n    return 1\n",
            "old.txt": "remove me\n",
            "same.txt": "unchanged\n",
        },
    )
    _make_snapshot(
        run,
        "att-2",
        {
            "solve.py": "def f():\n    key = sk-abcdefghijklmnopqrstuvwx\n    return 2\n",
            "new.txt": "added line\n",
            "same.txt": "unchanged\n",
        },
    )

    res = round_diff.diff_rounds(run, 1, "R02")
    assert res["round_a"] == 1 and res["round_b"] == 2
    assert res["attempt_a"] == "att-1" and res["attempt_b"] == "att-2"
    stat = res["diff_stat"]
    assert stat["files_changed"] == 3
    assert stat["files_added"] == 1
    assert stat["files_removed"] == 1
    assert stat["files_modified"] == 1
    assert stat["insertions"] == 3
    assert stat["deletions"] == 2
    assert [f["path"] for f in stat["files"]] == ["new.txt", "old.txt", "solve.py"]
    assert "sk-abcdefghijklmnopqrstuvwx" not in res["diff"]
    assert "return 2" in res["diff"]
    assert res["truncated"] is False

    # Case-insensitive r1 + explicit attempt_id + stat_only
    stat_only = round_diff.diff_rounds(run, "r1", "att-2", stat_only=True)
    assert "diff" not in stat_only and "truncated" not in stat_only
    assert stat_only["diff_stat"] == stat

    # Truncation clamps max_chars to [256, 131072]
    big_a = "\n".join(f"line_a_{i}" for i in range(200)) + "\n"
    big_b = "\n".join(f"line_b_{i}" for i in range(200)) + "\n"
    _make_snapshot(run, "att-1", {"big.txt": big_a})
    _make_snapshot(run, "att-2", {"big.txt": big_b})
    clipped = round_diff.diff_rounds(run, "1", "2", max_chars=50)
    assert clipped["truncated"] is True
    assert len(clipped["diff"]) == 256


def test_round_diff_binary_cap_and_file_list_cap(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_trajectory(run, [("a1", 0.1), ("a2", 0.2)])
    snap_a = {
        "a_nul.bin": b"\x00\x01\x02",
        "huge.dat": b"x" * 262_145,
        "same.bin": b"\x00\xff",
    }
    snap_b = {
        "a_nul.bin": b"\x00\x01\x03",
        "huge.dat": b"y" * 262_145,
        "same.bin": b"\x00\xff",
    }
    for i in range(205):
        snap_a[f"many/f{i:03d}.txt"] = "a\n"
        snap_b[f"many/f{i:03d}.txt"] = "b\n"
    _make_snapshot(run, "a1", snap_a)
    snap_b_dir = _make_snapshot(run, "a2", snap_b)
    # Ensure distinct mtime_ns even on coarse-tick tmpfs so unhashed large binary detects modification.
    st_huge = (snap_b_dir / "huge.dat").lstat()
    os.utime(snap_b_dir / "huge.dat", ns=(st_huge.st_atime_ns, st_huge.st_mtime_ns + 1_000_000_000))

    res = round_diff.diff_rounds(run, 1, 2)
    stat = res["diff_stat"]
    assert stat["files_changed"] == 207
    assert len(stat["files"]) == 200
    assert stat["insertions"] == 205
    assert stat["deletions"] == 205
    by_path = {entry["path"]: entry for entry in stat["files"]}
    assert by_path["huge.dat"] == {
        "path": "huge.dat",
        "status": "modified",
        "insertions": 0,
        "deletions": 0,
        "binary": True,
        "hashed": False,
    }
    assert by_path["a_nul.bin"]["hashed"] is True
    assert "a_nul.bin" in by_path and by_path["a_nul.bin"]["binary"] is True
    assert "Binary files a/a_nul.bin and b/a_nul.bin differ" in res["diff"]


def test_round_diff_rejects_traversal_and_symlinks(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_trajectory(run, [("a1", 0.1), ("a2", 0.2)])
    s1 = _make_snapshot(run, "a1", {"ok.txt": "one\n"})
    s2 = _make_snapshot(run, "a2", {"ok.txt": "two\n"})

    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
    # Symlink inside snapshot dir must never be followed/read.
    (s2 / "leak.txt").symlink_to(secret)
    res = round_diff.diff_rounds(run, "a1", "a2")
    assert "TOP_SECRET_OUTSIDE" not in res["diff"]
    assert [f["path"] for f in res["diff_stat"]["files"]] == ["ok.txt"]

    # Traversal and invalid refs must raise ValueError.
    for bad in ("../secret", "a/b", "", ".hidden", "0", "R00", True):
        with pytest.raises(ValueError):
            round_diff.diff_rounds(run, bad, "a2")

    # Symlinked snapshot directory must raise PermissionError.
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (run / "heval" / "frozen_candidates" / "sym-att").symlink_to(outside_dir)
    with pytest.raises(PermissionError):
        round_diff.diff_rounds(run, "a1", "sym-att")
    # Remove symlink inside frozen_candidates, symlink frozen_candidates itself.
    (run / "heval" / "frozen_candidates" / "sym-att").unlink()
    s1_bak = tmp_path / "fc_bak"
    (run / "heval" / "frozen_candidates").rename(s1_bak)
    (run / "heval" / "frozen_candidates").symlink_to(s1_bak)
    with pytest.raises(PermissionError):
        round_diff.diff_rounds(run, "a1", "a2")


def test_recent_round_diff_stat_graceful_fallback(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    assert round_diff.recent_round_diff_stat(run, []) is None
    assert round_diff.recent_round_diff_stat(run, [{"round": 1, "attempt_id": "a1"}]) is None
    assert round_diff.recent_round_diff_stat(
        run,
        [{"round": 1, "attempt_id": "a1"}, {"round": 2, "attempt_id": "a2"}],
    ) is None
    _make_snapshot(run, "a1", {"x.py": "a = 1\n"})
    _make_snapshot(run, "a2", {"x.py": "a = 2\nb = 3\n"})
    recent = round_diff.recent_round_diff_stat(
        run,
        [{"round": 1, "attempt_id": "a1"}, {"round": 2, "attempt_id": "a2"}],
    )
    assert recent is not None
    assert recent["round_a"] == 1 and recent["round_b"] == 2
    assert recent["diff_stat"]["files_changed"] == 1
    assert recent["diff_stat"]["insertions"] == 2 and recent["diff_stat"]["deletions"] == 1


def _make_coordinator(tmp_path: Path, *, index: int, child_run: Path, lower_is_layer: bool):
    host_dir = tmp_path / f"L{index}"
    (host_dir / "run" / "control").mkdir(parents=True)
    ws = host_dir / "workspace"
    ws.mkdir(parents=True)
    h0 = tmp_path / f"h{index}"
    (h0 / "skills").mkdir(parents=True, exist_ok=True)
    (h0 / "AGENTS.md").write_text("# agents\n", encoding="utf-8")
    host = SimpleNamespace(
        run_dir=host_dir / "run",
        workspace=ws,
        trajectory_journal=lambda: SimpleNamespace(append=lambda *a, **k: None),
        evaluation_session=lambda: None,
    )
    child = SimpleNamespace(id="child-1", run_dir=child_run, state="running")
    service = SimpleNamespace(
        start=lambda **k: "child-1",
        get=lambda cid: child,
        control=lambda cid: SimpleNamespace(call=lambda *a, **k: {}),
        public=lambda c: {"child_id": c.id, "state": c.state},
        close=lambda: None,
    )
    rows = [{"activation": {"plugin": "schedule"}} for _ in range(index)]
    structure = declare(rows)
    coord = LayerCoordinator(
        host,
        structure=structure,
        index=index,
        service=service,
        lower_harness=h0,
        workspace=ws,
        profile=AgentProfile(host, "dsh", h0),
        link=None,
    )
    coord.versions.add(h0, round_=0, kind="initial", note="initial", author="platform")
    assert coord.lower_is_layer is lower_is_layer
    return coord


def test_layer_action_diff_l1_and_l2_descent_and_errors(tmp_path):
    assert "diff" in gate_ops.LAYER_UPPER

    l0_run = tmp_path / "l1_run" / "children" / "l0" / "run"
    l0_run.mkdir(parents=True)
    _write_trajectory(l0_run, [("a1", 0.2), ("a2", 0.6)])
    _make_snapshot(l0_run, "a1", {"main.py": "x = 1\n"})
    _make_snapshot(l0_run, "a2", {"main.py": "x = 2\n"})

    l1_coord = _make_coordinator(tmp_path, index=1, child_run=l0_run, lower_is_layer=False)
    l1_action = LayerAction(l1_coord)
    assert "diff" in l1_action.describe()["operations"]
    res1 = l1_action.call("diff", {"round_a": 1, "round_b": 2})
    assert res1["diff_stat"]["files_changed"] == 1

    # L2 calls diff without --layer: automatically descends children/*/run to L0!
    l1_run = tmp_path / "l1_run"
    l2_coord = _make_coordinator(tmp_path, index=2, child_run=l1_run, lower_is_layer=True)
    l2_action = LayerAction(l2_coord)
    res2 = l2_action.call("diff", {"round_a": "R01", "round_b": "R02", "stat": True})
    assert res2["attempt_a"] == "a1" and res2["attempt_b"] == "a2"
    assert "diff" not in res2

    # Error mappings
    with pytest.raises(LayerError) as exc_invalid:
        l1_action.call("diff", {"round_a": "../bad", "round_b": "a2"})
    assert exc_invalid.value.code == "invalid"

    with pytest.raises(LayerError) as exc_missing:
        l1_action.call("diff", {"round_a": "1", "round_b": "99"})
    assert exc_missing.value.code == "not_found"

    (l0_run / "heval" / "frozen_candidates" / "sym").symlink_to(tmp_path)
    with pytest.raises(LayerError) as exc_policy:
        l1_action.call("diff", {"round_a": "1", "round_b": "sym"})
    assert exc_policy.value.code == "policy"


def test_agent_cli_layer_diff_forwards_gate_payload(monkeypatch, capsys):
    sent: list[dict] = []

    def fake_call_gate(_endpoint, req, **_kwargs):
        sent.append(req)
        return {"ok": True, "result": {"diff_stat": {"files_changed": 1}}}

    monkeypatch.setattr(agent_cli, "call_gate", fake_call_gate)
    monkeypatch.setattr(agent_cli, "gate_endpoint_from_env", lambda: "/tmp/fake.sock")

    rc = agent_cli.main(["layer", "diff", "1", "R02", "--layer", "0", "--stat", "--max-chars", "512"])
    assert rc == 0
    assert sent == [
        {
            "op": "layer.diff",
            "layer": 0,
            "round_a": "1",
            "round_b": "R02",
            "stat": True,
            "max_chars": 512,
        }
    ]
    out = json.loads(capsys.readouterr().out)
    assert out == {"diff_stat": {"files_changed": 1}}


def test_coordinator_brief_emits_objective_facts_without_stagnation_policy(tmp_path):
    l0_run = tmp_path / "l0_run"
    l0_run.mkdir()
    _write_trajectory(l0_run, [("a1", 0.5), ("a2", 0.5)])
    _make_snapshot(l0_run, "a1", {"algo.py": "v = 1\n"})
    _make_snapshot(l0_run, "a2", {"algo.py": "v = 2\nw = 3\n"})

    coord = _make_coordinator(tmp_path, index=1, child_run=l0_run, lower_is_layer=False)
    coord.rounds = [{"round": 1, "attempt_id": "a1", "score": 0.5}, {"round": 2, "attempt_id": "a2", "score": 0.5}]
    coord.lower_since_best = {"rounds_since_best": 4}
    act = {"id": "a001", "round": 2, "kind": "round", "workdir": "layer/a001/lower_harness"}
    brief = coord._brief(act, [])

    assert "Objective state: rounds_since_last_selection_change=4." in brief
    assert "Recent round diff (R1 -> R2): 1 file(s) changed (+2/-1 lines)." in brief
    assert "multivac-rsi layer status|history|trajectory|trace|files|read|diff" in brief

    # Ensure no stagnation policy words/advice leak into those lines.
    fact_lines = [
        line for line in brief.splitlines()
        if line.startswith("Objective state:") or line.startswith("Recent round diff")
    ]
    assert len(fact_lines) == 2
    joined = " ".join(fact_lines).lower()
    for forbidden in ("stagnat", "plateau", "threshold", "recommend", "should "):
        assert forbidden not in joined

    # Bool rounds_since_best must not emit Objective state.
    coord.lower_since_best = {"rounds_since_best": True}
    brief_bool = coord._brief(act, [])
    assert "Objective state:" not in brief_bool


def test_round_diff_never_opens_or_hashes_large_binary_and_caps_scan_files(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    _write_trajectory(run, [("a1", 0.1), ("a2", 0.2)])
    s1 = _make_snapshot(
        run,
        "a1",
        {
            "weights.safetensors": b"\x00" * (round_diff.MAX_TEXT_BYTES + 1024),
            "same.safetensors": b"\x01" * (round_diff.MAX_TEXT_BYTES + 1024),
            "small.py": "x = 1\n",
        },
    )
    s2 = _make_snapshot(
        run,
        "a2",
        {
            "weights.safetensors": b"\x02" * (round_diff.MAX_TEXT_BYTES + 2048),
            "same.safetensors": b"\x01" * (round_diff.MAX_TEXT_BYTES + 1024),
            "small.py": "x = 2\n",
        },
    )
    # Match (size, mtime_ns) on same.safetensors so it is treated as unchanged with zero reads.
    st_same = (s1 / "same.safetensors").lstat()
    os.utime(s2 / "same.safetensors", ns=(st_same.st_atime_ns, st_same.st_mtime_ns))

    orig_open = Path.open
    orig_read_bytes = Path.read_bytes

    def guarded_open(self, *args, **kwargs):
        if self.name.endswith(".safetensors"):
            raise AssertionError(f"large binary must never be opened: {self}")
        return orig_open(self, *args, **kwargs)

    def guarded_read_bytes(self):
        if self.name.endswith(".safetensors"):
            raise AssertionError(f"large binary must never be read: {self}")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)

    res = round_diff.diff_rounds(run, 1, 2)
    stat = res["diff_stat"]
    assert stat["files_changed"] == 2
    by_path = {entry["path"]: entry for entry in stat["files"]}
    assert by_path["weights.safetensors"] == {
        "path": "weights.safetensors",
        "status": "modified",
        "insertions": 0,
        "deletions": 0,
        "binary": True,
        "hashed": False,
    }
    assert by_path["small.py"]["hashed"] is True
    assert "same.safetensors" not in by_path

    # MAX_SCAN_FILES cap stops cleanly and records scan_truncated=True.
    monkeypatch.setattr(round_diff, "MAX_SCAN_FILES", 5)
    _write_trajectory(run, [("b1", 0.1), ("b2", 0.2)])
    _make_snapshot(run, "b1", {f"f{i:02d}.txt": "a\n" for i in range(7)})
    _make_snapshot(run, "b2", {f"f{i:02d}.txt": "b\n" for i in range(7)})
    capped = round_diff.diff_rounds(run, "b1", "b2", stat_only=True)
    assert capped["diff_stat"]["scan_truncated"] is True
    assert capped["diff_stat"]["files_changed"] == 5


def test_layer_diff_and_base_run_dir_reject_symlinked_children(tmp_path):
    outside_run = tmp_path / "outside_run"
    _make_snapshot(outside_run, "a1", {"main.py": "x = 1\n"})
    _make_snapshot(outside_run, "a2", {"main.py": "x = 2\n"})
    _write_trajectory(outside_run, [("a1", 0.2), ("a2", 0.6)])

    # Case 1: symlinked children/*/run
    l1_run = tmp_path / "l1_run_sym_child_run"
    child_dir = l1_run / "children" / "l0"
    child_dir.mkdir(parents=True)
    (child_dir / "run").symlink_to(outside_run)

    l2_coord = _make_coordinator(tmp_path / "c1", index=2, child_run=l1_run, lower_is_layer=True)
    assert l2_coord._base_run_dir() is None
    with pytest.raises(LayerError) as exc1:
        LayerAction(l2_coord).call("diff", {"round_a": 1, "round_b": 2})
    assert exc1.value.code == "policy"

    # Case 2: symlinked children/ directory
    l1_run2 = tmp_path / "l1_run_sym_children"
    l1_run2.mkdir()
    real_children = tmp_path / "real_children"
    (real_children / "l0").mkdir(parents=True)
    (real_children / "l0" / "run").mkdir()
    (l1_run2 / "children").symlink_to(real_children)

    l2_coord2 = _make_coordinator(tmp_path / "c2", index=2, child_run=l1_run2, lower_is_layer=True)
    assert l2_coord2._base_run_dir() is None
    with pytest.raises(LayerError) as exc2:
        LayerAction(l2_coord2).call("diff", {"round_a": 1, "round_b": 2})
    assert exc2.value.code == "policy"

    # Case 3: symlinked children/<id> directory
    l1_run3 = tmp_path / "l1_run_sym_child"
    (l1_run3 / "children").mkdir(parents=True)
    real_child = tmp_path / "real_child"
    (real_child / "run").mkdir(parents=True)
    (l1_run3 / "children" / "l0").symlink_to(real_child)

    l2_coord3 = _make_coordinator(tmp_path / "c3", index=2, child_run=l1_run3, lower_is_layer=True)
    assert l2_coord3._base_run_dir() is None
    with pytest.raises(LayerError) as exc3:
        LayerAction(l2_coord3).call("diff", {"round_a": 1, "round_b": 2})
    assert exc3.value.code == "policy"
