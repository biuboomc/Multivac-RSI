"""Batch 89 Workstream 3 tests: multi-layer recursive resume, deep fork, and Runs UI lineage."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from multivac_rsi.child_runs import (
    ChildControlClient,
    ChildControlServer,
    ChildLimits,
    ChildRunError,
    ChildRunService,
    FORK_LINEAGE_REL,
    FORK_LINEAGE_SCHEMA,
    _socket_folder,
    find_unfinished_child,
    fork_child_chain,
    fork_layer_chain,
    locate_attempt_in_tree,
)
from multivac_rsi.layer_link import AgentProfile, LayerAction, LayerLink
from multivac_rsi.loop_operations.layer import LayerCoordinator, declare
from multivac_rsi.run_facts import chart, read_facts, read_fork_lineage, read_resume_count
from multivac_rsi.runs_web import PAGE, card, describe, render_lineage_badges_html


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Map relative POSIX paths of regular files under ``root`` to SHA-256 hex digests."""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class _DummyJournal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def append(self, event: str, **kwargs) -> None:
        self.events.append((event, dict(kwargs)))


class _DummyLedger:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def record(self, kind, **kwargs) -> None:
        self.rows.append({"kind": str(kind), **kwargs})


class _DummyGateway:
    def __init__(self) -> None:
        self.parent_ssh = False

    def monitor_snapshot(self) -> list[dict]:
        return []


class _DummyBudget:
    class _Rem:
        gpu_s = 1000.0
        llm_tokens = 1000000
        wall_s = 3600.0

    class _Spec:
        max_concurrent_weight_sets = None

    spec = _Spec()

    def remaining(self):
        return self._Rem()

    def charge_child(self, *args, **kwargs) -> None:
        pass


class _DummyHost:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._journal = _DummyJournal()
        self.ledger = _DummyLedger()
        self.gateway = _DummyGateway()
        self.budget = _DummyBudget()
        self.layer_link = None
        self.shared_driver = None

    def trajectory_journal(self) -> _DummyJournal:
        return self._journal


class _FakePopen:
    def __init__(self, cmd, **kwargs) -> None:
        self.cmd = list(cmd)
        self.kwargs = dict(kwargs)
        self.pid = 424242
        self._rc = None

    def poll(self):
        return self._rc


class _FakeFeeds:
    class _Feed:
        def last(self):
            return None

        def last_place(self):
            return None

        def events(self):
            return []

    def feed(self, _place):
        return self._Feed()


class TestFindUnfinishedChild(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_child(self, parent: Path, child_id: str, *, config: bool = True,
                    monitor: dict | None = None, promotion: dict | None = None,
                    started_at: float | None = None) -> Path:
        wrapper = parent / "children" / child_id
        run_dir = wrapper / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        if config:
            _write_json(run_dir / "control" / "run_config.json", {
                "run_dir": str(run_dir),
                "child_control": {
                    "child_id": child_id,
                    "purpose": "layer",
                    "socket": "/tmp/fake.sock",
                    "parent_pid": 99999,
                    "ssh": False,
                },
                "agent": {"harness": "codex"},
            })
        if monitor is not None:
            _write_json(run_dir / "control" / "monitor_result.json", monitor)
        if promotion is not None:
            _write_json(run_dir / "control" / "self_iteration" / "promotion.json", promotion)
        if started_at is not None:
            _write_json(wrapper / "child.json", {
                "child_id": child_id,
                "purpose": "layer",
                "state": "running",
                "started_at": started_at,
            })
        return run_dir

    def test_1_2_and_3_layer_stacks(self) -> None:
        # 1-layer: no children
        l0_only = self.root / "run-1layer"
        l0_only.mkdir()
        self.assertIsNone(find_unfinished_child(l0_only))

        # 2-layer: L1 -> L0
        l1_top = self.root / "run-2layer"
        l0_child = self._make_child(l1_top, "l001-aaa111", started_at=100.0)
        found = find_unfinished_child(l1_top)
        self.assertIsNotNone(found)
        self.assertEqual(found["child_id"], "l001-aaa111")
        self.assertEqual(found["run_dir"], l0_child)
        self.assertIsNone(find_unfinished_child(l0_child))

        # 3-layer: L2 -> L1 -> L0
        l2_top = self.root / "run-3layer"
        l1_mid = self._make_child(l2_top, "l001-bbb222", started_at=200.0)
        l0_leaf = self._make_child(l1_mid, "l001-ccc333", started_at=201.0)
        found_l1 = find_unfinished_child(l2_top)
        self.assertIsNotNone(found_l1)
        self.assertEqual(found_l1["child_id"], "l001-bbb222")
        found_l0 = find_unfinished_child(found_l1["run_dir"])
        self.assertIsNotNone(found_l0)
        self.assertEqual(found_l0["child_id"], "l001-ccc333")
        self.assertEqual(found_l0["run_dir"], l0_leaf)
        self.assertIsNone(find_unfinished_child(l0_leaf))

    def test_skips_terminal_monitor_and_promotion_keeps_interrupted(self) -> None:
        parent = self.root / "run-terminal"
        self._make_child(parent, "l001-done01", monitor={"ok": True, "stop": "selected"}, started_at=10.0)
        self._make_child(parent, "l002-done02", promotion={"promoted": True, "status": "completed"}, started_at=20.0)
        self._make_child(parent, "l003-done03", monitor={"ok": False, "stop": "budget"}, started_at=30.0)
        self.assertIsNone(find_unfinished_child(parent))

        # Interrupted by signal (not terminal completed) -> detected!
        interrupted_run = self._make_child(
            parent, "l004-intr04", monitor={"ok": False, "stop": "controller_signal"}, started_at=40.0
        )
        found = find_unfinished_child(parent)
        self.assertIsNotNone(found)
        self.assertEqual(found["child_id"], "l004-intr04")
        self.assertEqual(found["run_dir"], interrupted_run)

    def test_symlink_rejection(self) -> None:
        outside = self.root / "outside"
        outside_run = outside / "run"
        _write_json(outside_run / "control" / "run_config.json", {"run_dir": str(outside_run)})

        # 1) symlinked children/ directory
        p1 = self.root / "sym-children"
        p1.mkdir()
        ext_children = self.root / "ext-children"
        self._make_child(ext_children.parent, "l001-ext111")
        (p1 / "children").symlink_to(ext_children.parent / "children")
        self.assertIsNone(find_unfinished_child(p1))

        # 2) symlinked child_id dir
        p2 = self.root / "sym-child-id"
        (p2 / "children").mkdir(parents=True)
        (p2 / "children" / "l001-sym222").symlink_to(outside)
        self.assertIsNone(find_unfinished_child(p2))

        # 3) symlinked run/ dir
        p3 = self.root / "sym-run"
        (p3 / "children" / "l001-sym333").mkdir(parents=True)
        (p3 / "children" / "l001-sym333" / "run").symlink_to(outside_run)
        self.assertIsNone(find_unfinished_child(p3))

        # 4) symlinked run_config.json
        p4 = self.root / "sym-cfg"
        ctrl = p4 / "children" / "l001-sym444" / "run" / "control"
        ctrl.mkdir(parents=True)
        (ctrl / "run_config.json").symlink_to(outside_run / "control" / "run_config.json")
        self.assertIsNone(find_unfinished_child(p4))


class TestResumeChildAndControlRebind(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_resume_child_cli_flags_and_control_rebind(self) -> None:
        host = _DummyHost(self.root / "parent-run")
        child_id = "l001-abc123"
        child_wrapper = host.run_dir / "children" / child_id
        child_run = child_wrapper / "run"
        _write_json(child_run / "control" / "run_config.json", {
            "run_dir": str(child_run),
            "child_control": {
                "child_id": child_id,
                "purpose": "layer",
                "socket": "/tmp/old-dead-sock/control.sock",
                "parent_pid": 11111,
                "ssh": False,
            },
            "agent": {"harness": "claude"},
        })
        (child_wrapper / "controller.log").write_text("prior log line\n", encoding="utf-8")

        service = ChildRunService(
            host,
            source={"package": "demo"},
            limits=ChildLimits(ssh=True),
            poll_s=60.0,
            python="/usr/bin/python3",
        )
        spawned: list[_FakePopen] = []

        def fake_popen(cmd, **kwargs):
            proc = _FakePopen(cmd, **kwargs)
            spawned.append(proc)
            return proc

        try:
            with mock.patch("multivac_rsi.child_runs.subprocess.Popen", side_effect=fake_popen):
                res = service.resume_child(
                    child_id,
                    force_takeover=True,
                    extend_wall_hours=4.5,
                    extend_attempts=12,
                )
        finally:
            # Clean up socket folder created by resume_child and stop reaper.
            service._closed = True

        self.assertEqual(len(spawned), 1)
        expected_cmd = [
            "/usr/bin/python3",
            "-m",
            "multivac_rsi.run_config",
            "--resume-run",
            str(child_run),
            "--force-takeover",
            "--extend-wall-hours",
            "4.5",
            "--extend-attempts",
            "12",
        ]
        self.assertEqual(spawned[0].cmd, expected_cmd)
        self.assertEqual(res["command"], expected_cmd)
        self.assertEqual(res["child_id"], child_id)
        self.assertTrue(res["resumed"])
        self.assertEqual(res["parent_pid"], os.getpid())
        self.assertNotEqual(res["socket"], "/tmp/old-dead-sock/control.sock")

        # Verify no duplicate child dir was created.
        child_dirs = sorted(p.name for p in (host.run_dir / "children").iterdir())
        self.assertEqual(child_dirs, [child_id])

        # Verify run_config.json and resume_control.json carry the fresh control link.
        updated_cfg = json.loads((child_run / "control" / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(updated_cfg["child_control"]["socket"], res["socket"])
        self.assertEqual(updated_cfg["child_control"]["parent_pid"], os.getpid())
        self.assertEqual(updated_cfg["child_control"]["child_id"], child_id)
        self.assertTrue(updated_cfg["child_control"]["ssh"])
        self.assertEqual(updated_cfg["agent"]["harness"], "claude")

        # Verify prior controller.log was preserved (append mode).
        self.assertIn("prior log line", (child_wrapper / "controller.log").read_text(encoding="utf-8"))

        # Verify journal recorded child_run_resumed.
        self.assertTrue(any(ev == "child_run_resumed" and data["child_id"] == child_id
                            for ev, data in host._journal.events))

        shutil.rmtree(Path(res["socket"]).parent, ignore_errors=True)

    def test_resume_child_refuses_completed_and_invalid(self) -> None:
        host = _DummyHost(self.root / "parent-refuse")
        child_id = "l001-done99"
        child_run = host.run_dir / "children" / child_id / "run"
        _write_json(child_run / "control" / "run_config.json", {"run_dir": str(child_run)})
        _write_json(child_run / "control" / "monitor_result.json", {"ok": True, "stop": "selected"})

        service = ChildRunService(host, source={"package": "demo"}, poll_s=60.0)
        try:
            with self.assertRaises(ChildRunError) as ctx:
                service.resume_child(child_id)
            self.assertEqual(ctx.exception.code, "already_completed")

            with self.assertRaises(ChildRunError) as ctx2:
                service.resume_child("../escape")
            self.assertEqual(ctx2.exception.code, "invalid")

            with self.assertRaises(ChildRunError) as ctx3:
                service.resume_child(child_id, extend_wall_hours=-1.0)
            self.assertEqual(ctx3.exception.code, "invalid")

            with self.assertRaises(ChildRunError) as ctx4:
                service.resume_child(child_id, extend_attempts=0)
            self.assertEqual(ctx4.exception.code, "invalid")
        finally:
            service._closed = True

    def test_child_control_server_rebind_and_layer_link_reattach(self) -> None:
        host = _DummyHost(self.root / "child-live")
        profile = AgentProfile(host, "dsh", None)
        link = LayerLink(host, profile, index=0)
        host.layer_link = link
        link.open_boundary(round_=1)

        folder1 = _socket_folder()
        folder2 = _socket_folder()
        sock1 = str(folder1 / "control.sock")
        sock2 = str(folder2 / "control.sock")
        ctrl1 = {"child_id": "l001-live01", "purpose": "layer", "socket": sock1,
                 "parent_pid": os.getpid(), "ssh": False}
        ctrl2 = {"child_id": "l001-live01", "purpose": "layer", "socket": sock2,
                 "parent_pid": os.getpid(), "ssh": False}
        server = ChildControlServer(host, ctrl1, workdir="/workspace", poll_s=60.0).start()
        try:
            tok_old = "a" * 32
            c1 = ChildControlClient(sock1, token=tok_old)
            claimed = c1.call("layer_claim", token=tok_old, holder="L1-old")
            self.assertTrue(claimed["claimed"])

            # Rebind to fresh socket 2 (simulating parent resume re-attachment).
            server.rebind(ctrl2)
            self.assertIsNone(link.owner)
            self.assertIsNone(link.driver)

            tok_new = "b" * 32
            c2 = ChildControlClient(sock2, token=tok_new)
            reclaimed = c2.call("layer_claim", token=tok_new, holder="L1-resumed")
            self.assertTrue(reclaimed["claimed"])
            self.assertEqual(reclaimed["driver"], "L1-resumed")
            st = c2.call("status")
            self.assertEqual(st["child_id"], "l001-live01")
            self.assertEqual(st["layer"]["driver"]["holder"], "L1-resumed")
        finally:
            server.close()
            shutil.rmtree(folder1, ignore_errors=True)
            shutil.rmtree(folder2, ignore_errors=True)


class TestLayerCoordinatorRecursiveResume(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_resumed_upper_layer_resumes_unfinished_child_instead_of_spawning_duplicate(self) -> None:
        host = _DummyHost(self.root / "l1-run")
        child_id = "l001-exist1"
        child_run = host.run_dir / "children" / child_id / "run"
        _write_json(child_run / "control" / "run_config.json", {"run_dir": str(child_run)})

        lower_harness = self.root / "lower_harness"
        lower_harness.mkdir()
        (lower_harness / "AGENTS.md").write_text("base harness\n", encoding="utf-8")

        workspace = self.root / "ws"
        workspace.mkdir()

        # Pre-populate layer history & initial harness version as on a resumed upper layer.
        _write_json(host.run_dir / "control" / "layer" / "history.json", {
            "index": 1,
            "rounds": [{"round": 1, "score": 0.42}],
            "activations": [{"id": "act-1", "round": 1}],
            "handled_round": 1,
        })

        structure = declare([{"activation": {"plugin": "schedule", "options": {"every": 1}}}])
        profile = AgentProfile(host, "codex", None)
        upper_link = LayerLink(host, profile, index=1)
        upper_link.owner = {"token": "x" * 32, "holder": "L2-old", "child_id": "l001-up"}
        upper_link.driver = dict(upper_link.owner)

        class _FakeChildObj:
            def __init__(self, cid: str) -> None:
                self.id = cid
                self.state = "running"
                self.adopted = False
                self.harness_sha256 = "abc"
                self.started_at = 1.0
                self.ended_at = None
                self.result = {}

            def record(self) -> dict:
                return {"child_id": self.id, "state": self.state}

        class _SpyService:
            def __init__(self) -> None:
                self.start_calls: list[dict] = []
                self.resume_calls: list[dict] = []
                self._child: _FakeChildObj | None = None

            def start(self, **kwargs) -> str:
                self.start_calls.append(kwargs)
                self._child = _FakeChildObj("l002-dup")
                return "l002-dup"

            def resume_child(self, cid: str, **kwargs) -> dict:
                self.resume_calls.append({"child_id": cid, **kwargs})
                self._child = _FakeChildObj(cid)
                return {"child_id": cid, "socket": "/tmp/fresh.sock", "resumed": True}

            def get(self, cid: str):
                assert self._child is not None and self._child.id == cid
                return self._child

            def public(self, child) -> dict:
                return {"child_id": child.id, "state": child.state}

            def control(self, _cid: str):
                raise ChildRunError("not connected in unit test", "not_running")

            def close(self) -> None:
                pass

        spy = _SpyService()
        coord = LayerCoordinator(
            host,
            structure=structure,
            index=1,
            service=spy,
            lower_harness=lower_harness,
            workspace=workspace,
            profile=profile,
            link=upper_link,
            poll_s=60.0,
        )
        # Seed v000 so coordinator sees existing versions on resume.
        coord.versions.add(lower_harness, round_=0, kind="initial", note="initial", author="config")
        self.assertEqual(len(coord.versions.records()), 1)

        try:
            coord.start(force_takeover=True, extend_wall_hours=3.0, extend_attempts=7)
            self.assertEqual(coord.lower_id, child_id)
            self.assertTrue(coord.lower_resumed)
            self.assertEqual(len(spy.start_calls), 0)
            self.assertEqual(spy.resume_calls, [{
                "child_id": child_id,
                "force_takeover": True,
                "extend_wall_hours": 3.0,
                "extend_attempts": 7,
            }])
            # Prior history & single version preserved (no duplicate v001!).
            self.assertEqual(len(coord.versions.records()), 1)
            self.assertEqual(coord.handled_round, 1)
            self.assertEqual(len(coord.rounds), 1)
            # Upper link driver lease was reset on reattach.
            self.assertIsNone(upper_link.owner)
            self.assertIsNone(upper_link.driver)

            action = LayerAction(coord)
            status = action.call("status", {})
            self.assertTrue(status.get("lower_resumed"))
            self.assertEqual(status["lower"]["child_id"], child_id)
        finally:
            coord.close()

    def test_fresh_upper_layer_spawns_new_child_when_none_unfinished(self) -> None:
        host = _DummyHost(self.root / "l1-fresh")
        lower_harness = self.root / "lower_harness_fresh"
        lower_harness.mkdir()
        (lower_harness / "AGENTS.md").write_text("fresh harness\n", encoding="utf-8")
        workspace = self.root / "ws-fresh"
        workspace.mkdir()
        structure = declare([{"activation": {"plugin": "schedule", "options": {"every": 1}}}])
        profile = AgentProfile(host, "codex", None)

        class _Spy:
            def __init__(self) -> None:
                self.start_calls = []
                self.resume_calls = []

            def start(self, **kwargs) -> str:
                self.start_calls.append(kwargs)
                return "l001-fresh1"

            def resume_child(self, cid: str, **kwargs) -> dict:
                self.resume_calls.append(cid)
                return {"child_id": cid}

            def get(self, cid: str):
                raise ChildRunError("not needed", "policy")

            def close(self) -> None:
                pass

        spy = _Spy()
        coord = LayerCoordinator(
            host, structure=structure, index=1, service=spy,
            lower_harness=lower_harness, workspace=workspace,
            profile=profile, link=None, poll_s=60.0,
        )
        try:
            coord.start()
            self.assertEqual(coord.lower_id, "l001-fresh1")
            self.assertFalse(coord.lower_resumed)
            self.assertEqual(len(spy.start_calls), 1)
            self.assertEqual(len(spy.resume_calls), 0)
        finally:
            coord.close()


class TestLocateAttemptAndForkLayerChain(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_3layer_stack(self, name: str = "stack-src") -> tuple[Path, Path, Path]:
        l2 = self.root / name
        l1 = l2 / "children" / "l001-layer1" / "run"
        l0 = l1 / "children" / "l001-layer0" / "run"

        for idx, layer_dir in enumerate((l2, l1, l0)):
            _write_json(layer_dir / "control" / "run_config.json", {
                "run_dir": str(layer_dir),
                "agent": {"harness": "codex" if idx == 2 else "claude"},
                "notes_dir": str(layer_dir / "loop"),
            })
            (layer_dir / "ledger.jsonl").parent.mkdir(parents=True, exist_ok=True)
            (layer_dir / "ledger.jsonl").write_text(
                json.dumps({"kind": "note", "ref": f"budget.start.L{2 - idx}", "ts": 1000 + idx}) + "\n",
                encoding="utf-8",
            )
            _write_json(layer_dir / "loop" / "state.json", {"run_dir": str(layer_dir), "round": 2})
            (layer_dir / "agent_stage").mkdir(parents=True, exist_ok=True)
            (layer_dir / "agent_stage" / "brief.md").write_text(f"brief L{2 - idx}\n", encoding="utf-8")
            (layer_dir / "agent_process").mkdir(parents=True, exist_ok=True)
            (layer_dir / "agent_process" / "state.txt").write_text(f"proc L{2 - idx}\n", encoding="utf-8")

        # Upper layer control/layer history & child wrappers
        for upper, child_wrap, cid in ((l2, l1.parent, "l001-layer1"), (l1, l0.parent, "l001-layer0")):
            _write_json(upper / "control" / "layer" / "history.json", {"rounds": [{"round": 1, "score": 0.5}]})
            (child_wrap / "harness").mkdir(parents=True, exist_ok=True)
            (child_wrap / "harness" / "prompt.md").write_text(f"harness {cid}\n", encoding="utf-8")
            _write_json(child_wrap / "child.json", {
                "child_id": cid, "purpose": "layer", "state": "running", "pid": 55555,
                "run_dir": str(child_wrap / "run"),
            })
            _write_json(child_wrap / "overlay.json", [{"run_dir": str(child_wrap / "run")}])

        # Leaf broker state with attempts 1..3
        _write_json(l0 / "heval" / "broker_state.json", {
            "schema": "multivac_rsi.eval_broker_state.v2",
            "history": [
                {"attempt_id": "att-001", "kind": "candidate"},
                {"attempt_id": "att-002", "kind": "candidate"},
                {"attempt_id": "att-003", "kind": "candidate"},
            ],
            "scores": {"att-001": 0.5, "att-002": 0.7, "att-003": 0.65},
        })
        return l2, l1, l0

    def test_locate_attempt_in_tree_1_2_3_layers_and_symlink_safety(self) -> None:
        l2, l1, l0 = self._build_3layer_stack()
        self.assertEqual(locate_attempt_in_tree(l2, "att-002"), [l2, l1, l0])
        self.assertEqual(locate_attempt_in_tree(l1, "att-002"), [l1, l0])
        self.assertEqual(locate_attempt_in_tree(l0, "att-002"), [l0])
        self.assertEqual(locate_attempt_in_tree(l2, "att-999"), [])

        # Symlinked child run containing att-ext must be strictly ignored.
        ext = self.root / "external-run"
        _write_json(ext / "heval" / "broker_state.json", {
            "history": [{"attempt_id": "att-ext"}],
        })
        sym_wrap = l2 / "children" / "l009-escape"
        sym_wrap.mkdir(parents=True)
        (sym_wrap / "run").symlink_to(ext)
        self.assertEqual(locate_attempt_in_tree(l2, "att-ext"), [])

    def test_fork_layer_chain_3_layers_read_only_source_and_coherent_lineage(self) -> None:
        l2, l1, l0 = self._build_3layer_stack("src-3layer")
        # Plant a symlink inside agent_process pointing outside source_root; must be skipped!
        secret = self.root / "outside_secret.txt"
        secret.write_text("DO_NOT_COPY", encoding="utf-8")
        (l2 / "agent_process" / "escape_link.txt").symlink_to(secret)

        before_snapshot = _snapshot_tree(l2)
        target_root = self.root / "forked-3layer"
        leaf_calls: list[dict] = []

        def fake_leaf_fork(source_run_dir: Path, *, after_attempt: str, target_run_dir: Path, now_wall=None) -> dict:
            leaf_calls.append({
                "source_run_dir": Path(source_run_dir),
                "after_attempt": after_attempt,
                "target_run_dir": Path(target_run_dir),
                "now_wall": now_wall,
            })
            # Simulate WS2 create_forked_run creating target_run_dir cleanly.
            self.assertFalse(Path(target_run_dir).exists())
            _write_json(Path(target_run_dir) / "control" / "run_config.json", {"run_dir": str(target_run_dir)})
            _write_json(Path(target_run_dir) / "heval" / "broker_state.json", {
                "history": [{"attempt_id": "att-001"}, {"attempt_id": "att-002"}],
            })
            return {"ok": True, "trimmed_to": after_attempt}

        ts = 1730000123.5
        result = fork_layer_chain(
            l2,
            after_attempt="att-002",
            target_root=target_root,
            fork_leaf_fn=fake_leaf_fork,
            now_wall=ts,
        )
        # Alias points to the exact same function.
        self.assertIs(fork_child_chain, fork_layer_chain)

        # 1. source_root is byte-for-byte untouched!
        self.assertEqual(_snapshot_tree(l2), before_snapshot)

        # 2. Leaf delegate was called with exact L0 source & target paths.
        dst_l1 = target_root / "children" / "l001-layer1" / "run"
        dst_l0 = dst_l1 / "children" / "l001-layer0" / "run"
        self.assertEqual(len(leaf_calls), 1)
        self.assertEqual(leaf_calls[0]["source_run_dir"], l0)
        self.assertEqual(leaf_calls[0]["target_run_dir"], dst_l0)
        self.assertEqual(leaf_calls[0]["after_attempt"], "att-002")
        self.assertEqual(leaf_calls[0]["now_wall"], ts)

        # 3. Result structure
        self.assertEqual(result["depth"], 3)
        self.assertEqual(result["target_chain"], [str(target_root), str(dst_l1), str(dst_l0)])
        self.assertEqual(result["leaf_result"], {"ok": True, "trimmed_to": "att-002"})

        # 4. Path rewriting and snapshot copies at L2 and L1
        for dst_layer in (target_root, dst_l1):
            cfg = json.loads((dst_layer / "control" / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["run_dir"], str(dst_layer))
            self.assertEqual(cfg["notes_dir"], str(dst_layer / "loop"))
            self.assertNotIn("src-3layer", json.dumps(cfg))
            self.assertTrue((dst_layer / "ledger.jsonl").is_file())
            self.assertTrue((dst_layer / "agent_stage" / "brief.md").is_file())
            self.assertTrue((dst_layer / "agent_process" / "state.txt").is_file())
            loop_state = json.loads((dst_layer / "loop" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(loop_state["run_dir"], str(dst_layer))

        # Symlink inside agent_process was NOT copied.
        self.assertFalse((target_root / "agent_process" / "escape_link.txt").exists())

        # Child wrapper overlay/child.json rewritten & reset to interrupted for recursive resume!
        l1_meta = json.loads((dst_l1.parent / "child.json").read_text(encoding="utf-8"))
        self.assertEqual(l1_meta["run_dir"], str(dst_l1))
        self.assertEqual(l1_meta["state"], "interrupted")
        self.assertIsNone(l1_meta["pid"])

        # 5. Coherent fork_lineage.json at all 3 layers!
        for depth, dst_layer in enumerate((target_root, dst_l1, dst_l0)):
            lin = json.loads((dst_layer / FORK_LINEAGE_REL).read_text(encoding="utf-8"))
            self.assertEqual(lin["schema_version"], FORK_LINEAGE_SCHEMA)
            self.assertEqual(lin["forked_after_attempt"], "att-002")
            self.assertEqual(lin["forked_at_wall"], ts)
            self.assertEqual(lin["depth"], depth)
            self.assertEqual(lin["stack_depth"], 3)
            self.assertTrue(lin["parent_run_id"].startswith("src-3layer"))

        # 6. Forked tree is immediately discoverable by find_unfinished_child across layers!
        self.assertEqual(find_unfinished_child(target_root)["child_id"], "l001-layer1")
        self.assertEqual(find_unfinished_child(dst_l1)["child_id"], "l001-layer0")

        # 7. Refuses non-empty target_root, unknown attempt, and self-nesting.
        with self.assertRaises(ChildRunError) as ctx_exists:
            fork_layer_chain(l2, after_attempt="att-002", target_root=target_root, fork_leaf_fn=fake_leaf_fork)
        self.assertEqual(ctx_exists.exception.code, "exists")

        with self.assertRaises(ChildRunError) as ctx_missing:
            fork_layer_chain(l2, after_attempt="att-nope", target_root=self.root / "fresh-t", fork_leaf_fn=fake_leaf_fork)
        self.assertEqual(ctx_missing.exception.code, "not_found")

        with self.assertRaises(ChildRunError) as ctx_nested:
            fork_layer_chain(l2, after_attempt="att-002", target_root=l2 / "subfork", fork_leaf_fn=fake_leaf_fork)
        self.assertEqual(ctx_nested.exception.code, "invalid")

    def test_fork_layer_chain_1_layer_delegates_directly_to_leaf(self) -> None:
        src = self.root / "single-src"
        _write_json(src / "control" / "run_config.json", {"run_dir": str(src), "agent": {"harness": "dsh"}})
        _write_json(src / "heval" / "broker_state.json", {
            "history": [{"attempt_id": "att-001"}],
        })
        dst = self.root / "single-dst"
        seen = []

        def leaf_fn(source_run_dir: Path, *, after_attempt: str, target_run_dir: Path, now_wall=None) -> dict:
            seen.append((source_run_dir, after_attempt, target_run_dir, now_wall))
            _write_json(Path(target_run_dir) / "control" / "run_config.json", {"run_dir": str(target_run_dir)})
            return {"single": True}

        res = fork_layer_chain(src, after_attempt="att-001", target_root=dst, fork_leaf_fn=leaf_fn, now_wall=500.0)
        self.assertEqual(res["depth"], 1)
        self.assertEqual(seen, [(src, "att-001", dst, 500.0)])
        lin = json.loads((dst / FORK_LINEAGE_REL).read_text(encoding="utf-8"))
        self.assertEqual(lin["parent_run_id"], "single-src")
        self.assertEqual(lin["forked_after_attempt"], "att-001")
        self.assertEqual(lin["depth"], 0)


class TestRunsUILineageAndXSS(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_run(self, name: str, *, lineage: dict | None = None,
                  resume_rows: list[str] | None = None) -> Path:
        run = self.root / name
        _write_json(run / "control" / "run_config.json", {
            "package": "demo_task",
            "agent": {"harness": "codex", "driver": {"model": "test-model"}},
        })
        if lineage is not None:
            _write_json(run / "control" / "fork_lineage.json", lineage)
        if resume_rows is not None:
            p = run / "control" / "resume_history.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(resume_rows) + "\n", encoding="utf-8")
        return run

    def test_read_facts_chart_describe_and_card_lineage(self) -> None:
        run = self._make_run(
            "forked-run-01",
            lineage={
                "schema_version": FORK_LINEAGE_SCHEMA,
                "parent_run_id": "base-run-99",
                "parent_run_dir": "/secret/host/path/base-run-99",
                "forked_after_attempt": "att-004",
                "forked_at_wall": 1730001234.0,
                "depth": 0,
            },
            resume_rows=[
                json.dumps({"event": "run_resumed", "at": 1730002000.0}),
                json.dumps({"event": "lease_reclaimed", "at": 1730002010.0}),
                "{not valid json",
                json.dumps({"event": "run_resumed", "at": 1730003000.0}),
                json.dumps({"event": "run_resumed", "at": 1730004000.0}),
            ],
        )
        facts = read_facts(run)
        self.assertEqual(facts.resume_count, 3)
        self.assertEqual(facts.fork_lineage["parent_run_id"], "base-run-99")
        self.assertEqual(facts.fork_lineage["forked_after_attempt"], "att-004")
        self.assertEqual(facts.fork_lineage["forked_at_wall"], 1730001234.0)
        # Sensitive host path must NOT leak into descriptive RunFacts / describe / card!
        self.assertNotIn("parent_run_dir", facts.fork_lineage)

        desc = describe(facts, set())
        self.assertEqual(desc["resume_count"], 3)
        self.assertEqual(desc["fork_lineage"]["parent_run_id"], "base-run-99")
        self.assertNotIn("/secret/host/path", json.dumps(desc))

        c = card(facts, _FakeFeeds())
        self.assertEqual(c["resume_count"], 3)
        self.assertEqual(c["fork_lineage"]["forked_after_attempt"], "att-004")
        self.assertNotIn("/secret/host/path", json.dumps(c))

        ch = chart(run)
        self.assertEqual(ch.get("resume_count"), 3)
        self.assertEqual(ch.get("fork_lineage", {}).get("parent_run_id"), "base-run-99")

    def test_symlinked_lineage_and_resume_files_ignored(self) -> None:
        ext = self.root / "ext"
        ext.mkdir()
        ext_lin = _write_json(ext / "fork_lineage.json", {"parent_run_id": "evil", "forked_after_attempt": "att-1"})
        ext_res = ext / "resume_history.jsonl"
        ext_res.write_text(json.dumps({"event": "run_resumed"}) + "\n", encoding="utf-8")

        run = self._make_run("sym-ui")
        (run / "control" / "fork_lineage.json").symlink_to(ext_lin)
        (run / "control" / "resume_history.jsonl").symlink_to(ext_res)

        self.assertIsNone(read_fork_lineage(run))
        self.assertEqual(read_resume_count(run), 0)

    def test_html_and_js_xss_escaping_in_badges_and_cards(self) -> None:
        xss_parent = '<script>alert("p")</script>" onmouseover="evil()'
        xss_attempt = "'><img src=x onerror=alert(1)>"
        lineage = {
            "parent_run_id": xss_parent,
            "forked_after_attempt": xss_attempt,
            "forked_at_wall": 1730001234.0,
        }

        # 1) Python server-side badge renderer
        rendered = render_lineage_badges_html(lineage, 2)
        self.assertIn("forked from ", rendered)
        self.assertIn("resumed \u00d72", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img ", rendered)
        self.assertNotIn('" onmouseover="', rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", rendered)

        # 2) Served PAGE includes lineage badge renderer in cards and detail header
        self.assertIn("lineageBadgesHTML(card.fork_lineage, card.resume_count)", PAGE)
        self.assertIn("lineageBadgesHTML(f.fork_lineage, f.resume_count)", PAGE)
        self.assertIn(".pill.lineage", PAGE)
        self.assertIn(".pill.resumed", PAGE)

        # 3) Execute real ring_components.js in node to verify JS esc() + lineageBadgesHTML + DOM lineageBadges
        node = shutil.which("node")
        if node is not None:
            ring_js = Path(__file__).resolve().parents[1] / "src/multivac_rsi/monitoring/static/ring_components.js"
            script = f"""
            const fs = require("fs");
            const vm = require("vm");
            const ctx = {{ globalThis: null }};
            ctx.globalThis = ctx;
            vm.createContext(ctx);
            vm.runInContext(fs.readFileSync({json.dumps(str(ring_js))}, "utf8"), ctx);
            const ui = ctx.MultivacRsiUI;
            const out = ui.lineageBadgesHTML({json.dumps(lineage)}, 4);
            process.stdout.write(out);
            """
            proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
            js_html = proc.stdout
            self.assertIn("forked from ", js_html)
            self.assertIn("resumed \u00d74", js_html)
            self.assertNotIn("<script>", js_html)
            self.assertNotIn("<img ", js_html)
            self.assertNotIn('" onmouseover="', js_html)
            self.assertIn("&lt;script&gt;", js_html)
            self.assertIn("&lt;img src=x onerror=alert(1)&gt;", js_html)


    def test_runs_web_palette_compliance(self) -> None:
        import re
        eight = {"#1B2C56", "#243D6C", "#4D7298", "#93A8C7", "#B5D2EC", "#C89F32", "#F2C94C", "#F3EAD0"}
        hex_re = re.compile(r"#[0-9A-Fa-f]{3,8}\b")
        ring_js = (Path(__file__).resolve().parents[1] / "src/multivac_rsi/monitoring/static/ring_components.js").read_text(encoding="utf-8")
        for label, blob in (("PAGE", PAGE), ("ring_components.js", ring_js)):
            found = {m.upper() for m in hex_re.findall(blob) if len(m) in (4, 7, 9)}
            self.assertLessEqual(found, eight, f"unauthorized hex colour in {label}: {sorted(found - eight)}")



class TestB90bUpperLayerForkAuthorityAndFreshChildResume(unittest.TestCase):
    def test_fork_layer_chain_copies_upper_authority_task_heval_and_allows_fresh_fork_child_resume(self):
        from multivac_rsi.child_runs import fork_layer_chain
        from multivac_rsi.run_authority import RunAuthority, bind_run_authority
        from multivac_rsi.run_fork import create_forked_run, prepare_in_place_resume
        from multivac_rsi.spec import TaskSpec
        from multivac_rsi.budget import BudgetSpec, Ledger, LedgerKind

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_l2 = root / "src-l2"
            src_l1 = src_l2 / "children" / "l001-aa1111" / "run"
            src_l0 = src_l1 / "children" / "l001-bb2222" / "run"
            for layer_dir, run_id in ((src_l2, "run-l2"), (src_l1, "run-l1"), (src_l0, "run-l0")):
                tspec_dict = {"task_id": "t1", "run_id": run_id, "goal": "g", "budget": {"wall_s": 3600}}
                auth = RunAuthority({"task_spec": tspec_dict, "run_intent": None})
                bind_run_authority(layer_dir, auth, resume=False)
                (layer_dir / "control" / "task").mkdir(parents=True, exist_ok=True)
                (layer_dir / "control" / "task" / "proto.txt").write_text("ok", encoding="utf-8")
                for sub in ("agent_stage", "workspace"):
                    (layer_dir / sub / ".rsi").mkdir(parents=True, exist_ok=True)
                    for fn in ('run_intent.json', 'inventory.json', 'opening_brief.md'):
                        (layer_dir / sub / ".rsi" / fn).write_text("ok", encoding="utf-8")
                (layer_dir / "task_spec.json").write_text(
                    json.dumps(tspec_dict, indent=2) + "\n", encoding="utf-8"
                )
                (layer_dir / "control" / "run_config.json").write_text(
                    json.dumps({"run_dir": str(layer_dir), "agent": {"harness": "codex", "session_id": "s1"}}) + "\n",
                    encoding="utf-8",
                )
                led = Ledger(layer_dir / "ledger.jsonl")
                led.record(LedgerKind.NOTE, ref="budget.start", charged=False, data={"started_at_wall": 1000.0})
                (layer_dir / "heval").mkdir(parents=True, exist_ok=True)
                (layer_dir / "heval" / "broker_state.json").write_text(
                    json.dumps({"schema": "multivac_rsi.eval_broker_state.v2", "started_at_wall": 1000.0,
                                "saw_last_result": True, "history": [], "last_result": None, "scores": {},
                                "selected_attempt_id": None, "target_attempt_id": None, "references": {},
                                "reference_evaluations": {}, "candidate_evaluations": {},
                                "submission_outcomes": {}, "reference_failures": {},
                                "research_stopped": None, "retired_reference_attempts": []}) + "\n",
                    encoding="utf-8",
                )
            # Add completed attempt in leaf L0
            (src_l0 / "heval" / "frozen_candidates" / "att-001").mkdir(parents=True, exist_ok=True)
            (src_l0 / "heval" / "frozen_candidates" / "att-001" / "sol.py").write_text("x=1\n", encoding="utf-8")
            (src_l0 / "heval" / "broker_state.json").write_text(
                json.dumps({
                    "schema": "multivac_rsi.eval_broker_state.v2",
                    "started_at_wall": 1000.0,
                    "saw_last_result": True,
                    "history": [{"attempt_id": "att-001", "submitted_at": "2026-12-06T00:00:00Z",
                                 "candidate_sha256": "a" * 64, "result": {"primary_metric": "score", "aggregate": 5.0},
                                 "label": "v1", "rationale": None, "changed_surface": None,
                                 "answers": {}, "candidate_ref": None, "payload_path": None}],
                    "last_result": {"attempt_id": "att-001", "primary_metric": "score", "aggregate": 5.0},
                    "scores": {"att-001": 5.0},
                    "selected_attempt_id": "att-001",
                    "target_attempt_id": None,
                    "references": {},
                    "reference_evaluations": {},
                    "candidate_evaluations": {},
                    "submission_outcomes": {},
                    "reference_failures": {},
                    "research_stopped": None,
                    "retired_reference_attempts": [],
                }) + "\n",
                encoding="utf-8",
            )
            dst_l2 = root / "dst-l2"
            res = fork_layer_chain(
                src_l2,
                after_attempt="att-001",
                target_root=dst_l2,
                fork_leaf_fn=lambda s, after_attempt, target_run_dir, now_wall=None: create_forked_run(
                    s, after_attempt=after_attempt, target_run_dir=target_run_dir, now_wall=now_wall
                ),
                now_wall=5000.0,
            )
            dst_l1 = dst_l2 / "children" / "l001-aa1111" / "run"
            dst_l0 = dst_l1 / "children" / "l001-bb2222" / "run"
            # Verify upper layers have valid authority.json, control/task, heval, and budget.resume
            for d, run_id in ((dst_l2, "run-l2"), (dst_l1, "run-l1"), (dst_l0, "run-l0")):
                self.assertTrue((d / "control" / "authority.json").is_file())
                self.assertTrue((d / "control" / "task" / "proto.txt").is_file())
                tspec_dict = {"task_id": "t1", "run_id": run_id, "goal": "g", "budget": {"wall_s": 3600}}
                bind_run_authority(d, RunAuthority({"task_spec": tspec_dict, "run_intent": None}), resume=True)
            # Verify fresh forked child L1 and L0 pass prepare_in_place_resume WITHOUT force_takeover!
            plan_l1 = prepare_in_place_resume(dst_l1, force_takeover=False, check_only=True, now_wall=5010.0)
            self.assertEqual(plan_l1["mode"], "in_place_resume")
            plan_l0 = prepare_in_place_resume(dst_l0, force_takeover=False, check_only=True, now_wall=5010.0)
            self.assertEqual(plan_l0["latest_completed_attempt"], "att-001")
            from multivac_rsi.run_fork import rebind_control_host
            rebound = rebind_control_host(
                {
                    "agent": {
                        "worker": {"gate": {"advertise_host": "10.0.0.1"}},
                        "env": {
                            "HTTP_PROXY": "http://10.0.0.1:17890",
                            "NO_PROXY": "127.0.0.1,10.0.0.1,10.0.0.10",
                            "OTHER_ENDPOINT": "http://10.0.0.10:8080",
                        },
                    }
                },
                target_control_host="10.0.0.2",
            )
            self.assertEqual(rebound["agent"]["worker"]["gate"]["advertise_host"], "10.0.0.2")
            self.assertEqual(rebound["agent"]["env"]["HTTP_PROXY"], "http://10.0.0.2:17890")
            self.assertEqual(rebound["agent"]["env"]["NO_PROXY"], "127.0.0.1,10.0.0.2,10.0.0.10")
            self.assertEqual(rebound["agent"]["env"]["OTHER_ENDPOINT"], "http://10.0.0.10:8080")

if __name__ == "__main__":
    unittest.main()
