"""Storage limits for runs and reclaiming finished runs (dry run unless applied)."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import pytest
from multivac_rsi import artifacts, storage
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.artifacts import ArtifactStore, ObjectStore
from multivac_rsi.run_resume import RunResume
from multivac_rsi.task_actions import TaskActionError
from test_launch_example import ROOT, launcher, site

#: Above storage.MIN_PAYLOAD_BYTES, so these files count as payloads.
SIZE = 3 << 19


def _content(tag):
    return tag * SIZE


def _publish(store, tmp_path, tag):
    private = tmp_path / ("private-" + tag.decode())
    private.write_bytes(_content(tag))
    return store.adopt(private, hashlib.sha256(_content(tag)).hexdigest())


@pytest.fixture
def fixture(tmp_path):
    """A finished run linking store payloads: its selected candidate, another one, a copy and a unique file."""
    store = ObjectStore(tmp_path / "store")
    other, selected, copied = (_publish(store, tmp_path, tag) for tag in (b"a", b"b", b"c"))
    run = tmp_path / "runs/run-a"
    (run / "control").mkdir(parents=True)
    (run / "control/run_config.json").write_text("{}")
    (run / "artifacts/art-1").mkdir(parents=True)
    os.link(other, run / "artifacts/art-1/model.bin")
    frozen = run / "heval/frozen_candidates/att-1"
    frozen.mkdir(parents=True)
    os.link(selected, frozen / "model.bin")
    (run / "heval/broker_state.json").write_text(json.dumps({
        "selected_attempt_id": "att-1", "references": {},
        "history": [{"attempt_id": "att-1", "candidate_ref": {"frozen_path": str(frozen)}}]}))
    (run / "workspace").mkdir()
    (run / "workspace/copy.bin").write_bytes(_content(b"c"))
    (run / "workspace/unique.bin").write_bytes(_content(b"u"))
    (run / "ledger.jsonl").write_text("{}\n")
    old = time.time() - 7200
    for name in ("ledger.jsonl", "heval/broker_state.json"):
        os.utime(run / name, (old, old))
    return SimpleNamespace(store=tmp_path / "store", run=run, runs=tmp_path / "runs", frozen=frozen,
                           other=other, selected=selected, copied=copied)


def _inodes(root):
    return {path: (path.stat().st_ino, path.stat().st_nlink) for path in Path(root).rglob("*") if path.is_file()}


def _release(fixture, level, **kwargs):
    return storage.release(fixture.run, level, runs_root=fixture.runs, store=fixture.store,
                           active=lambda run: False, **kwargs)


# Limits ------------------------------------------------------------------------

def test_storage_limits_validate_and_default():
    assert storage.parse_storage({}) == {"min_free_bytes": 300 << 30, "warn_free_bytes": 500 << 30, "max_run_bytes": None}
    assert storage.parse_storage({"min_free_bytes": None, "warn_free_bytes": None})["min_free_bytes"] is None
    for bad in ({"min_free_bytes": -1}, {"min_free_bytes": 1.5}, {"warn_free_bytes": 1, "min_free_bytes": 2},
                {"max_local_bytes": 1}, []):
        with pytest.raises(ValueError):
            storage.parse_storage(bad)


class Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


def test_guard_refuses_submissions_below_the_floor_or_over_the_run_cap(tmp_path, monkeypatch):
    journal = Journal()
    free = {"bytes": 50}
    monkeypatch.setattr(storage, "free_bytes", lambda path: free["bytes"])
    (tmp_path / "data.bin").write_bytes(b"x" * 2048)
    guard = storage.StorageGuard(tmp_path, storage.parse_storage({"min_free_bytes": 100, "warn_free_bytes": 1000}),
                                 journal)
    with pytest.raises(TaskActionError, match="below this run's floor"):
        guard.check("train.submit")
    free["bytes"] = 500
    guard.check("train.submit")
    guard.check("infer.submit")
    assert [event for event, _ in journal.events] == ["storage_limit_reached", "storage_low"]
    capped = storage.StorageGuard(tmp_path, storage.parse_storage({"min_free_bytes": 0, "warn_free_bytes": 0,
                                                                   "max_run_bytes": 1024}), journal)
    with pytest.raises(TaskActionError, match="exceeds its configured cap"):
        capped.check("train.submit")
    assert journal.events[-1] == ("storage_limit_reached", {"op": "train.submit", "limit": "max_run_bytes",
                                                            "run_bytes": 2048})


def test_gate_checks_storage_before_research_submissions_only():
    calls = []

    class Training:
        def call(self, operation, request):
            calls.append(operation)
            return {"operation": operation}

    class Full:
        def check(self, op):
            raise TaskActionError("storage limit reached: test")

    gate = AgentGateHandler(None, training_action=Training())
    gate.set_storage_guard(Full())
    refused = gate.handle({"op": "train.submit", "path": "request.json"})
    assert refused == {"ok": False, "error": {"type": "TaskActionError", "message": "storage limit reached: test"}}
    assert gate.handle({"op": "train.status", "request_id": "one"})["ok"] is True
    assert calls == ["status"]


def test_host_forwards_its_storage_guard_to_the_gate(gpu_host):
    with pytest.raises(TypeError):
        gpu_host.bind_storage_guard(object())
    guard = storage.StorageGuard(gpu_host.run_dir, storage.parse_storage({}))
    gpu_host.bind_storage_guard(guard)
    gpu_host.start_agent_gate(unix_socket=False, listen_tcp="tcp://127.0.0.1:0", token="storage-test-token")
    try:
        assert gpu_host._agent_gate._handler._storage_guard is guard
    finally:
        gpu_host._agent_gate.stop()


# Release -----------------------------------------------------------------------

def test_dry_run_plans_without_changing_anything(fixture):
    before = _inodes(fixture.run)
    plan = _release(fixture, "payload")
    # Both in one pass: the link into the store, and the copy of bytes the
    # store already holds. The selected candidate is neither.
    assert plan["relinked"] == {"files": 0, "bytes": 0}
    assert plan["dropped"] == {"files": 2, "bytes": 2 * SIZE}
    assert plan["kept_selected"] == [str(fixture.frozen.resolve())]
    assert _inodes(fixture.run) == before and not (fixture.run / storage.RELEASE_FILE).exists()


def test_a_copy_of_a_stored_payload_needs_only_one_pass(fixture):
    copy = fixture.run / "workspace/copy.bin"
    _release(fixture, "payload", apply=True)
    assert not copy.exists(), "the store holds those bytes, so the copy goes now"
    assert fixture.copied.read_bytes() == _content(b"c"), "and the content is still in the store"
    again = _release(fixture, "payload", apply=True)
    assert again["relinked"]["files"] == 0 and again["dropped"]["files"] == 0


def test_the_selected_candidate_goes_too_when_only_trajectories_are_kept(fixture):
    plan = storage.release(fixture.run, "payload", runs_root=fixture.runs, store=fixture.store,
                           apply=True, active=lambda run: False, keep_selected=False)
    assert plan["kept_selected"] == [] and not (fixture.frozen / "model.bin").exists()
    assert (fixture.run / "ledger.jsonl").read_text() == "{}\n", "the evidence stays either way"


def test_a_layered_run_keeps_what_its_child_run_selected(fixture):
    frozen = fixture.run / "children/l001-abc/run/heval/frozen_candidates/att-9"
    frozen.mkdir(parents=True)
    os.link(fixture.copied, frozen / "model.bin")
    (frozen.parents[1] / "broker_state.json").write_text(json.dumps({
        "selected_attempt_id": "att-9", "references": {},
        "history": [{"attempt_id": "att-9", "candidate_ref": {"frozen_path": str(frozen)}}]}))
    # The run keeps its own selection and the one its child made.
    assert storage._protected(fixture.run) == [fixture.frozen, frozen]
    plan = _release(fixture, "payload")
    assert str(frozen.resolve()) in plan["kept_selected"]


def test_nothing_is_protected_when_nothing_was_selected(fixture):
    state = fixture.run / "heval/broker_state.json"
    raw = json.loads(state.read_text())
    raw["selected_attempt_id"] = None
    raw["references"] = {"pristine": {"attempt_id": None, "path": str(fixture.frozen)}}
    state.write_text(json.dumps(raw))
    os.utime(state, (time.time() - 7200,) * 2)
    assert storage._protected(fixture.run) == []


def test_a_small_file_left_linked_does_not_pin_a_checkpoint(fixture):
    """A release never drops a file under MIN_PAYLOAD_BYTES, so the config
    beside a checkpoint keeps its link; the checkpoint decides on its own."""
    entry = fixture.store / "objects" / ("d" * 64)
    (entry / "payload").mkdir(parents=True)
    (entry / "payload/model.bin").write_bytes(_content(b"m"))
    (entry / "payload/config.json").write_text("{}")
    (entry / "complete").write_text("")
    os.utime(entry / "complete", (time.time() - 2 * storage.DAY,) * 2)
    (fixture.run / "artifacts/art-2").mkdir(parents=True)
    os.link(entry / "payload/config.json", fixture.run / "artifacts/art-2/config.json")
    assert storage._unlinked(entry)
    # And the bytes it reports are the ones that come back, not the config's.
    assert [(item["object"], item["bytes"]) for item in storage.gc(fixture.store)["to_trash"]] \
        == [(entry.name, SIZE)]


def test_reclaim_does_every_run_and_names_what_it_refused(fixture):
    stray = fixture.runs / "leftover-smoke"
    (stray / "out").mkdir(parents=True)
    (stray / "out/blob.bin").write_bytes(_content(b"s"))
    second = fixture.runs / "run-b"
    (second / "control").mkdir(parents=True)
    storage.pin(second, reason="keep for the report")
    plan = storage.reclaim(fixture.runs, fixture.store, active=lambda run: False,
                           controllers_alive=False)
    assert [item["run"] for item in plan["runs"]] == ["run-a"]
    assert plan["refused"] == [{"run": "run-b", "error": "run is pinned"}]
    assert plan["strays"] == [{"path": "leftover-smoke", "bytes": SIZE}]
    # The link, the copy and the selected candidate: trajectories keep none.
    assert plan["dropped_bytes"] == 3 * SIZE and plan["keep"] == "trajectories"
    assert stray.is_dir() and (fixture.run / "artifacts/art-1/model.bin").exists()


def test_reclaim_applies_and_takes_the_strays_when_told_to(fixture):
    stray = fixture.runs / "leftover-smoke"
    stray.mkdir()
    (stray / "blob.bin").write_bytes(_content(b"s"))
    plan = storage.reclaim(fixture.runs, fixture.store, apply=True, strays=True, now=True,
                           active=lambda run: False, controllers_alive=False)
    assert not stray.exists() and not (fixture.run / "artifacts/art-1/model.bin").exists()
    assert not (fixture.frozen / "model.bin").exists()
    assert (fixture.run / "ledger.jsonl").read_text() == "{}\n"
    assert plan["collected_objects"] == 3, "with no grace the store is collected in the same call"
    assert not any((fixture.store / "trash").iterdir()), "and nothing waits to be restored"
    assert plan["free_bytes"] >= plan["free_bytes_before"]


def test_reclaim_refuses_a_live_host_before_releasing_anything(fixture):
    """The refusal is a precondition, not an error to recover from.

    `gc` refuses a live host too, but reclaim reached it only after every
    quiet run had been released -- so an apply on a host with one live run
    did all of that work, raised at the collect, and returned no summary of
    what it had already done. Nothing on this fixture may be touched.
    """
    before = (fixture.run / "artifacts/art-1/model.bin").read_bytes()
    with pytest.raises(storage.StorageError) as refusal:
        storage.reclaim(fixture.runs, fixture.store, apply=True,
                        active=lambda run: False, controllers_alive=True)
    # The behaviour first, the wording second: with the refusal in the wrong
    # place this call also raises, so a test that checks the message first
    # would pass its only real assertion by never reaching it.
    assert (fixture.run / "artifacts/art-1/model.bin").read_bytes() == before
    assert not (fixture.run / storage.RELEASE_FILE).exists()
    assert "nothing was released" in str(refusal.value)
    # A dry run asks nothing of the host and is never refused.
    plan = storage.reclaim(fixture.runs, fixture.store, active=lambda run: False,
                           controllers_alive=True)
    assert plan["apply"] is False and [item["run"] for item in plan["runs"]] == ["run-a"]


def test_compact_relinks_copies_without_losing_anything(fixture):
    run = fixture.run
    _release(fixture, "compact", apply=True)
    assert (run / "workspace/copy.bin").stat().st_ino == fixture.copied.stat().st_ino
    assert (run / "workspace/copy.bin").read_bytes() == _content(b"c")
    assert (run / "artifacts/art-1/model.bin").stat().st_ino == fixture.other.stat().st_ino
    assert (run / "workspace/unique.bin").stat().st_nlink == 1
    record, = json.loads((run / storage.RELEASE_FILE).read_text())["releases"]
    assert record["level"] == "compact" and record["dropped"] == []
    assert record["relinked"] == [{"path": "workspace/copy.bin", "bytes": SIZE, "object": fixture.copied.parent.name}]


def test_payload_release_keeps_the_selected_candidate_and_lets_gc_free_the_rest(fixture):
    run, store = fixture.run, fixture.store
    _release(fixture, "payload", apply=True)
    assert not (run / "artifacts/art-1/model.bin").exists()
    assert (fixture.frozen / "model.bin").stat().st_ino == fixture.selected.stat().st_ino
    assert (run / "workspace/unique.bin").read_bytes() == _content(b"u")
    later = time.time() + 2 * storage.DAY
    plan = storage.gc(store, now=later)
    # The object the run linked, and the one its copy stood for; not the
    # selected candidate, which the run still answers for.
    assert {item["object"] for item in plan["to_trash"]} == {fixture.other.parent.name,
                                                             fixture.copied.parent.name}
    assert fixture.other.exists()  # a dry run moves nothing
    storage.gc(store, apply=True, now=later)
    assert not fixture.other.exists() and fixture.selected.exists()
    assert len(list((store / "trash").iterdir())) == 2
    storage.restore(store, fixture.other.parent.name)
    assert fixture.other.read_bytes() == _content(b"a")
    storage.gc(store, apply=True, now=later)
    assert storage.gc(store, apply=True, now=later + storage.DAY / 2)["deleted"] == []
    assert len(storage.gc(store, apply=True, now=later + 2 * storage.DAY)["deleted"]) == 2
    assert not any((store / "trash").iterdir())


def test_gc_keeps_young_objects_and_refuses_beside_live_controllers(fixture):
    (fixture.run / "artifacts/art-1/model.bin").unlink()
    assert storage.gc(fixture.store)["to_trash"] == []  # unlinked, but younger than the grace period
    (fixture.store / "staging/stale").mkdir()
    later = time.time() + 2 * storage.DAY
    planned = storage.gc(fixture.store, now=later)
    assert planned["staging"] == ["stale"] and planned["to_trash_bytes"] == 2 * SIZE  # unused objects a and c
    with pytest.raises(storage.StorageError, match="controllers are alive"):
        storage.gc(fixture.store, apply=True, now=later, controllers_alive=True)
    assert fixture.other.exists() and (fixture.store / "staging/stale").is_dir()


@pytest.mark.parametrize("case,message", [("pinned", "pinned"), ("active", "alive"), ("recent", "quiet period"),
                                          ("outside", "directly under the runs root"), ("level", "level")])
def test_release_refuses_runs_that_may_still_be_needed(fixture, case, message):
    runs, level = fixture.runs, "delete"
    if case == "pinned":
        storage.pin(fixture.run, reason="keep for the report")
    elif case == "recent":
        (fixture.run / "ledger.jsonl").write_text("{}\n")
    elif case == "outside":
        runs = fixture.runs.parent
    elif case == "level":
        level = "everything"
    before = _inodes(fixture.run)
    with pytest.raises(storage.StorageError, match=message):
        storage.release(fixture.run, level, runs_root=runs, store=fixture.store, apply=True,
                        active=lambda run: case == "active")
    assert _inodes(fixture.run) == before


def test_delete_removes_the_run_but_not_shared_payloads(fixture):
    node = fixture.run / "control/nodes/startup"
    node.mkdir(parents=True)
    marker = storage.pin(fixture.run, node="startup", reason="fork source")
    assert json.loads(marker.read_text())["reason"] == "fork source"
    storage.pin(fixture.run, node="startup", remove=True)
    assert not marker.exists()
    with pytest.raises(storage.StorageError, match="not recorded"):
        storage.pin(fixture.run, node="turn-3")
    fixture.frozen.chmod(0o555)
    assert _release(fixture, "delete")["bytes"] > 4 * SIZE and fixture.run.is_dir()  # two links, two copies
    _release(fixture, "delete", apply=True)
    assert not fixture.run.exists() and all(path.exists() for path in (fixture.other, fixture.selected, fixture.copied))


def test_status_attributes_space_to_runs(fixture):
    report = storage.status(fixture.runs, fixture.store)
    run, = report["runs"]
    assert run["run"] == "run-a" and run["store_exclusive_bytes"] == 2 * SIZE and run["run_unique_bytes"] > 2 * SIZE
    assert run["reclaim_if_released_bytes"] == run["run_unique_bytes"] + 2 * SIZE
    assert run["pinned"] is False and run["released"] is False and run["nodes"] == []
    assert report["store"]["objects"] == 3 and report["store"]["unlinked_bytes"] == SIZE


def test_cli_prints_plans_and_refusals(fixture, capsys, monkeypatch):
    monkeypatch.setattr(storage, "controller_active", lambda run: False)
    assert storage.main(["gc", "--store", str(fixture.store)]) == 0
    assert json.loads(capsys.readouterr().out)["apply"] is False
    assert not (fixture.store / ".lock").exists()
    assert storage.main(["release", str(fixture.run), "--level", "payload", "--store", str(fixture.store)]) == 0
    assert json.loads(capsys.readouterr().out)["dropped"]["files"] == 2  # the link and the copy
    assert storage.main(["release", str(fixture.run), "--level", "delete", "--quiet-s", "999999"]) == 2
    assert "quiet period" in json.loads(capsys.readouterr().out)["error"]
    assert fixture.run.is_dir()


def test_released_runs_are_not_resumed(fixture, tmp_path):
    (fixture.run / storage.RELEASE_FILE).write_text("{}")
    resume = RunResume(tmp_path / "checkpoint.tar.gz", fixture.run / "workspace", tmp_path / "runtime")
    with pytest.raises(ValueError, match="released"):
        resume.validate(SimpleNamespace(transport="compute_worker", run_dir=fixture.run))


# Store races ---------------------------------------------------------------------

def test_shared_snapshot_is_replaced_only_by_a_complete_linked_copy(tmp_path, monkeypatch):
    store = ObjectStore(tmp_path / "store")
    snapshot = tmp_path / "run/model"
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(_content(b"m"))
    sha, _size = artifacts._hash_path(snapshot)
    payload = store.adopt(shutil.copytree(snapshot, tmp_path / "published"), sha)

    def collected(source, destination):
        raise FileNotFoundError("payload collected")

    monkeypatch.setattr(artifacts, "link_or_copy_tree", collected)
    artifacts._share_snapshot(store, snapshot, sha)
    assert (snapshot / "weights.bin").stat().st_nlink == 1 and (snapshot / "weights.bin").read_bytes() == _content(b"m")
    assert [path.name for path in snapshot.parent.iterdir()] == ["model"]
    monkeypatch.undo()
    artifacts._share_snapshot(store, snapshot, sha)
    assert (snapshot / "weights.bin").stat().st_ino == (payload / "weights.bin").stat().st_ino
    assert [path.name for path in snapshot.parent.iterdir()] == ["model"]


def test_add_path_copies_when_a_payload_vanishes_after_lookup(tmp_path, monkeypatch):
    store = ObjectStore(tmp_path / "store")
    payload = _publish(store, tmp_path, b"n")
    source = tmp_path / "source.bin"
    source.write_bytes(_content(b"n"))
    calls = []
    original = artifacts.link_or_copy_tree

    def vanished_once(source, destination):
        calls.append(destination)
        if len(calls) == 1:
            raise FileNotFoundError("payload collected")
        return original(source, destination)

    monkeypatch.setattr(artifacts, "link_or_copy_tree", vanished_once)
    artifact_store = ArtifactStore(tmp_path / "run/artifacts", object_store=store)
    ref = artifact_store.add_path(source)
    resolved = artifact_store.resolve(ref)
    assert len(calls) == 2 and resolved.read_bytes() == _content(b"n")
    assert resolved.stat().st_ino == payload.stat().st_ino
    assert [path.name for path in resolved.parent.iterdir()] == ["source.bin"]


# Launch --------------------------------------------------------------------------

def test_site_storage_reaches_the_run_and_a_launch_below_the_floor_is_refused(tmp_path, monkeypatch):
    module = launcher()
    profile = site(tmp_path)
    config = module.derive_launch(profile, ROOT, "rsibench_aime26_configured", "run-x")
    assert config["storage"] == profile["storage"] == {"min_free_bytes": 300 << 30, "warn_free_bytes": 500 << 30}
    monkeypatch.setattr(storage, "free_bytes", lambda path: (300 << 30) - 1)
    with pytest.raises(SystemExit, match="below the site floor"):
        module.storage_check(profile)
    monkeypatch.setattr(storage, "free_bytes", lambda path: (500 << 30) - 1)
    assert "storage_warning" in module.storage_check(profile)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 500 << 30)
    assert module.storage_check(profile) == {}
    (tmp_path / "site.json").write_text(json.dumps({**profile, "storage": {"min_free_bytes": -1}}))
    with pytest.raises(ValueError, match="storage"):
        module.load_site(tmp_path / "site.json")


def test_from_node_selects_a_recorded_node_of_an_earlier_run(tmp_path):
    module = launcher()
    profile = site(tmp_path)
    for selector in ("run-x", "run-x:turn-1", ":startup", "../run-x"):
        with pytest.raises(ValueError, match="no recorded node"):
            module.derive_launch(profile, ROOT, "rsibench_aime26_configured", "run-y", from_node=selector)
    node = tmp_path / "runs/run-x/control/nodes/startup"
    node.mkdir(parents=True)
    (node / "node.json").write_text("{}")
    config = module.derive_launch(profile, ROOT, "rsibench_aime26_configured", "run-y", patches=["startup_node"],
                                  from_node="run-x")
    assert config["fork"] == {"source_run": str(tmp_path / "runs/run-x"), "node": "startup"}
    assert config["nodes"] == {"record": ["startup"]}
    assert config["task_setup"]["options"]["baseline_before_agent"] is True
