"""Shared content-addressed payloads replace per-run copies of frozen inputs."""
import errno
from itertools import chain
import json
import os
import shutil
from pathlib import Path
import stat

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import (ArtifactStore, ObjectStore, _share_snapshot, object_store_scope,
                                   share_private_copy)


def _model(root):
    root.mkdir(parents=True)
    (root / "config.json").write_text('{"architectures":["Fixture"]}')
    (root / "weights").mkdir()
    (root / "weights/model.safetensors").write_bytes(b"fixture-weights" * 1000)
    return root


def test_unconfigured_store_keeps_detached_copies(tmp_path):
    model = _model(tmp_path / "model")
    store = ArtifactStore(tmp_path / "run/artifacts")
    assert store.object_store is None
    ref = store.add_path(model)
    copied = store.resolve(ref) / "weights/model.safetensors"
    assert copied.stat().st_ino != (model / "weights/model.safetensors").stat().st_ino


def test_runs_share_one_read_only_payload_without_touching_the_source(tmp_path):
    model = _model(tmp_path / "model")
    source_mode = stat.S_IMODE((model / "weights/model.safetensors").stat().st_mode)
    with object_store_scope(tmp_path / "objects"):
        first = ArtifactStore(tmp_path / "run-1/artifacts")
        second = ArtifactStore(tmp_path / "run-2/artifacts")
        one, two = first.add_path(model), second.add_path(model)
    assert one.sha256 == two.sha256 and one.size_bytes == two.size_bytes
    a = first.resolve(one) / "weights/model.safetensors"
    b = second.resolve(two) / "weights/model.safetensors"
    assert a.stat().st_ino == b.stat().st_ino
    assert a.stat().st_ino != (model / "weights/model.safetensors").stat().st_ino
    assert not a.stat().st_mode & 0o222
    assert stat.S_IMODE((model / "weights/model.safetensors").stat().st_mode) == source_mode
    assert len(list((tmp_path / "objects/objects").iterdir())) == 1


def test_scoped_agent_source_is_copied_then_deduplicated(tmp_path):
    workspace = tmp_path / "workspace"
    model = _model(workspace / "self/base")
    with object_store_scope(tmp_path / "objects"):
        trusted = ArtifactStore(tmp_path / "run/artifacts").add_path(model)
        store = ArtifactStore(tmp_path / "run/heval/candidate_artifacts")
        scoped = store.add_path(model, source_root=workspace)
    assert scoped.sha256 == trusted.sha256
    linked = store.resolve(scoped) / "weights/model.safetensors"
    assert linked.stat().st_nlink >= 3
    assert linked.stat().st_ino != (model / "weights/model.safetensors").stat().st_ino


def test_modified_shared_payload_is_detected_on_resolve(tmp_path):
    model = _model(tmp_path / "model")
    with object_store_scope(tmp_path / "objects"):
        store = ArtifactStore(tmp_path / "run/artifacts")
        ref = store.add_path(model)
    target = store.resolve(ref) / "weights/model.safetensors"
    os.chmod(target, 0o644)
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        store.resolve(ref)


def test_adapter_restore_links_frozen_candidates(tmp_path):
    model = _model(tmp_path / "model")
    with object_store_scope(tmp_path / "objects"):
        adapter = ArtifactStoreAdapter(ArtifactStore(tmp_path / "run/heval/candidate_artifacts"))
        frozen = adapter.freeze(model)
        restored = adapter.restore(json.dumps(frozen["artifact"]), destination=tmp_path / "run/heval/frozen/base")
    stored = adapter.restore(json.dumps(frozen["artifact"]))
    assert (restored / "weights/model.safetensors").stat().st_ino == (stored / "weights/model.safetensors").stat().st_ino


def test_link_failure_falls_back_to_a_verified_copy(tmp_path, monkeypatch):
    model = _model(tmp_path / "model")
    def cross_device(*args, **kwargs):
        raise OSError(errno.EXDEV, "cross-device link")
    with object_store_scope(tmp_path / "objects"):
        store = ArtifactStore(tmp_path / "run/artifacts")
        first = store.add_path(model)
        monkeypatch.setattr(os, "link", cross_device)
        second = store.add_path(model)
    assert store.resolve(second).is_dir() and second.sha256 == first.sha256


def test_private_host_copy_is_shared_in_place(tmp_path):
    model = _model(tmp_path / "model")
    copy = tmp_path / "run/control/base"
    import shutil
    shutil.copytree(model, copy)
    with object_store_scope(tmp_path / "objects"):
        reference = ArtifactStore(tmp_path / "run/artifacts").add_path(model)
        assert share_private_copy(copy) == reference.sha256
    assert (copy / "weights/model.safetensors").stat().st_nlink >= 2


def test_object_identity_must_be_a_digest(tmp_path):
    with pytest.raises(ValueError, match="sha256"):
        ObjectStore(tmp_path / "objects").lookup("../escape")


def test_run_config_binds_a_shared_store_outside_the_run(tmp_path):
    from multivac_rsi.run_config import RunConfig
    from test_run_config import setup_config
    path, _ = setup_config(tmp_path)
    raw = json.loads(path.read_text())
    raw["artifact_object_store"] = str(tmp_path / "shared-objects")
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    assert config.artifact_object_store == (tmp_path / "shared-objects").resolve()
    assert config.to_dict()["artifact_object_store"] == str(config.artifact_object_store)
    raw["artifact_object_store"] = str(Path(raw["run_dir"]) / "objects") if Path(raw["run_dir"]).is_absolute() else raw["run_dir"] + "/objects"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="outside a single run_dir"):
        RunConfig.load(path)


def _read_only(root):
    """The shape a real base-model asset has on disk: nothing writable.

    Every other fixture here is writable, which is why no test reached the
    branch below: ``ObjectStore.adopt`` renames the private snapshot into the
    store, and Linux ``rename(2)`` needs write permission on the directory
    being renamed, to update its ``..`` entry. ``shutil.copytree`` copies the
    source's modes, so a snapshot of a read-only model tree is a read-only
    directory and the rename fails with ``EACCES``. ``adopt`` turns that into
    ``None`` and sharing gives up silently -- which is how two 51.77 GiB copies
    of one 27B base ended up in accept05-osworld-1125h, 103.54 GiB that no
    reclamation tool could see.
    """
    for item in sorted(root.rglob("*"), reverse=True):
        os.chmod(item, 0o444 if item.is_file() else 0o555)
    os.chmod(root, 0o555)
    return root


def test_a_read_only_source_is_shared_like_any_other(tmp_path):
    model = _read_only(_model(tmp_path / "model"))
    source_mode = stat.S_IMODE((model / "weights/model.safetensors").stat().st_mode)
    try:
        with object_store_scope(tmp_path / "objects"):
            first = ArtifactStore(tmp_path / "run-1/artifacts")
            second = ArtifactStore(tmp_path / "run-2/artifacts")
            one, two = first.add_path(model), second.add_path(model)
        assert one.sha256 == two.sha256
        a = first.resolve(one) / "weights/model.safetensors"
        b = second.resolve(two) / "weights/model.safetensors"
        # One payload in the store, both runs linked to it, and the source
        # itself neither moved nor re-moded.
        assert len(list((tmp_path / "objects/objects").iterdir())) == 1
        assert a.stat().st_ino == b.stat().st_ino
        assert a.stat().st_ino != (model / "weights/model.safetensors").stat().st_ino
        assert stat.S_IMODE((model / "weights/model.safetensors").stat().st_mode) == source_mode
        assert stat.S_IMODE(model.stat().st_mode) == 0o555
    finally:
        for item in [model, *model.rglob("*")]:
            os.chmod(item, 0o755)


def test_a_read_only_source_is_shared_through_a_scoped_snapshot(tmp_path):
    """The other production shape: ``source_root`` + ``max_bytes``.

    ``workspace_inputs.snapshot_workspace_input`` (used by the training action
    for its ``model`` input) passes both, which takes the copying path rather
    than the identify-in-place one. Sharing must still happen.
    """
    workspace = tmp_path / "workspace"
    model = _read_only(_model(workspace / "self/base"))
    try:
        with object_store_scope(tmp_path / "objects"):
            store = ArtifactStore(tmp_path / "run/artifacts")
            ref = store.add_path(model, source_root=workspace, max_bytes=1 << 30)
        payloads = list((tmp_path / "objects/objects").iterdir())
        assert [p.name for p in payloads] == [ref.sha256]
        linked = store.resolve(ref) / "weights/model.safetensors"
        assert linked.stat().st_nlink >= 2
    finally:
        for item in [workspace, *workspace.rglob("*")]:
            os.chmod(item, 0o755)


def test_an_adopted_payload_keeps_the_modes_the_store_promises(tmp_path):
    """A read-only asset's payload obeys the same two rules as any other.

    ``ObjectStore``'s own docstring states both: a payload's files are made
    read-only, and "Directories stay owner-writable so operators can remove
    unused payloads" -- which is also what ``storage gc`` needs to move one to
    ``trash/``. A tree copied from a read-only asset arrives with neither.
    """
    model = _read_only(_model(tmp_path / "model"))
    try:
        with object_store_scope(tmp_path / "objects"):
            ArtifactStore(tmp_path / "run/artifacts").add_path(model)
        payload = next((tmp_path / "objects/objects").iterdir()) / "payload"
        for item in chain((payload,), payload.rglob("*")):
            mode = stat.S_IMODE(item.stat().st_mode)
            if item.is_dir():
                assert mode & stat.S_IRWXU == stat.S_IRWXU, item
            else:
                assert not mode & 0o222, item
    finally:
        for item in [model, *model.rglob("*")]:
            os.chmod(item, 0o755)


def test_a_read_only_snapshot_is_relinked_when_another_run_adopted_first(tmp_path):
    """The race two runs starting at once actually hit.

    Both copy the same base; the first adopts it; the second finds the payload
    already in the store and has to swap its own copy for links to it. That
    swap renames the snapshot aside -- needing the same write permission on the
    snapshot directory that moving one into the store needs, which a copy of a
    read-only asset does not have. accept05-osworld-1125h and
    accept06-osworld-1125a were started 1 h 43 m apart and both fetched this
    same 27B base, so this is the ordinary case, not a corner.
    """
    model = _read_only(_model(tmp_path / "model"))
    try:
        with object_store_scope(tmp_path / "objects") as store:
            first = ArtifactStore(tmp_path / "run-1/artifacts")
            adopted = first.add_path(model)
            # The second run's snapshot, taken the way add_path's copying path
            # takes one (modes and all), before it asks the store about it.
            holder = tmp_path / "run-2/artifacts/art-fixture"
            holder.mkdir(parents=True)
            snapshot = holder / model.name
            shutil.copytree(model, snapshot, symlinks=True)
            _share_snapshot(store, snapshot, adopted.sha256)
            assert (snapshot / "weights/model.safetensors").stat().st_ino == (
                first.resolve(adopted) / "weights/model.safetensors").stat().st_ino
            assert len(list((tmp_path / "objects/objects").iterdir())) == 1
    finally:
        for item in [model, *model.rglob("*")]:
            os.chmod(item, 0o755)


def _refusals(store_root):
    path = Path(store_root) / "share_refusals.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_a_snapshot_that_could_not_be_adopted_says_so_beside_the_store(tmp_path):
    """The silence was the finding; one line is what ends it.

    Two runs each held two copies of one 27B base (accept05-osworld-1125h,
    103.54 GiB; pkasmoke07-20261126za, 104 GB for a study that produced
    nothing), no model among the store's 26,877 payloads, and not one word in
    either run's trajectory journal -- the only way anyone found out was
    counting inodes afterwards. The failure forced here is the real one, one
    level out: ``rename(2)`` needs write permission on the directory holding
    what is being moved, so a snapshot whose own parent is read-only cannot be
    adopted however it is moded itself, and sharing still correctly leaves the
    caller its private copy.
    """
    store = ObjectStore(tmp_path / "objects")
    model = _model(tmp_path / "run/artifacts/art-fixture/model")
    sha = "a" * 64
    os.chmod(model.parent, 0o555)
    try:
        assert store.adopt(model, sha) is None
        assert (model / "config.json").is_file()
        assert not list((tmp_path / "objects/objects").iterdir())
    finally:
        os.chmod(model.parent, 0o755)
    (row,) = _refusals(tmp_path / "objects")
    assert row == {"schema_version": "multivac_rsi.share_refusal.v1", "at": row["at"],
                   "reason": "adopt_rename", "sha256": sha, "path": str(model),
                   "errno": "EACCES", "error": "PermissionError"}
    assert isinstance(row["at"], float)
    from multivac_rsi import storage
    assert storage.share_refusals(tmp_path / "objects") == 1


def test_a_store_that_cannot_be_written_to_still_lets_the_run_go_on(tmp_path):
    """Recording is not the sharing, and sharing is not the run.

    A store root nobody can append to -- a full volume, a mode stricter than
    the platform set -- must not turn an unused space optimization into a
    failed training submit.
    """
    store = ObjectStore(tmp_path / "objects")
    model = _model(tmp_path / "run/artifacts/art-fixture/model")
    os.chmod(model.parent, 0o555)
    os.chmod(store.root, 0o555)
    try:
        assert store.adopt(model, "b" * 64) is None
        assert not (store.root / "share_refusals.jsonl").exists()
    finally:
        os.chmod(store.root, 0o755)
        os.chmod(model.parent, 0o755)


def test_a_payload_that_could_not_be_linked_back_names_its_own_reason(tmp_path):
    """The other silent exit: the store has the payload, the links fail.

    ``_share_snapshot`` builds the linked copy beside the snapshot, so a
    directory it cannot write into ends sharing exactly as quietly as a
    refused adopt does -- leaving the snapshot as it was, which is right, and
    still worth one line. The two reasons are told apart because the fixes are
    different: one is a permission on the store's side, the other on the run's.
    """
    model = _read_only(_model(tmp_path / "model"))
    holder = tmp_path / "run-2/artifacts/art-fixture"
    try:
        with object_store_scope(tmp_path / "objects") as store:
            adopted = ArtifactStore(tmp_path / "run-1/artifacts").add_path(model)
            holder.mkdir(parents=True)
            snapshot = holder / model.name
            shutil.copytree(model, snapshot, symlinks=True)
            os.chmod(holder, 0o555)
            try:
                _share_snapshot(store, snapshot, adopted.sha256)
            finally:
                os.chmod(holder, 0o755)
            (row,) = _refusals(tmp_path / "objects")
            assert row["reason"] == "link_payload" and row["path"] == str(snapshot)
            assert row["sha256"] == adopted.sha256 and row["errno"] == "EACCES"
            assert (snapshot / "config.json").is_file()
    finally:
        for item in [model, *model.rglob("*"), holder, *holder.rglob("*")]:
            os.chmod(item, 0o755)
