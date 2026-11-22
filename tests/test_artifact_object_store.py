"""Shared content-addressed payloads replace per-run copies of frozen inputs."""
import errno
import json
import os
from pathlib import Path
import stat

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import ArtifactStore, ObjectStore, object_store_scope, share_private_copy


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
