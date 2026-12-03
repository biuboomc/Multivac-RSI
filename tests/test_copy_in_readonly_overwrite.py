from __future__ import annotations

from pathlib import Path

import os
import stat

import pytest

from multivac_rsi.compute.backend import (
    NetworkMode,
    Policy,
    ResolvedLease,
    TransferCancelled,
    TransferControl,
)
from multivac_rsi.compute.backends.local import LocalProcessBackend, _copy_tree
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role, new_lease_id


def _provision(backend: LocalProcessBackend):
    spec = LeaseSpec(role=Role.ENV, image="test-image", timeout_s=60, gpu=0)
    req = ResolvedLease(
        id=new_lease_id(),
        spec=spec,
        requester=Requester.HOST,
        task_id="t",
        run_id="r",
        policy=Policy(network=NetworkMode.OPEN),
    )
    return backend.provision(req)


@pytest.mark.parametrize("use_control", [False, True])
def test_local_copy_in_overwrites_readonly_regular_file(tmp_path, use_control):
    backend = LocalProcessBackend(tmp_path / "units")
    h = _provision(backend)
    f1 = tmp_path / "probe_v1.py"
    f1.write_bytes(b"first")
    os.chmod(f1, 0o444)
    f2 = tmp_path / "probe_v2.py"
    f2.write_bytes(b"second-updated")
    os.chmod(f2, 0o444)

    events = []
    ctrl1 = TransferControl(progress=lambda d, t: events.append((d, t))) if use_control else None
    ctrl2 = TransferControl(progress=lambda d, t: events.append((d, t))) if use_control else None

    backend.copy_in(h, str(f1), "/job/service_bound_probe.py", control=ctrl1)
    backend.copy_in(h, str(f2), "/job/service_bound_probe.py", control=ctrl2)

    out_dir = tmp_path / "out"
    backend.copy_out(h, "/job/service_bound_probe.py", str(out_dir))
    copied = out_dir / "service_bound_probe.py"
    assert copied.read_bytes() == b"second-updated"
    assert stat.S_IMODE(copied.stat().st_mode) == 0o444
    if use_control:
        assert (len(b"second-updated"), len(b"second-updated")) in events
    backend.destroy(h)


@pytest.mark.parametrize("use_control", [False, True])
def test_local_copy_in_overwrites_directory_with_readonly_files_and_subdirs(tmp_path, use_control):
    backend = LocalProcessBackend(tmp_path / "units")
    h = _provision(backend)

    src1 = tmp_path / "a1"
    (src1 / "sub").mkdir(parents=True)
    (src1 / "stale.txt").write_bytes(b"stale")
    (src1 / "sub" / "w.bin").write_bytes(b"w1")
    os.chmod(src1 / "stale.txt", 0o444)
    os.chmod(src1 / "sub" / "w.bin", 0o444)
    os.chmod(src1 / "sub", 0o555)

    src2 = tmp_path / "a2"
    (src2 / "sub").mkdir(parents=True)
    (src2 / "sub" / "w.bin").write_bytes(b"w2")
    os.chmod(src2 / "sub" / "w.bin", 0o444)
    os.chmod(src2 / "sub", 0o555)

    try:
        backend.copy_in(h, str(src1), "/job/adapter", control=TransferControl() if use_control else None)
        backend.copy_in(h, str(src2), "/job/adapter", control=TransferControl() if use_control else None)

        out_dir = tmp_path / "out"
        backend.copy_out(h, "/job/adapter", str(out_dir))
        assert not (out_dir / "adapter" / "stale.txt").exists()
        assert (out_dir / "adapter" / "sub" / "w.bin").read_bytes() == b"w2"
    finally:
        unit_dir = backend._unit(h).dir
        for root, dirs, files in os.walk(unit_dir):
            os.chmod(root, 0o755)
            for name in files:
                p = Path(root) / name
                if not p.is_symlink():
                    os.chmod(p, 0o644)
        for d in (src1 / "sub", src2 / "sub"):
            if d.exists():
                os.chmod(d, 0o755)
        backend.destroy(h)


def test_local_copy_in_refuses_symlink_overwrite_and_preserves_symlink_target(tmp_path):
    backend = LocalProcessBackend(tmp_path / "units")
    h = _provision(backend)
    unit_dir = backend._unit(h).dir
    (unit_dir / "job").mkdir(parents=True, exist_ok=True)

    broken_link = unit_dir / "job" / "broken_link.txt"
    broken_link.symlink_to(unit_dir / "job" / "missing.txt")

    src = tmp_path / "src.txt"
    src.write_bytes(b"payload")
    with pytest.raises(PermissionError, match="symlink"):
        backend.copy_in(h, str(src), "/job/broken_link.txt")

    real = tmp_path / "real.txt"
    real.write_bytes(b"keep")
    live_link = tmp_path / "live_link.txt"
    live_link.symlink_to(real)
    for ctrl in (None, TransferControl()):
        with pytest.raises(PermissionError, match="symlink"):
            _copy_tree(src, live_link, ctrl)
    assert real.read_bytes() == b"keep"
    backend.destroy(h)


def test_rmtree_readonly_unlocks_subdirs_and_refuses_symlinks(tmp_path):
    from multivac_rsi.compute.backends.local import _rmtree_readonly

    real = tmp_path / "real.txt"
    real.write_bytes(b"keep")
    live_link = tmp_path / "live_link.txt"
    live_link.symlink_to(real)
    with pytest.raises(PermissionError, match="symlink"):
        _rmtree_readonly(live_link)
    assert real.read_bytes() == b"keep"

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"keep")
    tree = tmp_path / "tree"
    (tree / "ro_sub").mkdir(parents=True)
    (tree / "ro_sub" / "ro.txt").write_bytes(b"ro")
    os.chmod(tree / "ro_sub" / "ro.txt", 0o444)
    os.chmod(tree / "ro_sub", 0o555)
    (tree / "link_sub").symlink_to(outside)
    _rmtree_readonly(tree)
    assert not tree.exists()
    assert (outside / "secret.txt").read_bytes() == b"keep"


def test_local_copy_tree_cancelled_cleans_up_readonly_files(tmp_path):
    src = tmp_path / "src_dir"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "a.bin").write_bytes(b"12345")
    (src / "sub" / "b.bin").write_bytes(b"67890")
    os.chmod(src / "sub" / "a.bin", 0o444)
    os.chmod(src / "sub" / "b.bin", 0o444)

    dst = tmp_path / "dst_dir"
    checks = 0

    def cancelled():
        nonlocal checks
        checks += 1
        return checks >= 2

    with pytest.raises(TransferCancelled):
        _copy_tree(src, dst, TransferControl(cancelled=cancelled))
    assert not dst.exists()
