"""Build droppings are not the candidate: the declared snapshot rule.

``att-7133dad5c8`` (tasr26 rsihub run 20261115c) was scored with
``solver/__pycache__/*.pyc`` inside it -- written by the Agent running its own
solver before submitting. Those bytes were in the candidate's digest, so the
same source could be two candidates depending on which interpreter had run it.
:data:`multivac_rsi.artifacts.CANDIDATE_SNAPSHOT_EXCLUDES` is the rule; it applies
to the snapshot, never to the Agent's tree, and what it dropped is recorded.
"""
import json
import os
import shutil

from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import ArtifactStore, CANDIDATE_SNAPSHOT_EXCLUDES, snapshot_droppings
from multivac_rsi.monitor import payload_digest


def part(root):
    solver = root / "solver"
    solver.mkdir(parents=True)
    (solver / "run.sh").write_text('#!/bin/sh\nexec python3 "$(dirname "$0")/solve.py" "$1" "$2"\n')
    (solver / "solve.py").write_text("print('solve')\n")
    return solver


def test_the_declared_rule_names_interpreter_droppings():
    assert set(CANDIDATE_SNAPSHOT_EXCLUDES) == {"__pycache__", "*.pyc", "*.pyo"}


def test_a_snapshot_leaves_droppings_out_and_says_what_it_left(tmp_path):
    solver = part(tmp_path / "work")
    cache = solver / "__pycache__"
    cache.mkdir()
    (cache / "solve.cpython-310.pyc").write_bytes(b"\x00compiled")
    (solver / "stray.pyc").write_bytes(b"\x00")
    os.chmod(cache / "solve.cpython-310.pyc", 0o444)
    os.chmod(cache, 0o555)
    try:
        clean = tmp_path / "clean" / "solver"
        shutil.copytree(solver, clean, ignore=shutil.ignore_patterns(*CANDIDATE_SNAPSHOT_EXCLUDES))
        assert snapshot_droppings(solver) == ["__pycache__", "stray.pyc"]
        adapter = ArtifactStoreAdapter(ArtifactStore(tmp_path / "store"))
        frozen = adapter.freeze(solver, metadata={"source_root": str(tmp_path / "work"),
                                                  "snapshot_excludes": CANDIDATE_SNAPSHOT_EXCLUDES})
        assert frozen["metadata"] == {"snapshot_dropped": ["__pycache__", "stray.pyc"]}
        restored = adapter.restore(json.dumps(frozen["artifact"]), destination=tmp_path / "frozen" / "solver")
        assert sorted(p.name for p in restored.iterdir()) == ["run.sh", "solve.py"]
        assert payload_digest(kind="solver_program", answers={}, path=restored) == payload_digest(
            kind="solver_program", answers={}, path=clean)
        # The Agent's own tree is never touched.
        assert (cache / "solve.cpython-310.pyc").is_file() and (solver / "stray.pyc").is_file()
        # Without the rule the snapshot is byte-for-byte what it was.
        whole = adapter.freeze(solver, metadata={"source_root": str(tmp_path / "work")})
        assert whole["metadata"] == {}
        assert whole["artifact"]["sha256"] != frozen["artifact"]["sha256"]
    finally:
        os.chmod(cache, 0o755)


def test_a_broker_submission_is_frozen_and_digested_without_droppings(tmp_path):
    from tests.test_per_task_feedback import broker as per_task_broker, submit
    session = per_task_broker(tmp_path)
    cache = tmp_path / "solver" / "__pycache__"
    cache.mkdir()
    (cache / "x.cpython-310.pyc").write_bytes(b"\x00")
    clean = tmp_path / "clean"
    shutil.copytree(tmp_path / "solver", clean, ignore=shutil.ignore_patterns(*CANDIDATE_SNAPSHOT_EXCLUDES))
    try:
        answer = submit(session)
        frozen = tmp_path / "heval" / "frozen_candidates" / answer["attempt_id"] / "solver"
        assert not (frozen / "__pycache__").exists()
        record = next(r for r in session._history if r.attempt_id == answer["attempt_id"])
        assert record.payload_sha256 == payload_digest(kind="solver_program", answers={}, path=clean)
        assert record.candidate_ref["metadata"]["snapshot_dropped"] == ["__pycache__"]
    finally:
        session.close()
