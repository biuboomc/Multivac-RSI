"""Compiled Python in a prepared source is a by-product, never its content.

A checker is Python and the platform only ever *reads* a prepared source, so
anything that imports one -- a local reference run, a lease that mounts the
source, an operator reading it -- leaves ``__pycache__`` behind, and the platform
cannot be the thing that keeps the directory clean. Until 2026-11-20 it treated
that bytecode as data, in three places at once: ``_verify_checksums`` walked every
file under ``checker/`` and refused the launch because nothing had pinned a
``.pyc`` ("source file differs from its checksum"), the same file moved
``checker_sha256`` between protocol construction and ``freeze``, and ``stage``
copied it into the Agent's own view. Three prepared AISLE sources on the cluster
were carrying one. These tests pin the single rule that replaced that behaviour.
"""
from __future__ import annotations

import ast
from pathlib import Path
import shutil
import types

import pytest

from multivac_rsi.artifacts import path_identity
from multivac_rsi_evals_solvers.solver_checker import (
    IGNORE_BYTECODE,
    SolverCheckerEvaluation,
    is_bytecode,
    pin_source,
    source_identity,
    write_checksums,
)

ROOT = Path(__file__).parents[1]
PATHS = {"instances": "instances", "checker": "checker",
         "references": "references.json", "splits": "splits.json", "checksums": "SHA256SUMS"}


def _prepared(root):
    """A minimal prepared solver-checker source, pinned the way ``finalize`` pins one."""
    (root / "instances" / "one").mkdir(parents=True)
    (root / "instances" / "one" / "instance.json").write_text('{"target": 1}\n', encoding="utf-8")
    (root / "checker").mkdir()
    (root / "checker" / "score.py").write_text("def score(a, b):\n    return {}\n", encoding="utf-8")
    (root / "checker" / "model.json").write_text('{"trees": []}\n', encoding="utf-8")
    (root / "references.json").write_text('{"one": 1.0}\n', encoding="utf-8")
    (root / "splits.json").write_text('{"dev": ["one"]}\n', encoding="utf-8")
    write_checksums(root)
    return root


def _read(root, name="score"):
    """Leave behind exactly what importing the checker leaves behind."""
    cache = root / "checker" / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / (name + ".cpython-310.pyc")).write_bytes(b"\x6f\x0d\x0d\x0a" + b"\x00" * 60)


def _verify(root):
    setup = SolverCheckerEvaluation.__new__(SolverCheckerEvaluation)
    setup.source, setup.paths = "data", dict(PATHS)
    context = types.SimpleNamespace(sources={"data": str(root)})
    setup._verify_checksums(context, root / "instances", root / "checker")


def test_what_counts_as_bytecode_and_what_does_not():
    for relative in ("__pycache__", "__pycache__/score.cpython-310.pyc", "score.pyc", "score.pyo",
                     "checker/__pycache__/score.cpython-312.pyc"):
        assert is_bytecode(relative), relative
    # ``._score.py`` is an AppleDouble file a copy from a Mac leaves behind. It is
    # junk, but it is *content* junk: one is pinned in a prepared source on the
    # cluster, so calling it bytecode would silently drop a pinned file.
    for relative in ("score.py", "model_trees.json", "._score.py", "instances/one/instance.json",
                     "pycache_notes.md", "score.python"):
        assert not is_bytecode(relative), relative


def test_a_source_digest_ignores_bytecode_while_the_plain_digest_still_does_not(tmp_path):
    root = _prepared(tmp_path / "source")
    checker = root / "checker"
    before, plain = source_identity(checker), path_identity(checker)
    assert before == plain, "with nothing to skip the two must agree, or freeze cannot compare them"
    _read(root)
    assert source_identity(checker) == before
    # The default is what snapshots, wheels and retained plans already store: it
    # must keep seeing every byte, or every digest on disk would be invalidated.
    assert path_identity(checker) != plain
    assert source_identity(checker)["size_bytes"] == plain["size_bytes"]


def test_a_copy_of_a_prepared_source_leaves_bytecode_behind(tmp_path):
    """The invariant ``freeze`` rests on: the frozen copy's plain digest is the source's."""
    root = _prepared(tmp_path / "source")
    _read(root)
    frozen = tmp_path / "frozen"
    shutil.copytree(root / "checker", frozen, ignore=IGNORE_BYTECODE)
    assert not list(frozen.rglob("__pycache__"))
    assert path_identity(frozen)["sha256"] == source_identity(root / "checker")["sha256"]


def test_reading_the_checker_does_not_refuse_the_next_launch(tmp_path):
    root = _prepared(tmp_path / "source")
    _verify(root)  # the control: a source nobody has read verifies.
    _read(root)
    _verify(root)  # the defect: this raised "source file differs from its checksum".


def test_the_checksum_guard_still_refuses_unpinned_content_and_changed_files(tmp_path):
    root = _prepared(tmp_path / "source")
    (root / "checker" / "extra.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from its checksum"):
        _verify(root)
    (root / "checker" / "extra.json").unlink()
    (root / "checker" / "score.py").write_text("def score(a, b):\n    return None\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from its checksum"):
        _verify(root)


def test_a_pin_taken_after_a_read_covers_content_only(tmp_path):
    """Otherwise ``finalize`` pins a ``.pyc`` nothing afterwards can reproduce."""
    root = _prepared(tmp_path / "source")
    _read(root)
    write_checksums(root)
    listed = (root / "SHA256SUMS").read_text(encoding="utf-8")
    assert "__pycache__" not in listed and ".pyc" not in listed
    assert "checker/score.py" in listed and "checker/model.json" in listed
    assert not [name for name in pin_source(root) if is_bytecode(name)]
    _verify(root)


def test_every_copy_of_a_prepared_source_declares_what_it_leaves_behind():
    """A new ``copytree`` of a source tree without ``ignore`` reopens all three holes."""
    unguarded = []
    for relative in ("plugins/multivac-rsi-evals-solvers/src/multivac_rsi_evals_solvers/solver_checker.py",
                     "plugins/multivac-rsi-evals-solvers/src/multivac_rsi_evals_solvers/plan_weights.py"):
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "copytree"]
        assert calls, "no copytree in " + relative + ", so this guard proved nothing"
        unguarded += ["%s:%d" % (relative, node.lineno) for node in calls
                      if not any(keyword.arg == "ignore" for keyword in node.keywords)]
    assert not unguarded, unguarded
