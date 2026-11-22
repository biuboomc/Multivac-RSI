from __future__ import annotations

from pathlib import Path

from multivac_rsi.source_candidate import SourceCandidateAdapter, SourceCandidatePolicy


def test_source_candidate_adapter_validates_and_freezes_source(tmp_path: Path):
    source = tmp_path / "solver.py"
    source.write_text("def solve(task, model_call):\n    return model_call(task)\n", encoding="utf-8")
    adapter = SourceCandidateAdapter(SourceCandidatePolicy(entrypoint="solver.py", required_symbols=("solve",)))
    ref = adapter.freeze_source(source, store_root=tmp_path / "store", metadata={"kind": "source_patch"})
    assert ref["entrypoint"] == "solver.py"
    assert ref["sha256"] == adapter.fingerprint(source)
    assert (tmp_path / "store").exists()


def test_source_candidate_adapter_rejects_forbidden_import_and_missing_symbol(tmp_path: Path):
    source = tmp_path / "solver.py"
    source.write_text("import socket\n\ndef other(): pass\n", encoding="utf-8")
    adapter = SourceCandidateAdapter(SourceCandidatePolicy(
        entrypoint="solver.py", required_symbols=("solve",), forbidden_imports=("socket",)
    ))
    try:
        adapter.validate(source)
    except ValueError as exc:
        assert "forbidden import" in str(exc) or "required symbol" in str(exc)
    else:
        raise AssertionError("invalid source candidate accepted")
