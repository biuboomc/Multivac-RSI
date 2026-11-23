"""Four evidence files are written whole or not at all (audit, the fine sweep's non-atomic writes).

Each case writes in a child process whose file-size limit (RLIMIT_FSIZE) is
crossed in the middle of the write -- the same thing a full volume does. The
retained native trace, the image-assembly receipt, the version chain's log and
the budget ledger each used to keep a torn file or a torn line, which then hid
the good snapshot, failed every later launch, lost the next version row, or
made the ledger refuse to load on resume.
"""
from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

import multivac_rsi

pytestmark = pytest.mark.skipif(os.name != "posix", reason="RLIMIT_FSIZE is POSIX")

SRC = str(Path(multivac_rsi.__file__).resolve().parents[1])
REPO = str(Path(SRC).parent)


def _child(code: str, limit: int, *args: str) -> subprocess.CompletedProcess:
    def cap():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.RLIM_INFINITY))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([SRC, REPO]), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-B", "-c", code, *args], capture_output=True, text=True,
                          timeout=120, preexec_fn=cap, env=env)


def test_a_receipt_cut_short_leaves_the_previous_one(tmp_path):
    from multivac_rsi import image_assembly
    image_assembly._write_receipt(tmp_path, {("train", "trl"): {"role": "train", "adapter": "trl"}}, {})
    before = (tmp_path / "receipt.json").read_bytes()
    done = _child("import sys; from pathlib import Path; from multivac_rsi import image_assembly as ia;"
                  "ia._write_receipt(Path(sys.argv[1]), {('train', 'trl'): {'role': 'train', 'adapter': 'trl',"
                  " 'pad': 'x' * 8000}}, {})", 4096, str(tmp_path))
    assert done.returncode != 0
    assert (tmp_path / "receipt.json").read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["receipt.json"]


def test_a_ledger_line_cut_short_is_taken_back_and_the_ledger_goes_on(tmp_path):
    from multivac_rsi.budget import Ledger, LedgerKind
    path = tmp_path / "ledger.jsonl"
    Ledger(path).record(LedgerKind.LEASE, "lease-1", wall_s=1.0)
    size = path.stat().st_size
    # The soft limit is lifted after the failed append: the same ledger object must still take the next one.
    done = _child("import resource, sys; from multivac_rsi.budget import Ledger, LedgerKind\n"
                  "ledger = Ledger(sys.argv[1], load_existing=True)\n"
                  "try:\n    ledger.record(LedgerKind.LEASE, 'lease-2', note='n' * 4000)\n"
                  "except OSError:\n    pass\nelse:\n    sys.exit(3)\n"
                  "resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))\n"
                  "ledger.record(LedgerKind.LEASE, 'lease-3')\n", size + 64, str(path))
    assert done.returncode == 0, done.stderr[-2000:]
    assert [entry.ref for entry in Ledger(path, load_existing=True)] == ["lease-1", "lease-3"]


def test_a_whole_ledger_line_whose_fsync_failed_is_kept_and_the_outcome_stays_uncertain(tmp_path, monkeypatch):
    # The must-keep half: a spend that reached the file is never taken back.
    from multivac_rsi import budget
    path = tmp_path / "ledger.jsonl"
    ledger = budget.Ledger(path)
    ledger.record(budget.LedgerKind.LEASE, "lease-1")
    real, calls = os.fsync, []

    def fails_once(fd):
        calls.append(fd)
        if len(calls) == 1:
            raise OSError(5, "Input/output error")
        return real(fd)
    monkeypatch.setattr(budget.os, "fsync", fails_once)
    with pytest.raises(OSError):
        ledger.record(budget.LedgerKind.LEASE, "lease-2")
    with pytest.raises(budget.LedgerIntegrityError):
        ledger.record(budget.LedgerKind.LEASE, "lease-3")
    assert [entry.ref for entry in budget.Ledger(path, load_existing=True)] == ["lease-1", "lease-2"]


def test_a_version_row_cut_short_does_not_lose_or_rename_the_next_one(tmp_path):
    from multivac_rsi.loop_patch import StructureChain, digest
    from tests.test_loop_patch import structure
    root = tmp_path / "loop/structures"
    chain = StructureChain(root)
    for index in range(12):
        chain.record(structure(), kind="compile", author="config", round_=index, note="n%02d" % index)
    size = chain.log.stat().st_size
    done = _child("import sys; from multivac_rsi.loop_patch import StructureChain;"
                  "from tests.test_loop_patch import structure;"
                  "StructureChain(sys.argv[1]).record(structure(), kind='patch', author='agent', round_=12,"
                  " note='cut')", size + 40, str(root))
    assert done.returncode != 0
    row = chain.record(structure(), kind="patch", author="agent", round_=13, note="after")
    rows = chain.records()
    versions = [item["version"] for item in rows]
    assert len(versions) == len(set(versions))
    assert rows[-1]["note"] == "after" and rows[-1]["version"] == row["version"]
    assert digest(chain.structure(row["version"])) == row["digest"]
    assert [item["note"] for item in rows[:12]] == ["n%02d" % index for index in range(12)]


def test_a_retained_trace_cut_short_is_not_left_under_its_final_name(tmp_path):
    from tests.test_native_trace_evidence import exported
    work = tmp_path / "work"
    work.mkdir()
    archive, _spec = exported(work)
    destination = tmp_path / "evidence"
    destination.mkdir()
    code = ("import sys; from pathlib import Path; from multivac_rsi.trace_retention import retain_local_native_trace;"
            "from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec;"
            "retain_local_native_trace(Path(sys.argv[1]), destination=Path(sys.argv[2]), engine='dsh',"
            " session_id='one', spec=AgentEvidenceSpec(native_trace='optional', trace_content='sanitized'),"
            " secrets=('known-driver-secret', 'scoped-gate-secret'))")
    _child(code, archive.stat().st_size // 2, str(work), str(destination))
    final = destination / "session_evidence.tar.gz"
    if final.exists():
        assert final.read_bytes() == archive.read_bytes()
        with tarfile.open(final) as reader:
            reader.getmembers()
    assert not [p.name for p in destination.iterdir() if p.name.endswith(".tmp")]


def test_a_retained_trace_and_its_receipt_are_whole_on_success(tmp_path):
    from tests.test_native_trace_evidence import exported
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
    from multivac_rsi.trace_retention import retain_local_native_trace
    work = tmp_path / "work"
    work.mkdir()
    archive, _spec = exported(work)
    destination = tmp_path / "evidence"
    result = retain_local_native_trace(work, destination=destination, engine="dsh", session_id="one",
                                       spec=AgentEvidenceSpec(native_trace="required", trace_content="sanitized"),
                                       secrets=("known-driver-secret", "scoped-gate-secret"))
    assert result["retained"] is True
    final = destination / "session_evidence.tar.gz"
    assert final.read_bytes() == archive.read_bytes()
    assert json.loads((destination / "retention_receipt.json").read_text())["retained"] is True
    assert final.stat().st_mode & 0o777 == 0o600
    assert (destination / "retention_receipt.json").stat().st_mode & 0o777 == 0o600
