"""Evaluated DSH sessions keep their native traces and token totals on the Host.

Before 11-16 a harness evaluation's session traces lived only in its lease at
``qNNNN/harness/dsh/profile/sessions/<cwd>/<session>/session.v3.jsonl.zstd``
and were gone when the lease was released, and nothing said how many tokens a
session used.
Now the worker lists each session's traces and sums their usage, the Host
copies them to ``<evaluation run>/sessions/<instance>/`` under a size cap before
the release, and the evaluation receipt records per-session token totals --
on both the checked-plan harness path and the GPQA harness path.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi_evals_harness_support import harness_session_evidence as evidence
from multivac_rsi_evals_harness_support.harness_session_evidence import (DEFAULT_SESSION_TRACE_MAX_BYTES, TRACE_DIR, TRACE_NAME,
                                                             retain_session_traces, session_trace_summary,
                                                             token_receipt, token_totals)

zstandard = pytest.importorskip("zstandard")

RECORDS = [
    {"type": "session", "data": {}},
    {"type": "assistant/message", "data": {"usage": {"inputTokens": 3637, "outputTokens": 129,
                                                     "totalTokens": 8886, "cacheReadTokens": 5120}}},
    {"type": "tool/result", "data": {"usage": {"inputTokens": 10 ** 9}}},  # not a model call
    {"type": "compaction/summary", "data": {"usage": {"inputTokens": 633, "outputTokens": 2482,
                                                      "totalTokens": 63531, "cacheReadTokens": 60416}}},
    {"type": "assistant/message", "data": {}},
]
TOTALS = {"input_tokens": 4270, "output_tokens": 2611, "cache_read_tokens": 65536, "total_tokens": 72417,
          "model_calls": 2}


def trace_bytes(records=RECORDS) -> bytes:
    text = "".join(json.dumps(record) + "\n" for record in records).encode()
    return zstandard.ZstdCompressor().compress(text)


#: DSH names a directory for the session's cwd between ``sessions`` and the
#: session id: real runs record ``sessions/--workspace--/<session id>/...``
#: (the native_trace manifest of every run that kept one). A fixture that left
#: it out passed while nothing was ever found in a lease.
DSH_CWD_DIR = "--workspace--"


def trace_path(root: Path, session: str = "s1") -> Path:
    """Where DSH really writes one session's native trace under a workdir."""
    return root / TRACE_DIR / DSH_CWD_DIR / session / TRACE_NAME


def session_workdir(root: Path, sessions=("s1",)) -> Path:
    for name in sessions:
        path = trace_path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(trace_bytes())
    return root


def test_token_totals_sum_model_calls_only():
    assert token_totals(RECORDS) == TOTALS


def test_the_worker_lists_a_sessions_traces_and_sums_their_tokens(tmp_path):
    workdir = session_workdir(tmp_path / "q0000", ("s1", "s2"))
    summary = session_trace_summary(workdir)
    assert [item["session"] for item in summary["trace_files"]] == ["s1", "s2"]
    assert all(item["bytes"] == len(trace_bytes()) and item["path"].endswith(TRACE_NAME)
               for item in summary["trace_files"])
    assert summary["tokens"] == {key: 2 * value for key, value in TOTALS.items()}


def test_the_summary_finds_the_trace_where_dsh_really_writes_it(tmp_path):
    """The layout, pinned on its own.

    ``session_trace_summary`` globbed one level under ``sessions/``, so it
    never matched ``sessions/<cwd>/<session>/session.v3.jsonl.zstd`` and every
    row came back ``trace_files: []``, ``tokens: null`` with an empty
    ``retention.json`` -- aisle-pka-smoke-20261117d\'s reference evaluation
    (two completed sessions, two 3600 s timeouts) and
    aisle-color001-gen5-20261117a gen0 (eight sessions, all ok).
    """
    workdir = tmp_path / "q0000"
    path = trace_path(workdir)
    path.parent.mkdir(parents=True)
    path.write_bytes(trace_bytes())
    summary = session_trace_summary(workdir)
    assert [item["path"] for item in summary["trace_files"]] == [str(path)]
    # The session is the directory DSH named for it, not the cwd above it.
    assert summary["trace_files"][0]["session"] == "s1"
    assert summary["tokens"] == TOTALS


def test_a_session_without_a_trace_has_no_tokens_and_a_bad_trace_does_not_fail(tmp_path):
    assert session_trace_summary(tmp_path / "empty") == {"trace_files": [], "tokens": None}
    path = trace_path(tmp_path / "bad", "s")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not zstd")
    summary = session_trace_summary(tmp_path / "bad")
    assert summary["tokens"] is None and summary["tokens_error"]
    assert len(summary["trace_files"]) == 1


class LeaseFiles:
    """A lease whose files are a directory; ``get`` copies one out like the gateway does."""

    def __init__(self, root: Path, store: Path):
        self.root, self.store, self.gets, self.released = root, store, [], []
        self.store.mkdir(parents=True, exist_ok=True)

    def get(self, lease, src):
        assert not self.released, "a trace was pulled after the lease was released"
        self.gets.append(src)
        source = Path(src)
        if not source.is_file():
            raise FileNotFoundError(src)
        target = self.store / str(len(self.gets))
        target.write_bytes(source.read_bytes())
        return target

    def release(self, lease):
        self.released.append(lease)


def rows_for(root: Path, names):
    rows = []
    for index, name in enumerate(names):
        workdir = session_workdir(root / f"q{index:04d}")
        rows.append({"id": name, "status": "ok", **session_trace_summary(workdir)})
    return rows


def test_traces_are_kept_per_instance_under_the_size_cap(tmp_path):
    rows = rows_for(tmp_path / "lease", ["a", "b", "c"])
    size = len(trace_bytes())
    compute = LeaseFiles(tmp_path / "lease", tmp_path / "store")
    record = retain_session_traces(compute, "L1", rows, tmp_path / "run/sessions", max_bytes=2 * size,
                                   resolve=lambda ref: ref)
    assert [item["instance"] for item in record["kept"]] == ["a", "b"]
    assert [item["instance"] for item in record["skipped"]] == ["c"] and record["skipped"][0]["reason"] == "size_cap"
    assert record["kept_bytes"] == 2 * size and record["max_bytes"] == 2 * size
    for name in ("a", "b"):
        kept = tmp_path / "run/sessions" / name / "s1" / TRACE_NAME
        assert kept.read_bytes() == trace_bytes()
    assert not (tmp_path / "run/sessions/c").exists()
    assert json.loads((tmp_path / "run/sessions/retention.json").read_text()) == record


def test_a_zero_cap_keeps_nothing_and_a_failed_copy_does_not_fail_the_evaluation(tmp_path):
    rows = rows_for(tmp_path / "lease", ["a"])
    compute = LeaseFiles(tmp_path / "lease", tmp_path / "store")
    assert retain_session_traces(compute, "L1", rows, tmp_path / "none", max_bytes=0,
                                 resolve=lambda ref: ref)["kept"] == []
    assert compute.gets == []
    rows[0]["trace_files"][0]["path"] = str(tmp_path / "gone" / "s1" / TRACE_NAME)
    record = retain_session_traces(compute, "L1", rows, tmp_path / "failed", max_bytes=10 ** 9,
                                   resolve=lambda ref: ref)
    assert record["kept"] == [] and record["failed"][0]["reason"] == "FileNotFoundError"


def test_only_session_traces_are_pulled_and_instance_names_stay_inside(tmp_path):
    rows = rows_for(tmp_path / "lease", ["../escape"])
    rows.append({"id": "x", "trace_files": [{"path": "/etc/passwd", "session": "s", "bytes": 10}]})
    compute = LeaseFiles(tmp_path / "lease", tmp_path / "store")
    record = retain_session_traces(compute, "L1", rows, tmp_path / "run/sessions", max_bytes=10 ** 9,
                                   resolve=lambda ref: ref)
    assert "/etc/passwd" not in compute.gets and record["failed"][0]["reason"] == "not_a_session_trace"
    kept = Path(tmp_path / "run/sessions" / record["kept"][0]["path"]).resolve()
    assert kept.is_relative_to((tmp_path / "run/sessions").resolve())


def test_the_receipt_records_per_session_tokens_and_their_sum():
    rows = [{"id": "a", "tokens": TOTALS}, {"id": "b", "tokens": None}, {"id": "c", "tokens": TOTALS}]
    receipt = token_receipt(rows)
    assert receipt["sessions"] == {"a": TOTALS, "b": None, "c": TOTALS}
    assert receipt["total"] == {key: 2 * value for key, value in TOTALS.items()}
    assert receipt["sessions_counted"] == 2


def test_the_cap_is_bytes_and_defaults_to_256_mib():
    assert DEFAULT_SESSION_TRACE_MAX_BYTES == 256 * 1024 * 1024
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError):
            evidence.parse_trace_cap(bad)


def test_the_worker_row_carries_the_traces_and_tokens(tmp_path, monkeypatch, capsys):
    import multivac_rsi.runner.engines as engines
    from multivac_rsi_evals_harness_support import dsh_harness_worker

    class FakeDsh:
        def start(self, *, workdir, config):
            self.workdir = workdir

        def run_turn(self, prompt, *, session_id=None):
            session_workdir(self.workdir)
            return SimpleNamespace(status="ok", error=None, messages=(
                SimpleNamespace(role="assistant", content="FINAL: B", meta={"finish_reason": "stop"}),))

        def stop(self):
            pass

    monkeypatch.setattr(engines, "DshHarness", FakeDsh)
    harness = tmp_path / "harness"
    (harness / "skills").mkdir(parents=True)
    (harness / "AGENTS.md").write_text("x")
    (tmp_path / "questions.json").write_text(json.dumps([{"id": "q1", "prompt": "?"}]))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"harness": str(harness), "questions": str(tmp_path / "questions.json"),
                                  "workroot": str(tmp_path / "sessions"), "driver": {"kind": "local_serve"}}))
    assert dsh_harness_worker.main(["--session", str(config), "0"]) == 0
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert row["tokens"] == TOTALS
    assert row["trace_files"][0]["path"] == str(trace_path(tmp_path / "sessions/q0000"))



@pytest.mark.parametrize("outcome", ["timeout", "exit"])
def test_a_session_that_timed_out_or_died_still_lists_its_traces(tmp_path, monkeypatch, outcome):
    """The sessions that never return a row are the ones whose traces matter most."""
    import subprocess
    from multivac_rsi_evals_harness_support import dsh_harness_worker

    (tmp_path / "questions.json").write_text(json.dumps([{"id": "q1", "prompt": "?"}]))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"harness": str(tmp_path / "harness"), "questions": str(tmp_path / "questions.json"),
                                  "workroot": str(tmp_path / "sessions"), "driver": {"kind": "local_serve"},
                                  "session_timeout_s": 1, "concurrency": 1,
                                  "output": str(tmp_path / "out/rows.jsonl")}))
    monkeypatch.setattr(dsh_harness_worker, "_warm_cache", lambda config_path: True)

    def fake_run(argv, **kwargs):
        session_workdir(tmp_path / "sessions/q0000")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))
        return SimpleNamespace(returncode=9, stdout="", stderr="killed")

    monkeypatch.setattr(dsh_harness_worker.subprocess, "run", fake_run)
    assert dsh_harness_worker._run(config) == 0
    row = json.loads((tmp_path / "out/rows.jsonl").read_text().splitlines()[0])
    assert row["status"] == ("timeout" if outcome == "timeout" else "error")
    assert row["trace_files"][0]["path"] == str(trace_path(tmp_path / "sessions/q0000"))
    assert row["tokens"] == TOTALS

# ------------------------------------------------------------- the GPQA path

def test_the_gpqa_harness_keeps_traces_before_release_and_records_tokens(tmp_path, monkeypatch):
    from test_gpqa_harness_evaluation import FakeCompute, _harness, _host, _profile, PROTOCOL
    import multivac_rsi.agent_cpu as agent_cpu
    import multivac_rsi.compute.readiness as readiness
    import contextlib
    from multivac_rsi_evals_rsibench.rsibench_gpqa_evaluation import GpqaEvaluationAdapter
    from multivac_rsi_evals_rsibench.rsibench_gpqa_harness import GpqaHarnessScorer
    monkeypatch.setattr(agent_cpu, "stage_platform_runtime", lambda compute, lease, root, packages=(): {"PYTHONPATH": "/rt"})
    monkeypatch.setattr(readiness, "wait_compute_ready", lambda compute, lease, deadline: None)

    profile = _profile()
    gold = [item.answer for item in profile.items]
    lease_root = tmp_path / "lease"

    class TracingCompute(FakeCompute):
        def connect_exec(self, lease, argv, timeout_s=60):
            result = super().connect_exec(lease, argv, timeout_s)
            out = self.tmp / "answers.jsonl"
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            for index, row in enumerate(rows):
                row.update(session_trace_summary(session_workdir(lease_root / f"q{index:04d}")))
            out.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return result

        def get(self, lease, src):
            assert not self.released, "a trace was pulled after the lease was released"
            if src == "/job/out/answers.jsonl":
                return super().get(lease, src)
            return Path(src)

    compute = TracingCompute(tmp_path, profile, [f"FINAL: {letter}" for letter in gold])
    host = _host(tmp_path, compute)
    (host.run_dir / "heval").mkdir(parents=True)
    scorer = GpqaHarnessScorer(host, image="img@sha256:" + "0" * 64, runtime_source_root=tmp_path,
                               service="configured-driver", protocol=PROTOCOL, session_trace_max_bytes=10 ** 9)

    @contextlib.contextmanager
    def driver(self):
        yield {"base_url": "http://10.0.0.4:4321/v1", "model": "m"}, {}, None
    monkeypatch.setattr(GpqaHarnessScorer, "_session_driver", driver)

    adapter = GpqaEvaluationAdapter(scorer, profile, "fp", baseline_score=0.0)
    run_dir = host.run_dir / "heval/evaluation_runs/att-1"
    run_dir.mkdir(parents=True)
    receipt = adapter.score(_harness(tmp_path / "frozen"), {"split": profile.official_eval.dataset_order,
                                                            "execution_context": {}}, run_dir=run_dir)
    assert compute.released == ["L1"]
    for item in profile.items:
        assert (run_dir / "sessions" / item.id / "s1" / TRACE_NAME).read_bytes() == trace_bytes()
    tokens = receipt.metadata["session_tokens"]
    assert tokens["sessions"] == {item.id: TOTALS for item in profile.items}
    assert tokens["total"]["output_tokens"] == TOTALS["output_tokens"] * len(profile.items)
    # The cap is kept out of the protocol, so it does not move the fingerprint.
    assert "session_trace_max_bytes" not in scorer.protocol


# ------------------------------------------------------ the checked-plan path

def test_the_plan_harness_keeps_traces_before_release(tmp_path, monkeypatch):
    from test_gpqa_harness_evaluation import FakeCompute
    import multivac_rsi.agent_cpu as agent_cpu
    import multivac_rsi.compute.readiness as readiness
    from multivac_rsi_evals_solvers.plan_harness_backend import PlanHarnessScorer
    monkeypatch.setattr(agent_cpu, "stage_platform_runtime", lambda compute, lease, root, packages=(): {"PYTHONPATH": "/rt"})
    monkeypatch.setattr(readiness, "wait_compute_ready", lambda compute, lease, deadline: None)
    lease_root = tmp_path / "lease"
    ids = ["b", "c"]

    class TracingCompute(FakeCompute):
        def connect_exec(self, lease, argv, timeout_s=60):
            questions = json.loads(self.puts["/job/questions.json"])
            rows = [{"id": q["id"], "status": "ok", "final": "```json\n[1]\n```",
                     **session_trace_summary(session_workdir(lease_root / f"q{i:04d}"))}
                    for i, q in enumerate(questions)]
            (self.tmp / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            return SimpleNamespace(exit_code=0, timed_out=False, stdout="", stderr="")

        def get(self, lease, src):
            assert not self.released, "a trace was pulled after the lease was released"
            return self.tmp / "answers.jsonl" if src == "/job/out/answers.jsonl" else Path(src)

    compute = TracingCompute(tmp_path, None, [])
    for name in ids:
        (tmp_path / "splits/validation" / name).mkdir(parents=True)
    scorer = PlanHarnessScorer.__new__(PlanHarnessScorer)
    scorer.host = SimpleNamespace(host_compute=lambda: compute, artifacts=SimpleNamespace(resolve=lambda ref: Path(ref)))
    scorer.protocol, scorer.brief, scorer.channels, scorer.sources = {"prompt_files": []}, "brief", [], {}
    scorer.splits_root, scorer.runtime_source_root = tmp_path / "splits", tmp_path
    scorer.session = {"worker_image": "img", "execution_timeout_s": 600, "cpu": 1, "mem_gb": 1, "queue_timeout_s": 60,
                      "concurrency": 2, "session_timeout_s": 60, "environment": {}, "python": "python3",
                      "image_input": False}
    scorer.session_trace_max_bytes = len(trace_bytes())  # room for one session's trace
    run_dir = tmp_path / "heval/evaluation_runs/att-2"
    run_dir.mkdir(parents=True)
    rows = scorer._sessions(tmp_path / "harness", "validation", ids, run_dir,
                            {"base_url": "http://10.0.0.5:4321/v1"}, {}, None)
    assert compute.released == ["L1"] and [row["id"] for row in rows] == ids
    assert (run_dir / "sessions/b/s1" / TRACE_NAME).is_file()
    assert not (run_dir / "sessions/c").exists()
    retention = json.loads((run_dir / "sessions/retention.json").read_text())
    assert [item["instance"] for item in retention["skipped"]] == ["c"]
    assert token_receipt(rows)["total"]["model_calls"] == 2 * TOTALS["model_calls"]


@pytest.mark.skipif(__import__("os").name != "posix", reason="the packed plan program is a POSIX shell script")
def test_the_plan_harness_receipt_records_session_tokens(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
    from multivac_rsi_evals_solvers import plan_harness_backend as backend_module
    from test_plan_harness_evaluation import bound, harness, plugin

    def sessions(self, candidate, split, ids, run_dir, driver, environment, credential):
        # The worker's own summary of a real-layout workdir, as the lease
        # returns it; the adapter then writes these rows to sessions.jsonl.
        return [{"id": name, "status": "ok", "final": "```json\n[3]\n```",
                 **session_trace_summary(session_workdir(tmp_path / "lease" / name))} for name in ids]

    @contextmanager
    def driver(self):
        yield {"base_url": "http://managed.invalid/v1"}, {}, None

    evaluation = plugin(tmp_path, session_trace_max_bytes=1024)
    assert evaluation.session_trace_max_bytes == 1024
    target, _facts, _stage, registry = bound(tmp_path, evaluation)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", driver)
    candidate = harness(tmp_path / "frozen/candidate")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/v")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        metadata = runner.receipt(handle).metadata
        assert metadata["session_tokens"]["sessions"] == {"b": TOTALS, "c": TOTALS}
        assert metadata["session_tokens"]["total"]["input_tokens"] == 2 * TOTALS["input_tokens"]
        # aisle-color001-gen5-20261117a gen0: every row said trace_files []
        # and tokens null although all eight sessions ended ok.
        rows = [json.loads(line) for line
                in (tmp_path / "eval/v/sessions.jsonl").read_text().splitlines() if line]
        assert [row["id"] for row in rows] == ["b", "c"]
        for row in rows:
            assert row["tokens"] == TOTALS
            assert [item["session"] for item in row["trace_files"]] == ["s1"]
            assert row["trace_files"][0]["bytes"] == len(trace_bytes())
        assert evaluation.scorer.session_trace_max_bytes == 1024
    finally:
        runner.close()
        evaluation.close(None)
