"""checked-plan-harness: ``max_parallel_evaluations`` runs submitted evaluations side by side.

A formal AISLE run makes 20-50 attempts, and with one evaluation at a time each
waits for the last (8 sessions, two at once, an hour each: about an hour per
attempt). Harbor already runs ``max_parallel_evaluations`` at once; this is the
same option here. Each evaluation keeps its own run directory, its own Driver
scope and its own sessions; the default, 1, runs them one after another as
before; the scores are the same at any setting.

The sessions are canned (the reply depends on the candidate's ``AGENTS.md``);
plans, the checker leases, the metrics and the receipts are real.
"""
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi_evals_solvers import plan_harness_backend as backend_module
from test_plan_harness_evaluation import bound, harness, plugin

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")

#: Two candidates whose sessions answer differently, and what the checker makes of them.
REPLIES = {"Largest values first.": {"b": "```json\n[3]\n```", "c": "```json\n[0, 1, 2, 3]\n```"},
           "Take everything.": {"c": "```json\n[0, 1, 2, 3]\n```"}}
METRICS = {"Largest values first.": {"mean_items": 2.5, "feasible_rate": 1.0, "solved": 2.0},
           "Take everything.": {"mean_items": 51.5, "feasible_rate": 0.5, "solved": 1.0}}


class Sessions:
    """Stand-in for the session lease and the Driver proxy, recording who ran with what, and when."""

    def __init__(self, barrier=None):
        self.barrier, self.lock, self.active, self.peak, self.events = barrier, threading.Lock(), 0, 0, []
        self.scopes = threading.local()

    def install(self, monkeypatch):
        recorder = self

        def sessions(scorer, candidate, split, ids, run_dir, driver, environment, credential):
            text = (Path(candidate) / "AGENTS.md").read_text()
            with recorder.lock:
                recorder.active += 1
                recorder.peak = max(recorder.peak, recorder.active)
                recorder.events.append(("start", text, str(run_dir), environment["scope"],
                                        recorder.scopes.opened))
            try:
                if recorder.barrier is not None:
                    recorder.barrier.wait()  # both evaluations are in their sessions at once
                else:
                    time.sleep(0.5)
            finally:
                with recorder.lock:
                    recorder.active -= 1
                    recorder.events.append(("end", text, str(run_dir), environment["scope"], None))
            return [{"id": name, "status": "ok", "final": REPLIES[text].get(name, "I could not decide."),
                     "scope": environment["scope"]} for name in ids]

        @contextmanager
        def driver(scorer):
            scope = uuid.uuid4().hex  # a fresh proxy scope per evaluation, as DriverStreamProxy has
            recorder.scopes.opened = scope
            yield {"base_url": "http://managed.invalid/v1"}, {"scope": scope}, None

        monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", sessions)
        monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", driver)


def two_evaluations(tmp_path, monkeypatch, recorder, **options):
    """Submit two candidates back to back on one backend; their receipts and run directories."""
    evaluation = plugin(tmp_path, **options)
    target, _facts, _stage, registry = bound(tmp_path, evaluation)
    recorder.install(monkeypatch)
    candidates = {text: harness(tmp_path / "frozen" / str(index), text) for index, text in enumerate(REPLIES)}
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        handles = {}
        for index, (text, candidate) in enumerate(candidates.items()):
            configured = {**target, "split": "validation",
                          "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
            handles[text] = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval" / str(index))
        receipts = {}
        for text, handle in handles.items():
            status = runner.wait(handle, timeout_s=120)
            assert status.state == "completed", status.error
            receipts[text] = runner.receipt(handle)
    finally:
        runner.close()
        evaluation.close(None)
    return target, receipts, {text: handle.run_dir for text, handle in handles.items()}


def test_parallel_evaluations_overlap_and_keep_their_own_directories_and_sessions(tmp_path, monkeypatch):
    recorder = Sessions(barrier=threading.Barrier(2, timeout=60))
    _target, receipts, run_dirs = two_evaluations(tmp_path, monkeypatch, recorder, max_parallel_evaluations=2)
    assert recorder.peak == 2
    starts = [event for event in recorder.events if event[0] == "start"]
    # Each evaluation's sessions ran under the Driver scope its own call opened, and no other.
    assert all(scope == opened for _, _, _, scope, opened in starts)
    assert len({scope for _, _, _, scope, _ in starts}) == 2
    for text, run_dir in run_dirs.items():
        assert dict(receipts[text].metrics) == METRICS[text]
        assert [str(run_dir)] == [where for _, said, where, _, _ in starts if said == text]
        rows = [json.loads(line) for line in (run_dir / "sessions.jsonl").read_text().splitlines()]
        assert [row["final"] for row in rows] == [REPLIES[text].get(name, "I could not decide.") for name in "bc"]
        assert len({row["scope"] for row in rows}) == 1
        plans = {path.name: path.read_text() for path in (run_dir / "plans_program/plans").iterdir()}
        assert sorted(plans) == sorted(name + ".json" for name in REPLIES[text])
        summary = json.loads((run_dir / "plan_harness.json").read_text())
        assert summary["plans_extracted"] == len(REPLIES[text])
        assert (run_dir / "checker/private_instance_results.json").is_file()
    scopes = {text: json.loads((run_dirs[text] / "sessions.jsonl").read_text().splitlines()[0])["scope"]
              for text in run_dirs}
    assert len(set(scopes.values())) == 2


def test_the_default_runs_one_evaluation_after_another_as_before(tmp_path, monkeypatch):
    recorder = Sessions()
    target, receipts, _run_dirs = two_evaluations(tmp_path, monkeypatch, recorder)
    assert recorder.peak == 1
    assert [(kind, text) for kind, text, *_ in recorder.events] == [
        ("start", "Largest values first."), ("end", "Largest values first."),
        ("start", "Take everything."), ("end", "Take everything.")]
    for text, receipt in receipts.items():
        assert dict(receipt.metrics) == METRICS[text]
    # The option is not part of the evaluation identity: same fingerprint, same protocol.
    (tmp_path / "other").mkdir()
    parallel = plugin(tmp_path / "other", max_parallel_evaluations=4)
    other, *_ = bound(tmp_path / "other", parallel)
    try:
        assert other["evaluator_runtime"]["fingerprint"] == target["evaluator_runtime"]["fingerprint"]
    finally:
        parallel.close(None)


def test_one_evaluation_declares_its_session_lease_and_the_plugin_how_many_run_at_once(tmp_path):
    from multivac_rsi import launch_readiness
    for parallel in (1, 3):
        evaluation = plugin(tmp_path, max_parallel_evaluations=parallel)
        lease, = evaluation.required_gpu_leases()
        assert lease["gpu"] == 0 and lease["role"] == "env" and set(lease) == {"gpu", "role", "label"}
        assert launch_readiness.declared_parallel_evaluations("p", evaluation) == parallel


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2", None])
def test_max_parallel_evaluations_is_a_positive_integer(tmp_path, value):
    with pytest.raises(ValueError, match="max_parallel_evaluations"):
        plugin(tmp_path, max_parallel_evaluations=value)
