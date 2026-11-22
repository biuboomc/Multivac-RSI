"""A loop's staged candidate is what the evaluator runs, and a reference-like result says so.

Suspected on tasr26 (rsihub run 20261115c): the three loop candidates staged at
``workspace/rsihub-candidate`` scored exactly the reference -- same output
digest, same value on all 12 instances -- and were read as the platform
evaluating the unchanged baseline in their place. It was not. The receipt's
candidate digest equals the frozen ``rsihub-candidate`` tree; the 566-line
``igp.py`` ran for 436 s against the baseline's 0.9 s; and run offline, at
``rsihub-candidate/`` or at ``solver/`` alike, it wrote zero segment-routing
paths -- its own local search found no improving move and fell back to IGP.

So these tests pin the path that worked, in that run's layout (a part
directory with ``run.sh`` that execs a sibling program, one file of it
rewritten, the whole part staged under a name that is not the part's), and
the journal note that now makes "new content, reference behaviour" visible.
"""
import os
import shutil
import time

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi.loop_operations.part_edit import stage_candidate
from multivac_rsi.monitor import payload_digest
from tests.test_solver_checker_evaluation import FIRST, GREEDY, bound, plugin

posix = pytest.mark.skipif(os.name != "posix", reason="the solver entrypoint is a POSIX shell script")

#: tasr26's entrypoint shape: the program is found next to ``run.sh``, so a
#: staged copy under any name runs its own program and never the part's.
RUN_SH = '#!/bin/sh\nexec python3 "$(dirname "$0")/solve.py" "$1" "$2"\n'
#: New content, the baseline's behaviour: what all three tasr26 loop candidates were.
SAME_BEHAVIOUR = FIRST.replace("import json, sys", "import json, sys  # rewritten, same moves")


def part(root):
    solver = root / "solver"
    solver.mkdir(parents=True)
    (solver / "run.sh").write_text(RUN_SH)
    (solver / "solve.py").write_text(FIRST)
    return solver


def evaluation(tmp_path):
    configured = plugin(tmp_path, solver={"argv": ["sh", "{solver}/run.sh", "{instance}", "{output}"],
                                          "time_limit_s": 20, "output": "picked.json"})
    target, _, _, registry = bound(tmp_path, configured)
    return configured, {**target, "baseline": {"reference_id": "baseline"}}, registry


@posix
def test_a_staged_loop_candidate_is_the_program_the_evaluator_runs(tmp_path):
    configured, target, registry = evaluation(tmp_path)
    workspace = tmp_path / "workspace"
    source = part(workspace)
    staged = workspace / stage_candidate({"workspace": str(workspace)}, source, "solve.py",
                                         GREEDY, "rsihub-candidate")
    assert (staged / "run.sh").read_text() == RUN_SH
    assert (staged / "solve.py").read_text() == GREEDY
    assert (source / "solve.py").read_text() == FIRST
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        def score(path, label):
            digest = configured.candidate_digest(path)
            handle = backend.evaluate(path, {**target, "execution_context": {"candidate_sha256": digest}},
                                      run_dir=tmp_path / "eval" / label)
            assert backend.wait(handle, timeout_s=60).state == "completed"
            receipt = backend.receipt(handle)
            # What was executed is what was submitted, in the receipt itself.
            assert receipt.model_fingerprint == digest == payload_digest(
                kind="solver_program", answers={}, path=path)
            return dict(receipt.metrics), receipt.metadata["output_artifact_sha256"]

        baseline = score(source, "baseline")
        candidate = score(staged, "rsihub-candidate")
        moved = tmp_path / "moved" / "solver"
        shutil.copytree(staged, moved)
        at_part_name = score(moved, "at-solver")
        assert baseline[0] == {"mean_gap": pytest.approx(0.5), "feasible_rate": 1.0}
        assert candidate[0] == at_part_name[0] == {"mean_gap": 0.0, "feasible_rate": 1.0}
        assert candidate[1] == at_part_name[1] != baseline[1]
    finally:
        backend.close()
        configured.close(None)


def _broker(tmp_path, target, registry):
    backend = evaluation_backend_from_config(target, registry=registry)
    broker = EvalBroker.open(None, workroot=tmp_path / "work", run_dir=tmp_path / "heval",
                             evaluation_backend=backend, evaluation_target=target,
                             artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    notes = []
    note = broker.monitor.note_gate

    def recording(op, **fields):
        notes.append((op, fields))
        note(op, **fields)
    broker.monitor.note_gate = recording
    return broker, notes


def _settle(broker, attempt_id, timeout_s=60):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = broker.attempt_status({"attempt_id": attempt_id})["status"]
        if status not in {"pending", "running", "queued"}:
            return status
        time.sleep(0.2)
    raise AssertionError("evaluation did not finish")


@posix
def test_a_candidate_that_behaves_as_the_reference_is_journalled_as_such(tmp_path):
    configured, target, registry = evaluation(tmp_path)
    broker, notes = _broker(tmp_path, target, registry)
    try:
        source = part(broker.workroot)
        broker.bind_reference("baseline", source)
        ack = broker.submit_reference({"reference_id": "baseline"})
        assert _settle(broker, ack["attempt_id"]) == "completed"
        call = {"workspace": str(broker.workroot)}
        results = {}
        for text, name in ((SAME_BEHAVIOUR, "rsihub-candidate"), (GREEDY, "rsihub-candidate-2")):
            stage_candidate(call, source, "solve.py", text, name)
            ack = broker.submit_attempt({"kind": "solver_program", "path": name, "async": True,
                                         "rationale": "loop candidate", "changed_surface": "solver"})
            assert _settle(broker, ack["attempt_id"]) == "completed"
            results[name] = ack["attempt_id"]
        matched = [fields for op, fields in notes if op == "candidate_matches_reference"]
        # Only the one that behaved as the baseline, and as behaviour -- its content is new.
        assert len(matched) == 1
        assert matched[0]["attempt_id"] == results["rsihub-candidate"]
        assert matched[0]["output_same_as"] == ["baseline"]
        assert matched[0]["content_same_as"] is None
    finally:
        broker.close()
        configured.close(None)
