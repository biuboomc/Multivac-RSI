"""The run's own final/sealed measurement is issued by the evaluation module.

Two paths used to write the official receipt trees without coming through
:class:`~multivac_rsi.eval_broker.EvalBroker`: ``task_setups/configured.py``'s
``finalize`` (every configured task's ``final_evaluation/``) and
``multivac_rsi_evals_ai4ai/ai4ai.py``'s Formal phase (``formal_evaluation/``). Each
called the evaluation backend directly, so the numbers a run published had no
attempt id, no Monitor submission check, no digest audit and no place in any
count -- and the ``candidate_sha256`` ``finalize`` wrote into the receipt was
compared by nothing, because the only comparison lived in the Broker.

These tests hold the two halves of the fix: that neither path can write an
official receipt tree without a broker submission, and that the submission
refuses a candidate whose content is not the one the gate recorded.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.eval_broker import DesignatedCandidate, EvalBroker, EvalBrokerError
from multivac_rsi.eval_levels import OFFICIAL_RECEIPT_ROOTS, PROBE_LEVEL
from multivac_rsi.evaluation_backend import API_VERSION, EvaluationCapabilities, ThreadedEvaluationBackend
from multivac_rsi.monitor import Monitor, TrajectoryJournal, payload_digest

SRC = Path(__file__).parents[1] / "src/multivac_rsi"
ROOT = Path(__file__).parents[1]
KIND = "code"
NAME = "final-protocol-double"


# --------------------------------------------------------------------------
# "nothing writes an official receipt tree except through the Broker"
# --------------------------------------------------------------------------
def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{path.name} has no function {name!r}")


def _attribute_calls(node: ast.AST) -> dict[str, list[ast.Call]]:
    out: dict[str, list[ast.Call]] = {}
    for item in ast.walk(node):
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute):
            out.setdefault(item.func.attr, []).append(item)
    return out


FINAL_PATHS = ((SRC / "task_setups/configured.py", "finalize"),
               (ROOT / "plugins/multivac-rsi-evals-ai4ai/src/multivac_rsi_evals_ai4ai/ai4ai.py", "final"))


@pytest.mark.parametrize("path, function", FINAL_PATHS, ids=lambda value: getattr(value, "stem", value))
def test_a_final_protocol_measures_through_a_broker_submission(path, function):
    calls = _attribute_calls(_function(path, function))
    assert "submit_attempt" in calls, (
        f"{path.name}:{function} publishes a final measurement and issues no broker "
        "submission for it")
    assert "evaluate" not in calls, (
        f"{path.name}:{function} calls an evaluation backend directly; a final measurement "
        "goes through EvalBroker.submit_attempt so that it gets an attempt id, the Monitor's "
        "checks, the digest audit and a place in the count")


def test_the_broker_is_the_only_module_that_hands_an_evaluator_a_receipt_directory():
    """A direct ``evaluate(..., run_dir=...)`` is how a receipt tree gets written.

    ``evaluation_group.py`` is the one legitimate other caller: it composes
    component evaluations *inside* the run directory a broker submission
    already gave it, so it never chooses an official root of its own. Anything
    else appearing here is a second writer of the official trees, which is the
    defect this release item closed -- it is meant to fail until someone can
    say why a new one is not one.
    """
    from multivac_rsi.plugin_trees import import_roots
    writers = set()
    # The evaluation plugin distributions are read too: moving code out of the
    # core does not stop it from writing an official tree.
    for root in (SRC, *import_roots(ROOT)):
        for path in sorted(root.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "evaluate"
                        and any(word.arg == "run_dir" for word in node.keywords)):
                    writers.add(path.relative_to(root).as_posix())
    assert writers == {"eval_broker.py", "evaluation_group.py"}, writers


def test_an_unbilled_level_has_no_official_receipt_root_to_write_to():
    for root in OFFICIAL_RECEIPT_ROOTS:
        assert PROBE_LEVEL.receipt_root != root


# --------------------------------------------------------------------------
# the designated submission itself
# --------------------------------------------------------------------------
def _backend(metrics=None, *, fingerprint=None):
    class Adapter:
        def score(self, candidate, target, *, run_dir):
            context = target["execution_context"]
            Path(run_dir, "scored.json").write_text(
                json.dumps({"candidate": str(candidate),
                            # What the evaluator was told this measurement is
                            # paired with, which is how a test sees it at all.
                            **({"paired_reference": context["paired_reference"]}
                               if "paired_reference" in context else {})}) + "\n", encoding="utf-8")
            return EvaluationReceipt(
                adapter=NAME, evaluator_fingerprint=fingerprint,
                model_fingerprint=(target["execution_context"]["candidate_sha256"]
                                   if fingerprint is None else fingerprint),
                metrics=dict(metrics or {"score": 0.75}),
                metadata={"split": target.get("split")})

    return ThreadedEvaluationBackend(
        lambda target: Adapter(),
        EvaluationCapabilities(name=NAME, modalities=frozenset({"program"}),
                               candidate_kinds=frozenset({KIND})))


def _target(**extra):
    return {"config_id": "final-double", "modality": "program", "candidate_kind": KIND,
            "feedback": "none", "split": "test", "backend_api_version": API_VERSION,
            "metrics": [{"id": "score", "direction": "maximize"}], **extra}


def _session(tmp_path, *, root="final_evaluation", target=None, journal=True, **open_kwargs):
    receipt_root = tmp_path / "run" / root
    monitor = Monitor(journal=TrajectoryJournal(tmp_path / "run/trajectory.jsonl", render_md=False)
                      if journal else None)
    return EvalBroker.open_final(target or _target(), receipt_root=receipt_root,
                                 evaluation_backend=_backend(), monitor=monitor, **open_kwargs)


def _candidate(tmp_path, text="the candidate that passed the gate"):
    root = tmp_path / "gate/frozen_candidates/att-1"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "solver"
    path.mkdir(exist_ok=True)
    (path / "run.sh").write_text(text, encoding="utf-8")
    return path, payload_digest(kind=KIND, answers={}, path=path)


def _designated(path, digest, **extra):
    return DesignatedCandidate(label="selected", attempt_id="att-1", kind=KIND,
                               source_path=path, recorded_sha256=digest, **extra)


def _retained_receipt(tmp_path, label="selected", root="final_evaluation"):
    """The receipt inside the retained backend state.

    The lifecycle bridge persists ``backend_state.json``; a ``receipt.json``
    beside it is a thing the real adapters write, and this double does not
    pretend to be one.
    """
    state = json.loads((tmp_path / "run" / root / label / "backend_state.json")
                       .read_text(encoding="utf-8"))
    return state["receipt"]


def _journal(tmp_path):
    rows = (tmp_path / "run/trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(row) for row in rows if row.strip()]


def test_a_designated_measurement_is_counted_and_lands_where_every_run_put_it(tmp_path):
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        answer = final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
        status = final.iteration_status()
    finally:
        final.close()
    assert answer["accepted"] is True and answer["status"] == "completed"
    assert answer["metrics"] == {"score": 0.75}
    assert answer["attempt_id"].startswith("fin-")
    assert answer["recorded_sha256"] == digest
    # Counted: one billed call and one completed attempt in the session's history.
    assert (status["billed_calls"], status["completed_attempts"]) == (1, 1)
    # The receipt layout is the one every previous run wrote, so a reader of an
    # older run directory -- artifacts/epfl6-layering-20261102/status.py globs
    # ``final_evaluation/*/receipt.json`` -- needs no compatibility path.
    assert (tmp_path / "run/final_evaluation/selected").is_dir()
    receipt = _retained_receipt(tmp_path)
    assert receipt["metrics"] == {"score": 0.75} and receipt["model_fingerprint"] == digest
    events = {row["event"] for row in _journal(tmp_path)}
    assert {"designated_candidate", "final_evaluation_started",
            "final_evaluation_completed"} <= events


def test_a_candidate_whose_content_is_not_the_recorded_one_is_refused(tmp_path):
    path, digest = _candidate(tmp_path)
    (path / "run.sh").write_text("a different candidate", encoding="utf-8")
    final = _session(tmp_path)
    try:
        with pytest.raises(EvalBrokerError, match="only measure the candidate that passed"):
            final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()
    # Refused before anything was written: the sealed tree stays empty, and the
    # refusal is in the journal with both digests so it can be read back.
    assert not (tmp_path / "run/final_evaluation/selected").exists()
    refusal = [row for row in _journal(tmp_path)
               if row["event"] == "designated_candidate" and row["ok"] is False]
    assert len(refusal) == 1 and refusal[0]["recorded_sha256"] == digest[:16]
    assert refusal[0]["measured_sha256"] != digest[:16]


class _LaxBackend:
    """A lifecycle backend that hands back whatever receipt it is told to.

    The shipped bridge validates a receipt inside its own worker thread, which
    would hide whether the Broker compares the candidate identity itself. It
    does, and this is how that is visible.
    """

    def __init__(self, receipt):
        self._receipt, self._jobs = receipt, {}

    def capabilities(self):
        return EvaluationCapabilities(name="lax-double", modalities=frozenset({"program"}),
                                      candidate_kinds=frozenset({KIND}))

    def evaluate(self, candidate, target, *, run_dir):
        from multivac_rsi.evaluation_backend import EvaluationHandle, EvaluationStatus
        import time
        run = Path(run_dir).resolve()
        run.mkdir(parents=True, exist_ok=True)
        handle = EvaluationHandle("eval-lax", "lax-double", run)
        now = time.time()
        self._jobs[handle.id] = EvaluationStatus(handle, "completed", now, now, now)
        return handle

    def status(self, handle):
        return self._jobs[handle.id]

    def wait(self, handle, *, timeout_s=None):
        return self._jobs[handle.id]

    def cancel(self, handle):
        return self._jobs[handle.id]

    def resume(self, handle):
        return handle

    def receipt(self, handle):
        return self._receipt

    def usage(self, handle):
        return {}


def test_a_receipt_for_a_different_candidate_is_refused(tmp_path):
    """The evaluator's own claim about what it measured is compared too."""
    path, digest = _candidate(tmp_path)
    receipt = EvaluationReceipt(adapter=NAME, evaluator_fingerprint=None,
                                model_fingerprint="f" * 64, metrics={"score": 0.75})
    final = EvalBroker.open_final(_target(), receipt_root=tmp_path / "run/final_evaluation",
                                  evaluation_backend=_LaxBackend(receipt), monitor=Monitor())
    try:
        with pytest.raises(EvalBrokerError, match="did not complete"):
            final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
        # This backend reports a completed evaluation and validates nothing, so
        # the only thing that can have refused the receipt is the Broker's own
        # comparison of the configured candidate identity against what the
        # receipt says it measured. Nothing is counted and no metric is
        # returned: a number the evaluator cannot tie to this candidate is not
        # a measurement of this candidate.
        assert final.iteration_status()["completed_attempts"] == 0
    finally:
        final.close()


def test_the_shipped_bridge_also_rejects_such_a_receipt(tmp_path):
    path, digest = _candidate(tmp_path)
    final = EvalBroker.open_final(_target(), receipt_root=tmp_path / "run/final_evaluation",
                                  evaluation_backend=_backend(fingerprint="f" * 64),
                                  monitor=Monitor())
    try:
        with pytest.raises(EvalBrokerError, match="did not complete"):
            final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()


def test_a_final_session_will_not_overwrite_a_sealed_result(tmp_path):
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()
    second = _session(tmp_path)
    try:
        with pytest.raises(EvalBrokerError, match="already holds evidence"):
            second.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        second.close()


def test_a_resumed_host_adopts_the_retained_final_evaluation(tmp_path):
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        first = final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()
    resumed = _session(tmp_path)
    try:
        again = resumed.submit_attempt({"kind": KIND, "resume": True},
                                       designated=_designated(path, digest))
    finally:
        resumed.close()
    # The same attempt id, the same receipt, no second evaluation: the sealed
    # protocol is the one measurement a run may not repeat.
    assert again["attempt_id"] == first["attempt_id"]
    assert again["metrics"] == first["metrics"]
    assert again["evaluation_handle"] == first["evaluation_handle"]


def test_a_final_session_has_no_workspace_submission_and_no_unbilled_level(tmp_path):
    final = _session(tmp_path)
    try:
        with pytest.raises(EvalBrokerError, match="no Agent workspace"):
            final.submit_attempt({"kind": KIND, "path": "solver"})
    finally:
        final.close()
    with pytest.raises(ValueError, match="probing a sealed set voids the seal"):
        EvalBroker.open(None, workroot=tmp_path / "work",
                        run_dir=tmp_path / "run/formal_evaluation", final_protocol=True,
                        levels=(PROBE_LEVEL,), evaluation_backend=_backend(),
                        evaluation_target=_target(), monitor=Monitor())


def test_a_designated_candidate_is_not_a_gate_submission(tmp_path):
    path, digest = _candidate(tmp_path)
    gate = EvalBroker.open(None, workroot=tmp_path / "work", run_dir=tmp_path / "run/heval",
                           evaluation_backend=_backend(), evaluation_target=_target(split="validation"),
                           monitor=Monitor())
    try:
        with pytest.raises(EvalBrokerError, match="re-bill a candidate that session already scored"):
            gate.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        gate.close()


def test_a_final_session_writes_an_official_receipt_tree_and_nothing_else(tmp_path):
    with pytest.raises(ValueError, match="not one of"):
        _session(tmp_path, root="probe_evaluation")


@pytest.mark.parametrize("key", ["path", "candidates", "attempt_id", "level", "async"])
def test_a_designated_submission_refuses_keys_it_does_not_read(tmp_path, key):
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        with pytest.raises(EvalBrokerError, match="is not read here"):
            final.submit_attempt({"kind": KIND, key: "x"}, designated=_designated(path, digest))
    finally:
        final.close()


def test_the_evaluator_identity_may_differ_from_the_recorded_one(tmp_path):
    """``gpqa_harness`` digests a candidate with the ArtifactStore function.

    Two identities of the same bytes, so the designated candidate carries both:
    the recorded one is recomputed and compared here, the evaluator's is what
    the receipt is validated against.
    """
    from multivac_rsi.artifacts import path_identity
    path, digest = _candidate(tmp_path)
    evaluator_digest = path_identity(path)["sha256"]
    assert evaluator_digest != digest
    final = _session(tmp_path)
    try:
        answer = final.submit_attempt(
            {"kind": KIND}, designated=_designated(path, digest, candidate_sha256=evaluator_digest))
    finally:
        final.close()
    assert answer["candidate_sha256"] == evaluator_digest
    assert answer["recorded_sha256"] == digest
    assert _retained_receipt(tmp_path)["model_fingerprint"] == evaluator_digest


# --------------------------------------------------------------------------
# one candidate under two labels is evaluated once
# --------------------------------------------------------------------------
def _reference(path, digest, label="generation_harness", **extra):
    return DesignatedCandidate(label=label, attempt_id=label, kind=KIND, source_path=path,
                               recorded_sha256=digest, purpose="reference", reference_id=label, **extra)


def test_a_second_label_with_the_same_bytes_reuses_the_first_receipt(tmp_path):
    """WildClawBench run b evaluated ``selected`` and ``generation_harness`` separately (+2.7 h)."""
    from multivac_rsi.eval_levels import SAME_CANDIDATE_FILE
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        first = final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
        second = final.submit_attempt({"kind": KIND}, designated=_reference(path, digest))
        status = final.iteration_status()
        with pytest.raises(EvalBrokerError, match="already measured"):
            final.submit_attempt({"kind": KIND}, designated=_reference(path, digest))
    finally:
        final.close()
    assert (status["billed_calls"], status["completed_attempts"]) == (1, 1)
    assert second["same_candidate_as"] == "selected" and "same_candidate_as" not in first
    assert second["label"] == "generation_harness" and second["source_attempt_id"] == "generation_harness"
    assert (second["metrics"], second["attempt_id"]) == (first["metrics"], first["attempt_id"])
    label_dir = tmp_path / "run/final_evaluation/generation_harness"
    assert [item.name for item in label_dir.iterdir()] == [SAME_CANDIDATE_FILE]
    marker = json.loads((label_dir / SAME_CANDIDATE_FILE).read_text(encoding="utf-8"))
    assert marker["same_candidate_as"] == "selected" and marker["attempt_id"] == first["attempt_id"]
    rows = [row for row in _journal(tmp_path) if row["event"] == "final_evaluation_same_candidate"]
    assert len(rows) == 1 and rows[0]["label"] == "generation_harness" and rows[0]["same_candidate_as"] == "selected"
    assert sum(row["event"] == "final_evaluation_started" for row in _journal(tmp_path)) == 1


def test_a_second_label_with_different_bytes_is_still_measured(tmp_path):
    path, digest = _candidate(tmp_path)
    other_root = tmp_path / "gate/frozen_candidates/ref"
    other_root.mkdir(parents=True)
    other = other_root / "solver"
    other.mkdir()
    (other / "run.sh").write_text("the generation's own harness", encoding="utf-8")
    other_digest = payload_digest(kind=KIND, answers={}, path=other)
    final = _session(tmp_path)
    try:
        final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
        second = final.submit_attempt({"kind": KIND}, designated=_reference(other, other_digest))
        status = final.iteration_status()
    finally:
        final.close()
    assert "same_candidate_as" not in second
    assert (status["billed_calls"], status["completed_attempts"]) == (2, 2)


def test_a_resumed_final_protocol_records_the_same_candidate_again(tmp_path):
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
        final.submit_attempt({"kind": KIND}, designated=_reference(path, digest))
    finally:
        final.close()
    resumed = _session(tmp_path)
    try:
        first = resumed.submit_attempt({"kind": KIND, "resume": True}, designated=_designated(path, digest))
        second = resumed.submit_attempt({"kind": KIND, "resume": True}, designated=_reference(path, digest))
    finally:
        resumed.close()
    assert second["same_candidate_as"] == "selected" and second["metrics"] == first["metrics"]


def test_result_and_receipt_readers_show_both_labels_as_one_measurement(tmp_path):
    from multivac_rsi.eval_levels import SAME_CANDIDATE_FILE
    from multivac_rsi.run_facts import receipts
    from multivac_rsi.run_result import _held_out, _Paths
    run = tmp_path / "run"
    selected = run / "final_evaluation/selected"
    selected.mkdir(parents=True)
    (selected / "receipt.json").write_text(json.dumps(
        {"adapter": NAME, "metrics": {"score": 0.5}, "metadata": {"split": "test"}}), encoding="utf-8")
    reference = run / "final_evaluation/generation_harness"
    reference.mkdir()
    (reference / SAME_CANDIDATE_FILE).write_text(json.dumps({"same_candidate_as": "selected"}), encoding="utf-8")
    held = _held_out(run, {}, _Paths(run))
    assert held["selected"]["metrics"] == {"score": 0.5} and "same_candidate_as" not in held["selected"]
    baseline, = held["baselines"]
    assert baseline["label"] == "generation_harness" and baseline["same_candidate_as"] == "selected"
    assert baseline["receipt"] == "final_evaluation/selected/receipt.json"
    rows = {row["label"]: row for row in receipts(run)}
    assert set(rows) == {"selected", "generation_harness"}
    assert rows["generation_harness"]["same_candidate_as"] == "selected"
    assert rows["generation_harness"]["metrics"] == {"score": 0.5}
    assert "same candidate as selected" in rows["generation_harness"]["where"]


# --------------------------------------------------------------------------
# repeated measurements of one label (final.repeats)
# --------------------------------------------------------------------------
def test_repeats_of_one_label_are_distinct_sealed_measurements(tmp_path):
    """Three repeats are three receipts, three attempts and three billed calls."""
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        answers = [final.submit_attempt({"kind": KIND}, designated=_designated(path, digest, repeat=index))
                   for index in (1, 2, 3)]
        status = final.iteration_status()
    finally:
        final.close()
    assert all(answer["accepted"] and answer["status"] == "completed" for answer in answers)
    # Not adopted from one another: the same-candidate rule is about two
    # labels naming one measurement, not one label measured again on purpose.
    assert not any("same_candidate_as" in answer for answer in answers)
    assert len({answer["attempt_id"] for answer in answers}) == 3
    assert (status["billed_calls"], status["completed_attempts"]) == (3, 3)
    # The first repeat keeps the directory every previous run wrote.
    root = tmp_path / "run/final_evaluation"
    assert sorted(item.name for item in root.iterdir()) == [
        "selected", "selected.repeat-2", "selected.repeat-3"]
    for label in ("selected", "selected.repeat-2", "selected.repeat-3"):
        assert _retained_receipt(tmp_path, label)["model_fingerprint"] == digest


def test_two_labels_at_one_repeat_index_are_still_one_measurement(tmp_path):
    """Repeats multiply the measurements; they do not undo the same-candidate rule."""
    from multivac_rsi.eval_levels import SAME_CANDIDATE_FILE
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        first = final.submit_attempt({"kind": KIND}, designated=_designated(path, digest, repeat=2))
        second = final.submit_attempt({"kind": KIND}, designated=_reference(path, digest, repeat=2))
        status = final.iteration_status()
    finally:
        final.close()
    assert "same_candidate_as" not in first
    assert second["same_candidate_as"] == "selected" and second["metrics"] == first["metrics"]
    # One measurement, so one billed call, and the adopting label leaves a marker.
    assert status["billed_calls"] == 1
    marker = json.loads((tmp_path / "run/final_evaluation/generation_harness.repeat-2"
                         / SAME_CANDIDATE_FILE).read_text(encoding="utf-8"))
    # The marker points at the directory repeat 2 wrote, not at the label,
    # whose own directory holds repeat 1 -- a different measurement.
    assert marker["same_candidate_as"] == "selected" and marker["receipt_dir"] == "selected.repeat-2"


def test_a_repeat_index_outside_its_range_is_refused(tmp_path):
    path, digest = _candidate(tmp_path)
    for bad in (0, -1, 33, True, 1.0, "2"):
        with pytest.raises(ValueError, match="repeat index"):
            _designated(path, digest, repeat=bad)
    # The default is the only measurement, and it says nothing extra about itself.
    assert _designated(path, digest).repeat == 1
    assert _designated(path, digest).receipt_label == "selected"
    assert "repeat" not in _designated(path, digest).identity()
    assert _designated(path, digest, repeat=4).receipt_label == "selected.repeat-4"
    assert _designated(path, digest, repeat=4).identity()["repeat"] == 4


def test_a_repeat_that_adopted_another_label_reads_back_as_that_repeat(tmp_path):
    """The marker's receipt dir is what readers follow, so repeat k reads repeat k."""
    from multivac_rsi.eval_levels import SAME_CANDIDATE_FILE
    from multivac_rsi.run_facts import receipts
    from multivac_rsi.run_result import _held_out, _Paths
    run = tmp_path / "run"
    root = run / "final_evaluation"
    for name, score in (("selected", 0.5), ("selected.repeat-2", 0.9)):
        (root / name).mkdir(parents=True)
        (root / name / "receipt.json").write_text(json.dumps(
            {"adapter": NAME, "metrics": {"score": score}, "metadata": {"split": "test"}}), encoding="utf-8")
    (root / "generation_harness").mkdir()
    (root / "generation_harness" / "receipt.json").write_text(json.dumps(
        {"adapter": NAME, "metrics": {"score": 0.4}, "metadata": {"split": "test"}}), encoding="utf-8")
    (root / "generation_harness.repeat-2").mkdir()
    (root / "generation_harness.repeat-2" / SAME_CANDIDATE_FILE).write_text(json.dumps(
        {"same_candidate_as": "selected", "receipt_dir": "selected.repeat-2"}), encoding="utf-8")
    # The reader follows the directory, so the adopting repeat carries repeat
    # 2's number (0.9), not repeat 1's (0.5).
    rows = {row["label"]: row for row in receipts(run)}
    assert rows["generation_harness.repeat-2"]["metrics"] == {"score": 0.9}
    assert "same candidate as selected" in rows["generation_harness.repeat-2"]["where"]
    held = _held_out(run, {}, _Paths(run))
    reference, = held["baselines"]
    assert reference["label"] == "generation_harness"
    # Its two measurements are its own repeat 1 and the repeat it adopted.
    assert reference["repeat_metrics"] == [{"score": 0.4}, {"score": 0.9}]
    assert reference["repeat_receipts"] == ["final_evaluation/generation_harness/receipt.json",
                                            "final_evaluation/selected.repeat-2/receipt.json"]
    # A marker written before the receipt dir was recorded (an older run) still
    # resolves to the label's own directory, as it always did.
    (root / "generation_harness.repeat-2" / SAME_CANDIDATE_FILE).write_text(json.dumps(
        {"same_candidate_as": "selected"}), encoding="utf-8")
    rows = {row["label"]: row for row in receipts(run)}
    assert rows["generation_harness.repeat-2"]["metrics"] == {"score": 0.5}


def test_a_repeated_label_reads_back_as_the_mean_with_every_repeat_beside_it(tmp_path):
    """What the run acted on is the mean; the repeats are the evidence for it."""
    from multivac_rsi.run_result import _held_out, _Paths
    run = tmp_path / "run"
    root = run / "final_evaluation"
    for name, score in (("selected", 0.2), ("selected.repeat-2", 0.8), ("selected.repeat-3", 0.5),
                        ("generation_harness", 0.1), ("generation_harness.repeat-2", 0.3),
                        ("generation_harness.repeat-3", 0.2)):
        (root / name).mkdir(parents=True)
        (root / name / "receipt.json").write_text(json.dumps(
            {"adapter": NAME, "metrics": {"score": score}, "metadata": {"split": "test"}}), encoding="utf-8")
    finalization = {
        "repeats": 3,
        "metrics": {"selected": {"score": 0.5}, "generation_harness": {"score": 0.2}},
        "metric_spread": {"selected": {"score": {"mean": 0.5, "min": 0.2, "max": 0.8, "range": 0.6, "n": 3}},
                          "generation_harness": {"score": {"mean": 0.2, "min": 0.1, "max": 0.3,
                                                           "range": 0.2, "n": 3}}}}
    held = _held_out(run, finalization, _Paths(run))
    selected = held["selected"]
    assert selected["metrics"] == {"score": 0.5} and selected["metrics_are"] == "mean of 3 measurements"
    assert selected["repeats"] == 3
    assert selected["repeat_metrics"] == [{"score": 0.2}, {"score": 0.8}, {"score": 0.5}]
    assert selected["metric_spread"]["score"]["range"] == 0.6
    # One arm is one baseline, however many times it was measured.
    baseline, = held["baselines"]
    assert baseline["label"] == "generation_harness"
    assert baseline["metrics"] == {"score": 0.2} and baseline["repeats"] == 3
    assert baseline["repeat_metrics"] == [{"score": 0.1}, {"score": 0.3}, {"score": 0.2}]
    # and the kept-reference gain is then the two means, not two first repeats.
    from multivac_rsi.run_result import _kept_outcome
    kept = _kept_outcome({"kind": "reference", "reference_id": "generation_harness"}, held)
    assert kept["gain"] == {"score": pytest.approx(0.3)} and kept["gain_basis"] == "measured"
    # Without the finalization record the repeats are still read as one label.
    bare = _held_out(run, {}, _Paths(run))
    assert bare["selected"]["repeats"] == 3 and "metrics_are" not in bare["selected"]
    assert bare["selected"]["metrics"] == {"score": 0.2}
    assert [item["label"] for item in bare["baselines"]] == ["generation_harness"]


def test_a_resumed_protocol_restores_the_repeats_it_already_measured(tmp_path):
    """Resuming part-way through k measurements re-measures only what is missing."""
    path, digest = _candidate(tmp_path)
    final = _session(tmp_path)
    try:
        before = [final.submit_attempt({"kind": KIND}, designated=_designated(path, digest, repeat=index))
                  for index in (1, 2)]
        first_status = final.iteration_status()
    finally:
        final.close()
    sealed = {name: (tmp_path / "run/final_evaluation" / name / "backend_state.json").stat().st_mtime_ns
              for name in ("selected", "selected.repeat-2")}
    resumed = _session(tmp_path)
    try:
        after = [resumed.submit_attempt({"kind": KIND, "resume": True},
                                        designated=_designated(path, digest, repeat=index))
                 for index in (1, 2, 3)]
        status = resumed.iteration_status()
    finally:
        resumed.close()
    assert first_status["billed_calls"] == 2
    # The two sealed measurements are restored by their derived attempt ids,
    # and only the third is measured: three fresh measurements in all, two of
    # them adopted on the resumed session rather than run again.
    assert [item["attempt_id"] for item in after[:2]] == [item["attempt_id"] for item in before]
    assert [item["metrics"] for item in after[:2]] == [item["metrics"] for item in before]
    assert status["billed_calls"] == 3
    # Repeat 1 and 2 kept the receipts the first session sealed, untouched;
    # only repeat 3 was measured on the resumed session.
    root = tmp_path / "run/final_evaluation"
    assert {name: (root / name / "backend_state.json").stat().st_mtime_ns for name in sealed} == sealed
    assert sorted(item.name for item in root.iterdir()) == [
        "selected", "selected.repeat-2", "selected.repeat-3"]


def test_a_pairing_names_a_measurement_that_was_made(tmp_path):
    """The protocol says which measurement this one is compared against."""
    path, digest = _candidate(tmp_path)
    other_root = tmp_path / "gate/frozen_candidates/ref"
    other_root.mkdir(parents=True)
    other = other_root / "solver"
    other.mkdir()
    (other / "run.sh").write_text("the generation's own harness", encoding="utf-8")
    other_digest = payload_digest(kind=KIND, answers={}, path=other)
    final = _session(tmp_path)
    try:
        with pytest.raises(EvalBrokerError, match="paired with has not been made"):
            final.submit_attempt({"kind": KIND},
                                 designated=_designated(path, digest, paired_with="generation_harness"))
        # Nothing was claimed or billed by the refusal.
        assert final.iteration_status()["billed_calls"] == 0
        final.submit_attempt({"kind": KIND}, designated=_reference(other, other_digest))
        paired = final.submit_attempt(
            {"kind": KIND}, designated=_designated(path, digest, paired_with="generation_harness"))
    finally:
        final.close()
    # The pairing is part of the measurement: the evaluator is told which
    # directory holds the arm this one is compared against.
    scored = json.loads((tmp_path / "run/final_evaluation/selected/scored.json")
                        .read_text(encoding="utf-8"))
    assert scored["paired_reference"] == {
        "receipt_label": "generation_harness",
        "run_dir": str(tmp_path / "run/final_evaluation/generation_harness")}
    assert "paired_reference" not in json.loads(
        (tmp_path / "run/final_evaluation/generation_harness/scored.json").read_text(encoding="utf-8"))
    assert paired["accepted"] is True


@pytest.mark.parametrize("bad", ["selected", "../other", "with space", "", "a" * 129])
def test_a_pairing_that_cannot_name_a_receipt_directory_is_refused(tmp_path, bad):
    path, digest = _candidate(tmp_path)
    with pytest.raises(ValueError, match="paired_with|paired with itself"):
        _designated(path, digest, paired_with=bad)
    # A repeat is paired with that repeat of the other label, never with itself.
    assert _designated(path, digest, repeat=2, paired_with="generation_harness.repeat-2").identity()[
        "paired_with"] == "generation_harness.repeat-2"
    with pytest.raises(ValueError, match="paired with itself"):
        _designated(path, digest, repeat=2, paired_with="selected.repeat-2")
    assert "paired_with" not in _designated(path, digest).identity()
