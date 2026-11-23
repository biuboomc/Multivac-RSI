from __future__ import annotations

from pathlib import Path
import json
import sys
from dataclasses import replace
import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.eval_contract import load_eval_profile
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError
from multivac_rsi.task_package import load_task_package
from multivac_rsi.run_intent import from_mapping
from multivac_rsi.adapters import AdapterRegistry


def test_eval_broker_can_score_through_generic_evaluation_adapter(tmp_path: Path):
    profile = load_eval_profile(Path(__file__).parents[1] / "src/multivac_rsi/eval_profiles/stub_multi_control.json")
    candidate = tmp_path / "candidate.bin"
    candidate.write_bytes(b"candidate")
    calls: list[tuple[str, object]] = []

    class Adapter:
        name = "external-evaluator"

        def prepare(self, target, *, run_dir):
            calls.append(("prepare", target["suite"]))
            return run_dir / "prepared.json"

        def score(self, value, target, *, run_dir):
            calls.append(("score", value))
            assert Path(value) == candidate
            return EvaluationReceipt(
                adapter=self.name,
                evaluator_fingerprint="eval@sha256:test",
                model_fingerprint=target["execution_context"]["candidate_sha256"],
                metrics={"score": 0.75},
            )

        def receipt(self):
            return None

        def project_feedback(self, receipt, *, policy):
            calls.append(("project_feedback", policy))
            return {"metrics": {"score": receipt.metrics["score"]}}

    broker = EvalBroker.open(
        profile,
        workroot=tmp_path,
        run_dir=tmp_path / "heval",
        evaluation_adapter=Adapter(),
        evaluation_target={"suite": "external-suite"},
    )
    ack = broker.submit_attempt({
        "kind": "custom_candidate",
        "path": "candidate.bin",
        "rationale": "external adapter candidate",
        "changed_surface": "weights",
    })
    result = broker.last_result()
    assert ack["accepted"] is True
    assert result["aggregate"] == 0.75
    assert [name for name, _ in calls] == ["prepare", "score", "project_feedback"]


def test_generic_adapter_freezes_directory_candidates_before_scoring(tmp_path: Path):
    profile = load_eval_profile(Path(__file__).parents[1] / "src/multivac_rsi/eval_profiles/stub_multi_control.json")
    candidate = tmp_path / "final_model"
    candidate.mkdir()
    (candidate / "config.json").write_text('{"architectures":["Demo"]}\n', encoding="utf-8")
    (candidate / "model.bin").write_bytes(b"before")
    seen: list[Path] = []

    class Adapter:
        name = "directory-evaluator"

        def prepare(self, target, *, run_dir):
            return run_dir / "target.json"

        def score(self, value, target, *, run_dir):
            seen.append(Path(value))
            assert Path(value).name == "final_model"
            assert (Path(value) / "model.bin").read_bytes() == b"before"
            return EvaluationReceipt("directory-evaluator", "eval@sha256:test", target["execution_context"]["candidate_sha256"], {"accuracy": .8})

        def receipt(self):
            return None

        def project_feedback(self, receipt, *, policy):
            return {"metrics": dict(receipt.metrics)}

    broker = EvalBroker.open(
        profile,
        workroot=tmp_path,
        run_dir=tmp_path / "heval",
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")),
        evaluation_adapter=Adapter(),
        evaluation_target={"suite": "directory"},
    )
    ack = broker.submit_attempt({"kind": "final_model", "path": "final_model", "rationale": "candidate", "changed_surface": "weights"})
    candidate.joinpath("model.bin").write_bytes(b"after")
    assert seen and seen[0].is_relative_to(tmp_path / "heval")
    assert (seen[0] / "model.bin").read_bytes() == b"before"
    assert broker.selected_attempt_id is None
    with pytest.raises(EvalBrokerError, match="no selected attempt"):
        broker.selected_payload_path()
    for request in (None, {}, {"attempt_id": ""}, {"attempt_id": 7}, {"attempt_id": True}):
        with pytest.raises(EvalBrokerError, match="explicit attempt_id"):
            broker.request_final(request)
    assert broker.selected_attempt_id is None
    broker.request_final({"attempt_id": ack["attempt_id"]})
    assert broker.selected_attempt_id == ack["attempt_id"]
    assert broker.selected_payload_path() == seen[0]
    assert broker.iteration_status()['selected_attempt_id'] == ack['attempt_id']
    assert broker.iteration_status()['feedback_read'] is False
    projection = json.loads((tmp_path/'.rsi_iteration_status.json').read_text())
    assert projection['selected_attempt_id'] == ack['attempt_id']


def test_package_authority_exports_a_serializable_target_for_external_evaluators(tmp_path):
    package = load_task_package(Path(__file__).parents[1] / "examples/task_packages/demo_control")
    adapter = CommandEvaluationAdapter("external", (sys.executable, "{receipt}"), "sha256:external")
    broker = EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=tmp_path / "heval", evaluation_adapter=adapter)
    prepared = adapter.prepare(broker.evaluation_target, run_dir=tmp_path / "prepare")
    target = json.loads(prepared.read_text(encoding="utf-8"))
    assert target["metrics"][0]["direction"] == "maximize"
    with pytest.raises(TypeError):
        broker.evaluation_target["metrics"][0]["direction"] = "minimize"
    assert package.host.run_intent.evaluation["metrics"][0]["direction"] == "maximize"


def test_a_failing_sync_evaluator_keeps_its_own_output_away_from_the_agent(tmp_path):
    """The backend path's rule, on the path that did not have it.

    A failing evaluator prints what it was evaluating, and on a held-out suite
    that is the instances and sometimes their answers. The backend path tells
    the Agent "evaluation failed; evaluator diagnostics retained by Host" and
    keeps the text beside the receipt (``_record_finalization_error``). This
    path put the evaluator's last thousand characters of stderr straight into
    the exception the Agent reads, and wrote no submission journal row at all:
    ``EvaluationRuntimeError`` is a plain ``RuntimeError``, so it passed
    through the ``except EvalBrokerError`` that records ``submit_error`` and
    out of the broker untouched.
    """
    from multivac_rsi.monitor import TrajectoryJournal
    gold = "HELDOUT-INSTANCE-42 expects C"
    script = tmp_path / "eval.py"
    script.write_text("import sys; sys.stderr.write(%r); sys.exit(3)" % gold, encoding="utf-8")
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, str(script), "{receipt}"],
                                    "fingerprint": "eval@sha256:test"}}
    (tmp_path / "solver.py").write_text("candidate", encoding="utf-8")
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path,
                                          run_dir=tmp_path / "heval", journal=journal)

    with pytest.raises(EvalBrokerError) as refused:
        broker.submit_attempt({"kind": "code", "path": "solver.py", "attempt_id": "att-syncfail",
                               "rationale": "candidate", "changed_surface": "solver"})
    assert str(refused.value) == "evaluation failed; evaluator diagnostics retained by Host"

    written = (tmp_path / "trajectory.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in written.splitlines()]
    assert gold not in written, "the evaluator's output reached the journal"
    assert [row for row in rows if row.get("event") == "submit_error"
            and row.get("attempt_id") == "att-syncfail" and row.get("cause") == "failed"]
    assert [row for row in rows if row.get("event") == "evaluator_error"
            and row.get("attempt_id") == "att-syncfail"]

    retained = list(tmp_path.rglob("evaluator_error.json"))
    assert len(retained) == 1, retained
    detail = json.loads(retained[0].read_text(encoding="utf-8"))
    assert gold in detail["evaluator_output"], "the Host kept nothing to diagnose with"
    assert detail["retryable"] is True and detail["deterministic"] is False
    assert broker.submission_counts()["failed"] == 1


def test_an_evaluator_that_cannot_run_as_declared_is_not_offered_back_as_a_retry(tmp_path):
    """A fault in the evaluator's own declaration is deterministic.

    The command has to carry ``{receipt}`` or there is nowhere for the
    evaluator to put its metrics. Every submission fails on it identically, so
    counting it as a failed attempt the Agent may retry spends attempts on a
    configuration error -- the distinction ``EvaluationProjectionError`` draws
    for the backend path, drawn here too.
    """
    from multivac_rsi.monitor import TrajectoryJournal
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, "-c", "pass"],
                                    "fingerprint": "eval@sha256:test"}}
    (tmp_path / "solver.py").write_text("candidate", encoding="utf-8")
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path,
                                          run_dir=tmp_path / "heval", journal=journal)

    with pytest.raises(EvalBrokerError, match="cannot change it"):
        broker.submit_attempt({"kind": "code", "path": "solver.py", "attempt_id": "att-nowhere",
                               "rationale": "candidate", "changed_surface": "solver"})
    counts = broker.submission_counts()
    assert (counts["refused"], counts["failed"]) == (1, 0), counts
    rows = [json.loads(line) for line in
            (tmp_path / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row for row in rows if row.get("event") == "submit_error"
            and row.get("attempt_id") == "att-nowhere" and row.get("cause") == "refused"]


def test_two_writers_of_the_brokers_state_neither_share_a_file_nor_skip_the_disk(
        tmp_path, monkeypatch):
    """An Agent that submits in one shell and polls in another is two threads.

    One fixed ``broker_state.json.tmp`` for every writer, no lock around the
    payload, and nothing flushed. Two writers wrote the same staging file at
    once and either could rename the other's half into place; a payload read
    off ``_pending_evaluations`` while another thread changed it raises in
    whichever request was persisting; and a published state file that never
    reached the disk can come back unparseable, which ``_restore_state``
    refuses -- a resume lost for a file that was written.

    The first writer is held inside its own flush, which is inside the lock, so
    the second one's wait is the lock's and not a sleep's.
    """
    import os
    import threading

    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code",
              "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, "-c", "pass", "{receipt}"],
                                    "fingerprint": "eval@sha256:test"}}
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path,
                                          run_dir=tmp_path / "heval")
    state = tmp_path / "heval" / "broker_state.json"

    staged: list[str] = []
    flushes: list[int] = []
    first_inside, release = threading.Event(), threading.Event()
    real_fsync, real_replace = os.fsync, os.replace

    def watched_fsync(fd):
        flushes.append(fd)
        if len(flushes) == 1:
            first_inside.set()
            assert release.wait(20), "the test never released the first writer"
        return real_fsync(fd)

    def watched_replace(src, dst):
        staged.append(str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", watched_fsync)
    monkeypatch.setattr(os, "replace", watched_replace)

    one = threading.Thread(target=broker._persist_state, name="persist-one", daemon=True)
    one.start()
    assert first_inside.wait(20), (
        "the state was published without ever being flushed to disk")

    entered = threading.Event()

    def second():
        entered.set()
        broker._persist_state()

    two = threading.Thread(target=second, name="persist-two", daemon=True)
    two.start()
    assert entered.wait(20)
    two.join(0.5)
    assert two.is_alive(), "the second writer did not wait for the first"
    assert len(flushes) == 1 and len(staged) == 0, (
        "the second writer staged or published while the first held the lock")

    release.set()
    one.join(20)
    two.join(20)
    assert not one.is_alive() and not two.is_alive()

    assert len(staged) == 2 and len(set(staged)) == 2, (
        "two writers staged under one name: %s" % staged)
    assert json.loads(state.read_text(encoding="utf-8"))["schema"] == (
        "multivac_rsi.eval_broker_state.v2")
    assert not list(state.parent.glob("*.tmp")), "a staged file was left behind"


def test_a_session_records_the_screens_it_declares_and_does_not_run(tmp_path):
    """The run's own record, because the configuration says these are on.

    The gate level every session performs declares ``refuse_cross_mode``, and
    nothing calls it. Saying nothing leaves a record that reads as though two
    results had been checked for comparability before they were compared.
    """
    from multivac_rsi.monitor import TrajectoryJournal
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code",
              "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, "-c", "pass", "{receipt}"],
                                    "fingerprint": "eval@sha256:test"}}
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    EvalBroker.open_from_package(_external_package(target), workroot=tmp_path,
                                 run_dir=tmp_path / "heval", journal=journal)
    rows = [json.loads(line) for line in
            (tmp_path / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    said = [row for row in rows if row["event"] == "evaluation_product_not_executed"]
    assert [row["product"] for row in said] == ["refuse_cross_mode"]
    assert said[0]["level"] == "gate" and said[0]["executed"] is False
    assert "nothing calls cross_mode_refusal()" in said[0]["reason"]


def _external_package(target):
    package = load_task_package(Path(__file__).parents[1] / "examples/task_packages/demo_control")
    raw = package.host.run_intent.to_dict()
    raw["candidate_kind"] = str(target.get("candidate_kind") or "code")
    raw["evaluation"] = target
    # This fixture declares its own iteration budget rather than inheriting the
    # demo package's two-attempt research goal. Written under the canonical
    # key, because ``to_dict`` wrote it there: setting the older ``stop``
    # spelling over a frozen record that already names the budget leaves two
    # different budgets in one mapping, which ``from_mapping`` now refuses.
    raw["iteration_stop"] = dict(target.get("stop") or {"mode": "agent_decides"})
    raw.pop("stop", None)
    # A configured external evaluator must not initialise a legacy native scorer.
    profile = replace(package.primary_profile, raw={"score_backend": "unavailable-native"})
    task = replace(package.task_spec, extra={**package.task_spec.extra,
                                             "iteration_stop": raw["iteration_stop"]})
    return replace(package, host=replace(package.host, task_spec=task, run_intent=from_mapping(raw), eval_profiles=(profile,)))


@pytest.mark.parametrize("native_name", ["unavailable-native", "ai4ai_dpo", "godel_host_eval"])
def test_package_creates_command_evaluator_from_configuration(tmp_path, native_name):
    script = tmp_path / "evaluate.py"
    script.write_text("import json,sys; json.dump({'metrics': {'accuracy': 0.75}}, open(sys.argv[1], 'w'))", encoding="utf-8")
    target = {
        "adapter": "command", "suite": "external-suite", "candidate_kind": "code",
        "metrics": [{"id": "accuracy", "direction": "maximize", "public": True}],
        "feedback": "aggregate",
        "evaluator_runtime": {"command": [sys.executable, str(script), "{receipt}"], "fingerprint": "eval@sha256:test"},
    }
    package = _external_package(target)
    package = replace(package, host=replace(package.host, eval_profiles=(replace(package.primary_profile, raw={"score_backend": native_name}),)))
    candidate = tmp_path / "solver.py"
    candidate.write_text("print(42)", encoding="utf-8")
    broker = EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=tmp_path / "heval")
    ack = broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "configured evaluator", "changed_surface": "solver"})
    assert ack["accepted"] is True
    assert broker.iteration_status()["completed_attempts"] == 1
    assert broker.iteration_status()["feedback_read"] is False
    assert broker.last_result()["aggregate"] == 0.75
    assert broker.iteration_status()["feedback_read"] is True
    assert broker.evaluation_adapter.name == "command"
    selected = broker.request_final({"attempt_id": ack["attempt_id"]})
    assert selected == {"attempt_id": ack["attempt_id"], "selected": True}
    assert broker.selected_payload_path().read_text(encoding="utf-8") == "print(42)"


def test_package_loads_user_evaluator_from_the_same_plugin_registry(tmp_path):
    target = {"adapter": "user-eval", "suite": "custom-suite", "candidate_kind": "code", "metrics": [{"id": "score"}]}
    registry = AdapterRegistry()
    registry.register("evaluation", "user-eval", lambda target: CommandEvaluationAdapter("user-eval", (sys.executable, "{receipt}"), "eval@sha256:test"))
    package = _external_package(target)
    broker = EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=tmp_path / "heval", adapter_registry=registry)
    assert broker.evaluation_adapter.name == "user-eval"
    assert broker.evaluation_target["suite"] == "custom-suite"


def test_configured_metrics_preserve_direction_and_exclude_private_scores(tmp_path):
    profile = load_eval_profile(Path(__file__).parents[1] / "src/multivac_rsi/eval_profiles/stub_multi_control.json")
    candidate = tmp_path / "candidate.bin"
    candidate.write_bytes(b"one")
    calls = []

    class Adapter:
        name = "multi-metric"
        def prepare(self, target, *, run_dir):
            pass
        def score(self, candidate, target, *, run_dir):
            loss = 0.4 if Path(candidate).read_bytes() == b"one" else 0.2
            return EvaluationReceipt(self.name, "eval@sha256:test", target["execution_context"]["candidate_sha256"], {"loss": loss, "accuracy": 0.9, "private_probe": 123.0})
        def receipt(self):
            return None
        def project_feedback(self, receipt, *, policy):
            calls.append(policy)
            # Gateway must enforce ACL even if a third-party projection ignores it.
            return {"metrics": dict(receipt.metrics)}

    broker = EvalBroker.open(profile, workroot=tmp_path, run_dir=tmp_path / "eval", evaluation_adapter=Adapter(), evaluation_target={
        "feedback": "aggregate", "metrics": [
            {"id": "loss", "direction": "minimize", "public": True},
            {"id": "accuracy", "direction": "maximize", "public": True},
            {"id": "private_probe", "public": False},
        ],
    })
    broker.submit_attempt({"kind": "custom", "path": "candidate.bin", "rationale": "first", "changed_surface": "model"})
    result = broker.last_result()
    assert result["metrics"] == {"loss": 0.4, "accuracy": 0.9}
    assert result["primary_metric"] == "loss"
    assert result["aggregate"] == 0.4
    assert calls[0]["metrics"] == ["loss", "accuracy"]
    candidate.write_bytes(b"two")
    broker.submit_attempt({"kind": "custom", "path": "candidate.bin", "rationale": "reduce loss", "changed_surface": "model"})
    assert broker.last_result()["improved"] is True


def test_none_feedback_does_not_leak_adapter_metric(tmp_path):
    profile = load_eval_profile(Path(__file__).parents[1] / "src/multivac_rsi/eval_profiles/stub_multi_control.json")
    candidate = tmp_path / "candidate.bin"
    candidate.write_bytes(b"candidate")
    class Adapter:
        name = "private"
        def prepare(self, target, *, run_dir):
            pass
        def score(self, candidate, target, *, run_dir):
            return EvaluationReceipt(self.name, "eval", target["execution_context"]["candidate_sha256"], {"score": 0.123})
        def receipt(self):
            return None
        def project_feedback(self, receipt, *, policy):
            return {"metrics": dict(receipt.metrics)}
    broker = EvalBroker.open(profile, workroot=tmp_path, run_dir=tmp_path / "eval", evaluation_adapter=Adapter(),
                             evaluation_target={"feedback": "none", "metrics": [{"id": "score"}]})
    broker.submit_attempt({"kind": "custom", "path": "candidate.bin", "rationale": "candidate", "changed_surface": "model"})
    result = broker.last_result()
    assert result["aggregate"] is None
    assert result["metrics"] == {}


def test_each_evaluation_uses_its_own_receipt_directory(tmp_path):
    script = tmp_path / "eval.py"
    script.write_text(
        "import pathlib,json,sys\n"
        "if pathlib.Path(sys.argv[1]).read_text() == 'first':\n"
        "    pathlib.Path(sys.argv[2]).write_text(json.dumps({'metrics': {'score': 0.8}}))\n",
        encoding="utf-8",
    )
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, str(script), "{candidate}", "{receipt}"], "fingerprint": "eval@sha256:test"}}
    package = _external_package(target)
    candidate = tmp_path / "solver.py"
    candidate.write_text("first", encoding="utf-8")
    broker = EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=tmp_path / "heval")
    first = broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "first", "changed_surface": "solver"})
    broker.last_result()
    candidate.write_text("no receipt", encoding="utf-8")
    # The evaluator wrote no receipt. What the Agent is told about that is
    # the subject of the two tests above; here it only has to be the broker's
    # own refusal rather than the adapter's exception passing through.
    with pytest.raises(EvalBrokerError, match="diagnostics retained by Host"):
        broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "second", "changed_surface": "solver"})
    assert first["accepted"] is True


def test_reused_attempt_id_cannot_reuse_receipt_or_replace_frozen_candidate(tmp_path):
    script = tmp_path / "eval.py"
    script.write_text("import json,sys; json.dump({'metrics': {'score': 0.8}}, open(sys.argv[1], 'w'))", encoding="utf-8")
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, str(script), "{receipt}"], "fingerprint": "eval@sha256:test"}}
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    candidate = tmp_path / "solver.py"
    candidate.write_text("first", encoding="utf-8")
    request = {"attempt_id": "same-id", "kind": "code", "path": "solver.py", "rationale": "first", "changed_surface": "solver"}
    broker.submit_attempt(request)
    broker.last_result()
    candidate.write_text("second", encoding="utf-8")
    with pytest.raises(EvalBrokerError, match="duplicate"):
        broker.submit_attempt(request)
    assert broker.iteration_status()["completed_attempts"] == 1
    broker.request_final({"attempt_id": "same-id"})
    assert broker.selected_payload_path().read_text(encoding="utf-8") == "first"


def test_missing_candidate_path_is_explained_and_keeps_the_attempt_id_free(tmp_path):
    script = tmp_path / "eval.py"
    script.write_text("import json,sys; json.dump({'metrics': {'score': 0.8}}, open(sys.argv[1], 'w'))", encoding="utf-8")
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, str(script), "{receipt}"], "fingerprint": "eval@sha256:test"}}
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    request = {"attempt_id": "round-1", "kind": "code", "path": "mount_space/solver.py", "rationale": "r", "changed_surface": "solver"}
    with pytest.raises(EvalBrokerError, match="candidate path does not exist: 'mount_space/solver.py'; paths are relative"):
        broker.submit_attempt(request)
    (tmp_path / "solver.py").write_text("first", encoding="utf-8")
    assert broker.submit_attempt({**request, "path": "solver.py"})["accepted"] is True
    with pytest.raises(EvalBrokerError, match="needs a new attempt_id"):
        broker.submit_attempt({**request, "path": "solver.py"})


@pytest.mark.parametrize("metrics", [{"different_metric": 0.8}, {"score": float("nan")}])
def test_configured_evaluation_rejects_missing_or_invalid_metric_receipts(tmp_path, metrics):
    script = tmp_path / "eval.py"
    script.write_text(f"import json,sys; json.dump({{'metrics': json.loads({json.dumps(json.dumps(metrics))})}}, open(sys.argv[1], 'w'))", encoding="utf-8")
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, str(script), "{receipt}"], "fingerprint": "eval@sha256:test"}}
    candidate = tmp_path / "solver.py"
    candidate.write_text("candidate", encoding="utf-8")
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    with pytest.raises(EvalBrokerError, match="receipt"):
        broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "candidate", "changed_surface": "solver"})
    assert broker.iteration_status()["completed_attempts"] == 0


def test_agent_cli_can_submit_the_configured_final_model_kind(tmp_path, monkeypatch, capsys):
    from multivac_rsi.agent_cli import main
    from multivac_rsi.agent_gate import AgentGateHandler
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.host import Host
    from conftest import make_task
    script = tmp_path / "eval.py"
    script.write_text("import json,sys; json.dump({'metrics': {'score': 0.8}}, open(sys.argv[1], 'w'))", encoding="utf-8")
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "final_model", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": [sys.executable, str(script), "{receipt}"], "fingerprint": "eval@sha256:test"}}
    model = tmp_path / "final_model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "weights.bin").write_bytes(b"model")
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"), tmp_path / "host")
    try:
        handler = AgentGateHandler(host.agent_context().compute, eval_broker=broker, gateway=host.gateway)
        monkeypatch.setattr("multivac_rsi.agent_cli._call", lambda op, payload, **kwargs: handler.handle({"op": op, **payload}))
        assert main(["eval", "submit-attempt", "--kind", "final_model", "--path", "final_model", "--rationale", "candidate", "--changed-surface", "weights"]) == 0
        assert json.loads(capsys.readouterr().out)["accepted"] is True
        assert broker.iteration_status()["completed_attempts"] == 1
    finally:
        host.close()


def test_configured_evaluator_rejects_the_wrong_candidate_kind_before_execution(tmp_path):
    target = {"adapter": "command", "suite": "demo", "candidate_kind": "final_model", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"command": ["must-not-run", "{receipt}"], "fingerprint": "eval@sha256:test"}}
    candidate = tmp_path / "answers.json"
    candidate.write_text("{}", encoding="utf-8")
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    with pytest.raises(EvalBrokerError, match="candidate kind"):
        broker.submit_attempt({"kind": "answers", "path": "answers.json", "rationale": "candidate", "changed_surface": "weights"})
    assert not (tmp_path / "heval" / "evaluation_runs").exists()


def test_score_stop_refuses_new_candidates_once_one_reaches_the_target(tmp_path):
    from multivac_rsi.iteration_stop import IterationStop
    profile = load_eval_profile(Path(__file__).parents[1] / "src/multivac_rsi/eval_profiles/stub_multi_control.json")
    candidate = tmp_path / "candidate.bin"
    losses = {b"one": 0.4, b"two": 0.2, b"three": 0.1}

    class Adapter:
        name = "loss"
        def prepare(self, target, *, run_dir):
            pass
        def score(self, candidate, target, *, run_dir):
            return EvaluationReceipt(self.name, "eval@sha256:test", target["execution_context"]["candidate_sha256"],
                                     {"loss": losses[Path(candidate).read_bytes()]})
        def receipt(self):
            return None
        def project_feedback(self, receipt, *, policy):
            return {"metrics": dict(receipt.metrics)}

    def open_broker(resume=False):
        return EvalBroker.open(profile, workroot=tmp_path, run_dir=tmp_path / "eval", evaluation_adapter=Adapter(),
                               evaluation_target={"feedback": "aggregate", "metrics": [{"id": "loss", "direction": "minimize"}]},
                               iteration_stop=IterationStop.from_mapping({"mode": "score", "threshold": 0.3, "max_attempts": 50}),
                               resume=resume)

    broker = open_broker()
    submit = {"kind": "custom", "path": "candidate.bin", "rationale": "try", "changed_surface": "model"}
    candidate.write_bytes(b"one")
    broker.submit_attempt(submit)
    broker.last_result()
    assert broker.iteration_status()["target_attempt_id"] is None
    candidate.write_bytes(b"two")
    second = broker.submit_attempt(submit)["attempt_id"]
    broker.last_result()
    assert broker.iteration_status()["target_attempt_id"] == second
    candidate.write_bytes(b"three")
    with pytest.raises(EvalBrokerError, match=r"score target reached \(0.3\)"):
        broker.submit_attempt(submit)
    # A restarted Host keeps the reached target.
    restarted = open_broker(resume=True)
    assert restarted.iteration_status()["target_attempt_id"] == second
    with pytest.raises(EvalBrokerError, match="score target reached"):
        restarted.submit_attempt(submit)
