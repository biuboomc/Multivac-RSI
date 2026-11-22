"""The evaluation gate binds every reference a run declares and compares candidates with one.

v02gpu-c2-aime26h-20261118a declared two references -- the gen0 harness candidates are
compared with, and a no-harness control arm the final protocol only measures -- and died
70 s in: the configured setup binds every declared reference, and the gate accepted only
the evaluation's own ``baseline.reference_id``. This drives that startup, a reference
evaluation of each arm, a candidate and the final protocol through the real gate (Host,
EvalBroker and the configured setup); only the evaluation plugin is a fixture.
"""
import json
from types import SimpleNamespace

import pytest
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.host import Host
from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import FakeEvaluation, _options, _package


class ComparedEvaluation(FakeEvaluation):
    """The fixture plugin with a required baseline, as the Harbor harness evaluation declares one."""

    def prepare(self, context):
        super().prepare(context)
        return {"baseline": {"required": True, "reference_id": "initial", "comparison": "matched", "metric": "score"}}


@pytest.fixture
def plugin(monkeypatch):
    created = []

    def load(name, options):
        assert name == "fake"
        created.append(ComparedEvaluation(**options))
        return created[-1]
    monkeypatch.setattr(configured, "load_task_evaluation", load)
    return created


def _journal(host, event):
    rows = map(json.loads, (host.run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines())
    return [row for row in rows if row.get("event") == event]


def test_the_gate_binds_every_declared_reference_and_compares_with_the_baseline_only(tmp_path, plugin):
    config, package = _package(tmp_path)
    (config.package / "control.txt").write_text("no solver at all")
    options = _options(tmp_path)
    options["references"]["control"] = {"from": "package:control.txt", "as": "solver.txt"}
    options["final"] = {"candidates": ["selected", "initial", "control"], "report": {"scope": "fixture"}}
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    try:
        setup.prepare_agent(host, package)
        mount = host.run_dir / "agent-child"
        mount.mkdir()
        # The startup step the run died in: every declared reference is frozen by the gate.
        setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                         agent_mount_path=lambda lease: "/research/work"), "lease")
        assert [call[1] for call in plugin[0].calls if call[0] == "reference"] == ["initial", "control"]
        assert set(setup.reference_paths) == {"initial", "control"}
        broker = host._eval_broker
        assert {row["reference_id"]: row["comparison_baseline"] for row in _journal(host, "reference_bound")} == {
            "initial": True, "control": False}
        assert broker.task_view()["baseline"]["reference_id"] == "initial"
        # Declared is not anything: an id the run never declared is still refused.
        with pytest.raises(EvalBrokerError, match="not declared by evaluation configuration"):
            broker.bind_reference("stranger", mount / "solver.txt")

        # Candidates wait for the compared reference; a completed control arm does not stand in for it.
        (mount / "solver.txt").write_text("improved solver")
        submission = {"kind": "code", "path": "solver.txt"}
        with pytest.raises(EvalBrokerError, match="reference evaluation first"):
            broker.submit_attempt(submission, requester=Requester.AGENT)
        control = broker.submit_reference({"reference_id": "control"}, requester=Requester.AGENT)
        assert broker.wait_attempt({"attempt_id": control["attempt_id"], "timeout_s": 5})["status"] == "completed"
        with pytest.raises(EvalBrokerError, match="reference evaluation first"):
            broker.submit_attempt(submission, requester=Requester.AGENT)
        initial = broker.submit_reference({"reference_id": "initial"}, requester=Requester.AGENT)
        assert broker.wait_attempt({"attempt_id": initial["attempt_id"], "timeout_s": 5})["status"] == "completed"
        assert {row["reference_id"] for row in _journal(host, "reference_completed")} == {"initial", "control"}
        ack = broker.submit_attempt(submission, requester=Requester.AGENT)
        assert broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})["status"] == "completed"

        broker.request_final({"attempt_id": ack["attempt_id"]})
        final = setup.finalize(host, package, {"ok": True})
        # The fixed final protocol measures the three arms, each as itself.
        assert final["ok"] is True and set(final["metrics"]) == {"selected", "initial", "control"}
        assert "same_candidate_as" not in final
    finally:
        host.close()
        setup.close(host)


@pytest.mark.parametrize("declared, message", [
    ("control", "list of reference ids"),
    (("control", "control"), "distinct"),
    (("../control",), "safe single identifier"),
    ((7,), "safe single identifier"),
])
def test_declared_references_are_distinct_safe_identifiers(tmp_path, declared, message):
    with pytest.raises(ValueError, match=message):
        EvalBroker.open(None, workroot=tmp_path / "work", run_dir=tmp_path / "run",
                        evaluation_adapter=object(), declared_references=declared)
