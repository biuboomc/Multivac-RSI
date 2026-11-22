"""A session that never produced native data keeps its own stop.

Thirteen runs ended with stop "checkpoint_capture_error" or
"evidence_capture_error" although no native session had ever existed: nine
whose session ended before its first turn (layered2-loop-epfl6-20261109b, a
layer whose lower run failed: stop "lower_finished") and four whose runner
failed at startup ("unknown harness 'claude-code'", "harness not open source",
a settings file that would not parse) and so wrote no evidence receipt at all.
The evidence failure is now a field of such a report, not its stop. A required
capture that fails for a session that did produce native data is unchanged.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, finish_session, session_report
from multivac_rsi.runner.harness import HarnessCapabilities
from multivac_rsi.runner.native_checkpoint import RECEIPT_REL as CHECKPOINT_RECEIPT
from multivac_rsi.runner.trace_evidence import RECEIPT_REL as TRACE_RECEIPT, AgentEvidenceSpec


class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append({"event": event, **fields})

    def end(self):
        return [row for row in self.rows if row["event"] == "agent_session_end"]


def _spec(trace="required", checkpoint="required"):
    return AgentProcessSpec(harness="dsh", session_id="layer",
        evidence=AgentEvidenceSpec(native_trace=trace, native_checkpoint=checkpoint),
        driver=AgentDriverSpec(base_url="http://driver/v1", model="m"))


def _layered_stdout():
    """layered2-loop-epfl6-20261109b's worker stdout by shape: the runner's own
    report, the runner's trace marker, then the Host's checkpoint marker."""
    from multivac_rsi.agent_cpu import _evidence_marker
    from multivac_rsi.compute.lease import ExecResult
    runner = "\n".join([
        json.dumps({"ok": True, "harness": "dsh", "stop": "lower_finished", "turns": 0,
                    "activations": 0, "lower": {"state": "failed", "returncode": 2}}),
        json.dumps({"ok": False, "stop": "evidence_capture_error", "harness": "dsh",
                    "error_kind": "evidence", "error": "required native trace was not exported"}),
    ])
    marker = _evidence_marker(ExecResult(2, runner, "", 1.0), stop="checkpoint_capture_error", harness="dsh",
                              error="required native checkpoint was not retained", session_id="layer")
    return runner + "\n" + marker


def test_a_session_without_native_data_keeps_its_own_stop(tmp_path):
    absent = {"ok": False, "retained": False, "native_session": False}
    journal = Journal()
    report = finish_session(journal, tmp_path, _spec(), session_report(_layered_stdout(), 2, session_id="layer"),
                            trace=absent, checkpoint=absent)
    assert report["stop"] == "lower_finished" and report["ok"] is False
    assert [item["stop"] for item in report["evidence_failures"]] == [
        "evidence_capture_error", "checkpoint_capture_error"]
    assert all(item["reason"] == "no_native_session" for item in report["evidence_failures"])
    assert report["lower"]["state"] == "failed" and report["returncode"] == 2
    assert journal.end()[0]["stop_reason"] == "lower_finished"
    assert journal.end()[0]["evidence_failures"] == ["evidence_capture_error", "checkpoint_capture_error"]
    assert json.loads((tmp_path / "report.json").read_text())["stop"] == "lower_finished"


def test_a_runner_that_never_wrote_a_receipt_keeps_its_startup_error(tmp_path):
    stdout = json.dumps({"ok": False, "stop": "configuration_error", "error": "unknown harness 'claude-code'"})
    missing = {"ok": False, "retained": False, "worker_receipt": "missing", "error_type": "FileNotFoundError"}
    report = finish_session(Journal(), tmp_path, _spec(checkpoint="disabled"),
                            session_report(stdout, 2, session_id="layer"), trace=missing)
    assert report["stop"] == "configuration_error" and report["ok"] is False
    assert report["error"] == "unknown harness 'claude-code'"
    assert report["evidence_failures"][0]["worker_receipt"] == "missing"


def test_a_session_with_native_data_still_fails_by_its_evidence(tmp_path):
    """The documented contract for a genuine required failure is unchanged."""
    failed = {"ok": False, "retained": False, "error": "native checkpoint has a running or unfinished turn"}
    report = finish_session(Journal(), tmp_path, _spec(trace="optional"), {"ok": True, "stop": "agent"},
                            trace={"ok": True, "retained": True}, checkpoint=failed)
    assert report["stop"] == "checkpoint_capture_error" and report["agent_stop"] == "agent"
    assert "evidence_failures" not in report


def test_a_missing_receipt_after_a_real_session_is_still_an_evidence_failure(tmp_path):
    missing = {"ok": False, "retained": False, "worker_receipt": "missing"}
    report = finish_session(Journal(), tmp_path, _spec(checkpoint="disabled"), {"ok": True, "stop": "agent"},
                            trace=missing)
    assert report["stop"] == "evidence_capture_error" and report["agent_stop"] == "agent"


def _receipts(workdir):
    return [json.loads((workdir / relative).read_text()) for relative in (TRACE_RECEIPT, CHECKPOINT_RECEIPT)]


def test_a_runner_with_an_unknown_harness_reports_and_writes_receipts(tmp_path, monkeypatch, capsys):
    from multivac_rsi.runner.main import _run_harness

    def unknown(name):
        raise ValueError(f"unknown harness {name!r}")

    monkeypatch.setattr("multivac_rsi.runner.main.load_harness", unknown)
    args = SimpleNamespace(harness="claude-code", session_id="one")
    assert _run_harness(args, tmp_path, evidence=AgentEvidenceSpec(native_trace="required")) == 2
    report = session_report(capsys.readouterr().out, 2, session_id="one")
    assert report["stop"] == "configuration_error" and "unknown harness" in report["error"]
    for receipt in _receipts(tmp_path):
        assert receipt["native_session"] is False and receipt["startup_stop"] == "configuration_error"
        assert receipt["engine"] == "claude-code" and receipt["session_id"] == "one"


def test_a_harness_that_fails_to_start_reports_and_writes_receipts(tmp_path, monkeypatch, capsys):
    from multivac_rsi.runner.main import _run_harness
    stopped = []

    def broken(**kwargs):
        json.loads("{not json")

    fake = SimpleNamespace(capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True),
                           start=broken, stop=lambda: stopped.append(True))
    monkeypatch.setattr("multivac_rsi.runner.main.load_harness", lambda name: fake)
    monkeypatch.delenv("RSI_AGENT_RUNTIME_CONFIG", raising=False)
    monkeypatch.delenv("RSI_AGENT_BASE_URL", raising=False)
    args = SimpleNamespace(harness="dsh", session_id="one")
    assert _run_harness(args, tmp_path, evidence=AgentEvidenceSpec(native_trace="required")) == 2
    report = session_report(capsys.readouterr().out, 2, session_id="one")
    assert report["stop"] == "harness_start_error" and report["error_type"] == "JSONDecodeError"
    assert stopped == [True]
    assert all(receipt["startup_stop"] == "harness_start_error" for receipt in _receipts(tmp_path))


def test_a_runner_whose_session_left_no_native_data_keeps_its_report(tmp_path, monkeypatch, capsys):
    """No native sources at the end: receipts say so, the session report is the last line."""
    from multivac_rsi.runner.main import _run_harness
    turn = SimpleNamespace(status="ok", error=None, error_kind=None, messages=[])
    fake = SimpleNamespace(capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True,
                                                                    native_checkpoint_export=True),
                           start=lambda **kwargs: None, stop=lambda: None,
                           run_turn=lambda prompt, session_id=None: turn,
                           trace_sources=lambda session_id: ())
    monkeypatch.setattr("multivac_rsi.runner.main.load_harness", lambda name: fake)
    monkeypatch.delenv("RSI_AGENT_RUNTIME_CONFIG", raising=False)
    monkeypatch.delenv("RSI_AGENT_BASE_URL", raising=False)
    args = SimpleNamespace(harness="dsh", session_id="one", prompt="task")
    evidence = AgentEvidenceSpec(native_trace="required", native_checkpoint="required")
    assert _run_harness(args, tmp_path, evidence=evidence) == 0
    out = capsys.readouterr().out
    assert json.loads(out.splitlines()[-1])["ok"] is True
    assert "capture_error" not in out
    assert all(receipt["native_session"] is False for receipt in _receipts(tmp_path))


@pytest.mark.parametrize("worker_receipt", ["missing", "absent"])
def test_retention_carries_what_the_worker_said_about_the_session(tmp_path, worker_receipt):
    from multivac_rsi.trace_retention import retain_worker_native_checkpoint, retain_worker_native_trace
    work = tmp_path / "worker"
    if worker_receipt == "absent":
        receipt = {"ok": False, "engine": "dsh", "session_id": "one", "native_session": False,
                   "startup_stop": "harness_start_error"}
        for relative in (TRACE_RECEIPT, CHECKPOINT_RECEIPT):
            (work / relative).parent.mkdir(parents=True, exist_ok=True)
            (work / relative).write_text(json.dumps(receipt))

    class Files:
        def get(self, lease, path):
            from pathlib import Path
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            return Path(path)

    spec = AgentEvidenceSpec(native_trace="optional", native_checkpoint="optional")
    for retain, name in ((retain_worker_native_trace, "trace"), (retain_worker_native_checkpoint, "checkpoint")):
        result = retain(Files(), None, workdir=str(work), destination=tmp_path / name, engine="dsh",
                        session_id="one", spec=spec, resolver=lambda path: path)
        if worker_receipt == "missing":
            assert result["worker_receipt"] == "missing"
        else:
            assert result["native_session"] is False and result["startup_stop"] == "harness_start_error"
