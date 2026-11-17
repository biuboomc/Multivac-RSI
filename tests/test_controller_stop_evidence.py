"""A controller stop still keeps the Agent's record and its native trace so far.

aisle-pka-smoke-20261117c was stopped with SIGTERM 17 minutes into the Agent's
first DSH turn and kept no ``agent_process/`` record and no trace: the
session's own export runs when it ends, the stop released the lease first, and
a single long turn had written no snapshot.
"""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.compute.lease import ExecResult
from rsiplat.runner.trace_evidence import ARCHIVE_REL, RECEIPT_REL, AgentEvidenceSpec, CONFIG_ENV, validate_native_trace


class Stop(BaseException):
    """What run_config raises on SIGTERM (ControllerStop), after request_stop()."""


@pytest.fixture
def stop_flag():
    from rsiplat import controller_stop
    controller_stop._STOP.clear()
    yield controller_stop
    controller_stop._STOP.clear()


def _dsh_session(mount: Path, session_id: str) -> Path:
    import zstandard
    folder = mount / "harness/dsh/profile/sessions/--workspace--" / session_id
    folder.mkdir(parents=True)
    rows = [{"type": "session", "version": 3, "id": session_id},
            {"type": "user/message", "seq": 1, "data": {"text": "task"}},
            {"type": "tool/call", "seq": 2, "data": {"name": "read_image", "arguments": {"file_path": "a.png"}}}]
    data = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
    (folder / "session.v3.jsonl.zstd").write_bytes(zstandard.ZstdCompressor().compress(data))
    return folder


def test_the_runner_exports_a_running_sessions_trace_without_starting_it(tmp_path, monkeypatch, capsys):
    from rsiplat.runner.main import main
    mount, work = tmp_path / "mount", tmp_path / "work"
    work.mkdir()
    _dsh_session(mount, "s1")
    monkeypatch.setenv(CONFIG_ENV, json.dumps({"native_trace": "optional"}))
    monkeypatch.setenv("RSI_AGENT_RUNTIME_CONFIG", json.dumps({"mount_root": str(mount)}))
    code = main(["--harness", "dsh", "--workdir", str(work), "--session-id", "s1", "--export-native-trace"])
    assert code == 0, capsys.readouterr()
    receipt = json.loads((work / RECEIPT_REL).read_text())
    assert receipt["ok"] is True and receipt["session_id"] == "s1"
    verified = validate_native_trace(work / ARCHIVE_REL, engine="dsh", session_id="s1", max_bytes=1 << 26)
    assert verified["native_records"] == 3
    # Nothing was started or recorded as a session: no live-env dump, no surface files.
    assert not (work / ".rsi/worker_live_env.json").exists()
    assert sorted(p.name for p in (mount / "harness/dsh").iterdir()) == ["profile"]


def test_the_runner_export_says_so_when_tracing_is_off(tmp_path, monkeypatch, capsys):
    from rsiplat.runner.main import main
    monkeypatch.setenv(CONFIG_ENV, json.dumps({"native_trace": "disabled"}))
    assert main(["--harness", "dsh", "--workdir", str(tmp_path), "--session-id", "s1", "--export-native-trace"]) == 1
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["stop"] == "not_applicable"


def _compute(calls, work, *, stop_flag, interruption):
    class Compute:
        @contextmanager
        def lease(self, spec, **kwargs):
            calls.append("lease")
            try:
                yield "worker"
            finally:
                calls.append("release")

        def exec(self, lease, argv, **kwargs):
            if "--export-native-trace" in argv:
                calls.append("export")
                # What the in-lease runner does: export beside the running session.
                from rsiplat.runner.main import main
                code = main(list(argv[3:]))
                return ExecResult(code, "", "", 1)
            calls.append("session")
            if interruption is Stop:
                stop_flag.request_stop()
            raise interruption("stopped")

        def get(self, lease, path):
            calls.append("get:" + Path(path).name)
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            return Path(path)
    return Compute()


def _run(tmp_path, monkeypatch, compute, work):
    from rsiplat.agent_cpu import run_agent_cpu_worker
    monkeypatch.setattr("rsiplat.agent_cpu.ensure_workspace_git_for_codex_sandbox", lambda *a, **k: None)
    monkeypatch.setattr("rsiplat.agent_cpu.ensure_workspace_agents_for_codex_sandbox", lambda *a, **k: None)
    monkeypatch.setattr("rsiplat.agent_cpu._pull_worker_live_env", lambda *a, **k: None)
    return run_agent_cpu_worker(compute, image="registry.example/agent@sha256:" + "a" * 64, prompt="task",
        harness="dsh", workdir=str(work), host_home=tmp_path / "home", evidence_dir=tmp_path / "host",
        native_evidence=AgentEvidenceSpec(native_trace="optional"), session_id="s1",
        artifacts_resolve=lambda path: path)


def test_a_controller_stop_retains_the_running_sessions_trace_before_release(tmp_path, monkeypatch, stop_flag):
    mount, work = tmp_path / "mount", tmp_path / "work"
    work.mkdir()
    _dsh_session(mount, "s1")
    monkeypatch.setenv(CONFIG_ENV, json.dumps({"native_trace": "optional"}))
    monkeypatch.setenv("RSI_AGENT_RUNTIME_CONFIG", json.dumps({"mount_root": str(mount)}))
    calls = []
    with pytest.raises(Stop):
        _run(tmp_path, monkeypatch, _compute(calls, work, stop_flag=stop_flag, interruption=Stop), work)
    assert calls.index("export") < calls.index("get:session_evidence.tar.gz") < calls.index("release")
    retained = tmp_path / "host/native_trace"
    assert json.loads((retained / "retention_receipt.json").read_text())["retained"] is True
    assert validate_native_trace(retained / "session_evidence.tar.gz", engine="dsh", session_id="s1",
                                 max_bytes=1 << 26)["native_records"] == 3
    record = json.loads((retained / "stop_export.json").read_text())
    assert record["export_exit"] == 0 and record["retained"] is True


def test_an_interruption_that_is_not_a_controller_stop_exports_nothing(tmp_path, monkeypatch, stop_flag):
    work = tmp_path / "work"
    work.mkdir()
    calls = []
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, monkeypatch, _compute(calls, work, stop_flag=stop_flag, interruption=KeyboardInterrupt), work)
    assert "export" not in calls and calls[-1] == "release"


def test_a_stopped_session_still_leaves_its_record(tmp_path, stop_flag):
    from rsiplat.agent_worker import CONTROLLER_STOP, finish_stopped_session
    rows = []
    journal = SimpleNamespace(append=lambda kind, **fields: rows.append((kind, fields)))
    spec = SimpleNamespace(session_id="s1", harness="dsh",
                           evidence=AgentEvidenceSpec(native_trace="optional", native_checkpoint="optional"))
    evidence = tmp_path / "agent_process"
    (evidence / "native_trace").mkdir(parents=True)
    (evidence / "native_trace/retention_receipt.json").write_text(json.dumps(
        {"ok": True, "retained": True, "archive_sha256": "ab" * 32, "native_records": 3}))
    report = finish_stopped_session(journal, evidence, spec)
    assert report["ok"] is False and report["stop"] == CONTROLLER_STOP and report["host_authored"] is True
    assert report["native_evidence"]["retained"] is True
    assert json.loads((evidence / "report.json").read_text())["stop"] == CONTROLLER_STOP
    assert json.loads((evidence / "stdout.log").read_text())["stop"] == CONTROLLER_STOP
    ends = [fields for kind, fields in rows if kind == "agent_session_end"]
    assert ends == [{"session_id": "s1", "ok": False, "stop_reason": CONTROLLER_STOP}]
    assert ("native_trace_retained", ) == tuple(kind for kind, _ in rows if kind == "native_trace_retained")
