"""Evidence must survive worker release, with identity and secret checks."""
from contextlib import contextmanager
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tarfile

import pytest

from multivac_rsi.agent_cpu import run_agent_cpu_worker
from multivac_rsi.agent_process import session_report
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.runner.harness import HarnessCapabilities
from multivac_rsi.runner.trace_evidence import (
    ARCHIVE_REL, RECEIPT_REL, AgentEvidenceSpec, TraceEvidenceError, TraceSource,
    export_native_trace, validate_native_trace,
)
from multivac_rsi.trace_retention import retain_local_native_trace


def harness(root):
    file = root / "events.jsonl"
    file.write_text("\n".join(json.dumps(row) for row in [
        {"event": "run_turn", "session_id": "other", "prompt": "OTHER_SESSION_CONTENT"},
        {"event": "sdk_event", "session_id": "one", "data": {"type": "tool/call", "arguments": "known-driver-secret scoped-gate-secret sk-unknownsecret123"}},
        {"event": "sdk_event", "session_id": "one", "data": {"type": "tool/result", "authorization": "Bearer unknownvalue"}},
    ]) + "\n")
    return SimpleNamespace(capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True),
        trace_sources=lambda session: (TraceSource(root, file.name, "sdk.jsonl", kind="sdk_events"),))


def exported(root):
    sdk = harness(root)
    spec = AgentEvidenceSpec(native_trace="required", trace_content="sanitized")
    archive = root / ARCHIVE_REL
    receipt = export_native_trace(sdk, session_id="one", destination=archive, spec=spec,
                                   secrets=("known-driver-secret", "scoped-gate-secret"))
    (root / RECEIPT_REL).write_text(json.dumps(receipt))
    return archive, spec


def test_scoped_export_redacts_credentials_and_preserves_actual_tool_records(tmp_path):
    archive, spec = exported(tmp_path)
    verified = validate_native_trace(archive, engine="dsh", session_id="one", max_bytes=spec.max_bytes,
        secrets=("known-driver-secret", "scoped-gate-secret"))
    assert verified["native_records"] == 2
    with tarfile.open(archive) as reader:
        text = reader.extractfile("sdk.jsonl").read().decode()
    assert "OTHER_SESSION_CONTENT" not in text
    assert "known-driver-secret" not in text and "scoped-gate-secret" not in text and "sk-unknownsecret123" not in text
    assert "tool/call" in text and "tool/result" in text
    if os.name == "posix":
        assert archive.stat().st_mode & 0o777 == 0o600


def test_wrong_session_or_engine_cannot_be_retained(tmp_path):
    archive, spec = exported(tmp_path)
    with pytest.raises(TraceEvidenceError, match="identity"):
        validate_native_trace(archive, engine="dsh", session_id="another", max_bytes=spec.max_bytes)
    with pytest.raises(TraceEvidenceError, match="identity"):
        validate_native_trace(archive, engine="wrong", session_id="one", max_bytes=spec.max_bytes)


def test_changed_record_bytes_fail_integrity(tmp_path):
    archive, spec = exported(tmp_path)
    with tarfile.open(archive) as reader:
        data = {member.name: reader.extractfile(member).read() for member in reader.getmembers()}
    data["sdk.jsonl"] += b'{"type":"forged"}\n'
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(tampered, "w:gz") as writer:
        for name, blob in data.items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            writer.addfile(info, io.BytesIO(blob))
    with pytest.raises(TraceEvidenceError, match="integrity"):
        validate_native_trace(tampered, engine="dsh", session_id="one", max_bytes=spec.max_bytes)


def test_export_byte_limit_or_no_native_events_fail_without_archive(tmp_path):
    sdk = harness(tmp_path)
    with pytest.raises(TraceEvidenceError, match="bounded|limit"):
        export_native_trace(sdk, session_id="one", destination=tmp_path / "small.tar.gz", spec=AgentEvidenceSpec(max_bytes=8))
    assert not (tmp_path / "small.tar.gz").exists()
    with pytest.raises(TraceEvidenceError, match="no SDK/session"):
        export_native_trace(sdk, session_id="missing", destination=tmp_path / "missing.tar.gz", spec=AgentEvidenceSpec())


def test_unicode_line_separator_inside_native_json_does_not_split_record(tmp_path):
    (tmp_path / 'session.jsonl').write_text(
        json.dumps({'type':'tool/call','data':{'content':'before\u2028after'}},
                   ensure_ascii=False)+'\n',encoding='utf-8')
    sdk = SimpleNamespace(
        capabilities=lambda: HarnessCapabilities('dsh', True, native_trace_export=True),
        trace_sources=lambda _session: (TraceSource(tmp_path,'session.jsonl','native/session.jsonl'),))
    archive=tmp_path/'recovered.tar.gz'
    receipt=export_native_trace(sdk,session_id='one',destination=archive,
                                spec=AgentEvidenceSpec(native_trace='required'))
    assert receipt['native_records']==1
    assert validate_native_trace(archive,engine='dsh',session_id='one',
                                 max_bytes=AgentEvidenceSpec().max_bytes)['native_records']==1


def native_session(root, rows, engine="claude-code"):
    (root / "session.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return SimpleNamespace(capabilities=lambda: HarnessCapabilities(engine, True, native_trace_export=True),
        trace_sources=lambda _session: (TraceSource(root, "session.jsonl", "native/session.jsonl"),))


def test_original_trace_redacts_a_printed_credential_in_place(tmp_path):
    # An Agent that prints its environment puts its scoped driver credential in a tool result.
    sdk = native_session(tmp_path, [{"type": "user", "content": "run env"},
        {"type": "user", "content": "ANTHROPIC_AUTH_TOKEN=scoped-driver-secret\nPATH=/bin"}])
    archive = tmp_path / "evidence.tar.gz"
    receipt = export_native_trace(sdk, session_id="one", destination=archive,
        spec=AgentEvidenceSpec(native_trace="required"), secrets=("scoped-driver-secret",))
    assert receipt["redacted_credentials"] == 1
    assert validate_native_trace(archive, engine="claude-code", session_id="one", max_bytes=AgentEvidenceSpec().max_bytes,
        secrets=("scoped-driver-secret",))["native_records"] == 2
    with tarfile.open(archive) as reader:
        text = reader.extractfile("native/session.jsonl").read().decode()
    assert text == (tmp_path / "session.jsonl").read_text().replace("scoped-driver-secret", "[REDACTED]")


def test_credential_that_cannot_be_replaced_in_place_still_fails(tmp_path):
    # JSON escapes the non-ASCII character, so the raw bytes never hold the value.
    sdk = native_session(tmp_path, [{"type": "user", "content": "scoped-driver-secrét"}])
    with pytest.raises(TraceEvidenceError, match="could not be redacted"):
        export_native_trace(sdk, session_id="one", destination=tmp_path / "evidence.tar.gz",
            spec=AgentEvidenceSpec(native_trace="required"), secrets=("scoped-driver-secrét",))
    assert not (tmp_path / "evidence.tar.gz").exists()


def test_retention_receipt_names_the_failed_check(tmp_path):
    (tmp_path / ".rsi").mkdir()
    (tmp_path / RECEIPT_REL).write_text(json.dumps({"ok": False, "engine": "dsh", "session_id": "one",
        "error_type": "TraceEvidenceError", "error": "native trace exceeds byte limit"}))
    retain_local_native_trace(tmp_path, destination=tmp_path / "kept", engine="dsh", session_id="one", spec=AgentEvidenceSpec())
    receipt = json.loads((tmp_path / "kept/retention_receipt.json").read_text())
    assert receipt["error"] == "worker did not export the requested native session"
    assert receipt["worker_error"] == "native trace exceeds byte limit"


def test_optional_missing_evidence_records_failure_required_raises(tmp_path):
    optional = retain_local_native_trace(tmp_path, destination=tmp_path / "optional", engine="dsh", session_id="one", spec=AgentEvidenceSpec())
    assert optional["retained"] is False
    with pytest.raises(TraceEvidenceError, match="required"):
        retain_local_native_trace(tmp_path, destination=tmp_path / "required", engine="dsh", session_id="one",
                                 spec=AgentEvidenceSpec(native_trace="required"))
    assert json.loads((tmp_path / "required/retention_receipt.json").read_text())["ok"] is False


@pytest.mark.skipif(os.name != "posix", reason="Unix atomic no-follow source read")
def test_linked_trace_source_is_rejected(tmp_path):
    sdk = harness(tmp_path)
    original = tmp_path / "events.jsonl"
    original.rename(tmp_path / "real.jsonl")
    original.symlink_to(tmp_path / "real.jsonl")
    with pytest.raises((OSError, TraceEvidenceError)):
        export_native_trace(sdk, session_id="one", destination=tmp_path / "linked.tar.gz", spec=AgentEvidenceSpec())


@pytest.mark.parametrize("missing", [False, True])
def test_worker_gets_native_archive_before_release_and_preserves_agent_outcome(tmp_path, monkeypatch, missing):
    work = tmp_path / "worker"
    work.mkdir()
    if not missing:
        archive, spec = exported(work)
    else:
        spec = AgentEvidenceSpec(native_trace="required")
    calls = []
    class Compute:
        @contextmanager
        def lease(self, spec, **kwargs):
            calls.append("lease")
            try:
                yield "owned-worker"
            finally:
                calls.append("release")
        def exec(self, lease, argv, **kwargs):
            calls.append("exec")
            return ExecResult(0, json.dumps({"ok": True, "stop": "agent"}), "", 1)
        def get(self, lease, path):
            calls.append("get:" + Path(path).name)
            if not Path(path).is_file():
                raise FileNotFoundError()
            return Path(path)
    monkeypatch.setattr("multivac_rsi.agent_cpu.ensure_workspace_git_for_codex_sandbox", lambda *args, **kw: None)
    monkeypatch.setattr("multivac_rsi.agent_cpu.ensure_workspace_agents_for_codex_sandbox", lambda *args, **kw: None)
    monkeypatch.setattr("multivac_rsi.agent_cpu._pull_worker_live_env", lambda *args, **kw: None)
    result = run_agent_cpu_worker(Compute(),image="registry.example/agent@sha256:"+"a"*64, prompt="task", harness="dsh", workdir=str(work), host_home=tmp_path / "different-home",
        evidence_dir=tmp_path / "host", native_evidence=spec, session_id="one", artifacts_resolve=lambda path: path)
    assert calls[-1] == "release"
    assert calls.index("get:session_evidence_receipt.json") < calls.index("release")
    report = session_report(result.stdout, result.exit_code, session_id="one")
    if missing:
        assert report["ok"] is False and report["stop"] == "evidence_capture_error"
        assert report["agent_report"]["ok"] is True
    else:
        assert calls.index("get:session_evidence.tar.gz") < calls.index("release")
        assert report["ok"] is True
        retained = tmp_path / "host/native_trace/session_evidence.tar.gz"
        # Ephemeral worker files can disappear after release; Host remains valid.
        (work / ARCHIVE_REL).unlink()
        (work / RECEIPT_REL).unlink()
        assert validate_native_trace(retained, engine="dsh", session_id="one", max_bytes=spec.max_bytes)["native_records"] == 2


def test_evidence_failure_keeps_provider_refusal_in_agent_report():
    source = '\n'.join(json.dumps(row) for row in [
        {"ok": False, "stop": "provider_refusal", "error_kind": "provider_refusal"},
        {"ok": False, "stop": "evidence_capture_error"},
        {"ok": False, "stop": "evidence_capture_error"},
    ])
    report = session_report(source, 2, session_id="one")
    assert report["agent_report"]["stop"] == "provider_refusal"


@pytest.mark.parametrize("value", [{"native_trace": "silent"}, {"max_bytes": True}, {"max_bytes": 0}, {"unknown": 1}])
def test_invalid_evidence_configuration_rejected(value):
    with pytest.raises(ValueError):
        AgentEvidenceSpec.from_mapping(value)


@pytest.mark.parametrize("source_name", ["OPENAI_API_KEY", "MY_CREDENTIAL"])
def test_driver_credential_alias_survives_gateway_without_forwarding_custom_source(tmp_path, monkeypatch, source_name):
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.agent_process import AgentProcessSpec, DRIVER_CREDENTIAL_ENV, configured_agent_env
    from multivac_rsi.compute.gateway import PolicyGateway
    monkeypatch.setenv(source_name, "configured-driver-credential")
    spec = AgentProcessSpec(harness="dsh", driver=AgentDriverSpec(
        kind="local_serve", base_url="http://local-model/v1", model="controller", api_key_env=source_name))
    supplied = configured_agent_env(spec)
    merged = PolicyGateway._merge_env({}, supplied)
    assert source_name not in merged
    assert merged[DRIVER_CREDENTIAL_ENV] == "configured-driver-credential"
    runtime = json.loads(merged["RSI_AGENT_RUNTIME_CONFIG"])
    assert runtime["agent_driver"]["api_key_env"] == DRIVER_CREDENTIAL_ENV
    assert spec.driver.api_key_env == source_name


def test_required_native_capability_fails_before_running_harness(tmp_path, monkeypatch, capsys):
    from multivac_rsi.runner.main import _run_harness
    called = []
    fake = SimpleNamespace(capabilities=lambda: HarnessCapabilities("custom", True),
        start=lambda **kwargs: called.append("start"))
    monkeypatch.setattr("multivac_rsi.runner.main.load_harness", lambda name: fake)
    args = SimpleNamespace(harness="custom")
    assert _run_harness(args, tmp_path, evidence=AgentEvidenceSpec(native_trace="required")) == 2
    assert called == []
    assert "evidence_capability_error" in capsys.readouterr().out
