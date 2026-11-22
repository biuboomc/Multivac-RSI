"""Configured evidence must correlate native requests, frozen source and Formal."""
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.run_authority import RunAuthority
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, TraceSource, export_native_trace
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from multivac_rsi_evals_ai4ai.ai4ai_dpo_provenance import audit_final_replays
from multivac_rsi.task_package import load_task_package
from test_ai4ai_dpo_evaluation import PACKAGE, patch
from test_ai4ai_dpo_provenance import archive, artifacts

path = Path(__file__).resolve().parents[1] / "scripts/ai4ai_configured_audit_run.py"
spec = importlib.util.spec_from_file_location("configured_dpo_audit", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_audit_jsonl_uses_byte_lf_when_record_contains_unicode_separator(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"message":"a\xe2\x80\xa8b"}\n{"message":"next"}\n')
    assert [row["message"] for row in module.rows(path)] == ["a\u2028b", "next"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root, *, extra_failed=False, native_wrong_id=False, repeated_steps=False):
    package = load_task_package(PACKAGE)
    authority = RunAuthority.from_configuration(package.task_spec, package.host.run_intent).document()
    instruction = b'Full fixed task requirements: long Formal recipe.\n'
    instruction_sha = hashlib.sha256(instruction).hexdigest()
    authority["configuration"]["run_intent"]["evaluation"]["evaluator_runtime"] = {"fingerprint": "fixed-proxy", "instruction_sha256": instruction_sha}
    authority["sha256"] = RunAuthority(authority["configuration"]).fingerprint
    write(root / "control/authority.json", authority)
    write(root / "control/run_config.json", {"agent": {"harness": "dsh", "session_id": "test-session"}})
    write(root / "agent_process/report.json", {"ok": True})
    history, gates, calls = [], [], []
    for number in (1, 2):
        aid = f"att-{number}"
        frozen = root / "heval/frozen_candidates" / aid / "source.patch"
        frozen.parent.mkdir(parents=True)
        patch(frozen, value=number)
        digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
        history.append({"attempt_id": aid, "payload_sha256": digest, "candidate_ref": {"frozen_path": str(frozen)}})
        typed = {"model_fingerprint": digest, "evaluator_fingerprint": "fixed-proxy",
                 "adapter": "ai4ai_dpo_replay", "metrics": {"ifeval_strict_accuracy_public128": .25},
                 "metadata": {"samples": 128, "phase": "proxy", "fresh_retrain": True}}
        raw = {"status": "passed", "offline": True, "score": .25, "n": 128,
               "metric": "ifeval_strict_accuracy_public128", "partial": False,
               "proxy_rows": 128, "artifact": {"weight_sha256": "fixture-proxy-weights"}}
        write(root / "heval/evaluation_runs" / aid / "receipt.json", typed)
        write(root / "heval/evaluation_runs" / aid / "private_replay_receipt.json", raw)
        gates.extend([{"op": "eval.submit_attempt", "attempt_id": aid, "requester": "agent", "ok": True},
                      {"op": "eval.last_result", "attempt_id": aid, "requester": "agent", "ok": True}])
        calls.extend([(f"multivac-rsi eval submit-attempt --kind source_patch --path {aid}.patch --async", aid),
                      ("multivac-rsi eval last-result", aid)])
    if extra_failed:
        gates.insert(2, {"op": "eval.submit_attempt", "attempt_id": "att-failed", "requester": "agent", "ok": True})
        write(root / "heval/evaluation_runs/att-failed/backend_state.json", {"state": "failed"})
    gates.append({"op": "eval.request_final", "attempt_id": "att-1", "requester": "agent", "ok": True})
    calls.append(("multivac-rsi eval request-final --attempt-id att-1", "att-1"))
    write(root / "heval/broker_state.json", {"history": history, "selected_attempt_id": "att-1", "saw_last_result": True})
    (root / "gate_audit.jsonl").write_text("\n".join(json.dumps(row) for row in gates))
    source = root / "trace-source"
    source.mkdir()
    native = []
    for step, (command, aid) in enumerate(calls):
        if repeated_steps:
            step = 0
        native.extend([{"type": "tool/call", "data": {"step": step, "name": "bash", "arguments": {"command": command}}},
                       {"type": "tool/result", "data": {"step": step, "message": {"text": "att-wrong" if native_wrong_id else aid}}}])
    (source / "native.jsonl").write_text("\n".join(json.dumps(row) for row in native))
    (source / "events.jsonl").write_text(json.dumps({"event": "sdk_event", "session_id": "test-session", "data": {"type": "tool/call"}}))
    harness = SimpleNamespace(capabilities=lambda: SimpleNamespace(name="dsh", native_trace_export=True),
        trace_sources=lambda session: (TraceSource(source, "native.jsonl", "native/session.jsonl"),
                                      TraceSource(source, "events.jsonl", "harness_events.jsonl", kind="sdk_events")))
    trace_root = root / "agent_process/native_trace"
    receipt = export_native_trace(harness, session_id="test-session", destination=trace_root / "session_evidence.tar.gz",
                                  spec=AgentEvidenceSpec(native_trace="required"))
    write(trace_root / "retention_receipt.json", {**receipt, "retained": True})
    replay_root = root / "formal_host"
    store = ArtifactStore(replay_root / "artifacts")
    fixed = root / "control/replay_source/train.py"
    fixed.parent.mkdir(parents=True)
    fixed.write_bytes(b"fixed source")
    source_files = {"train.py": hashlib.sha256(fixed.read_bytes()).hexdigest()}
    write(root / "control/dpo_protocol.json", {"model_sha256": "fixed-model", "source_files": source_files, "instruction_sha256": instruction_sha})
    (root/'control/upstream_instruction.md').write_bytes(instruction)
    stage = root/'agent_stage/.rsi'
    stage.mkdir(parents=True)
    (stage/'upstream_instruction.md').write_bytes(instruction)
    write(stage/'inventory.json', {'upstream_instruction_sha256': instruction_sha})
    raws = []
    for token, purpose, digest in (("0123456789", "baseline", None), ("1234567890", "candidate", history[0]["payload_sha256"])):
        artifact_dir = root / token
        artifact_dir.mkdir()
        training, scoring, raw = artifacts(artifact_dir)
        train_ref, score_ref = store.add_path(training), store.add_path(scoring)
        replay = replay_root / "ai4ai_dpo_replay" / token
        replay.mkdir(parents=True)
        source_archive = archive(replay / "source.tar.gz", {"workspace/train.py": b"fixed source"})
        write(replay / "replay_manifest.json", {"schema_version": "multivac_rsi.ai4ai_replay_manifest.v1", "token": token,
            "phase": "formal", "purpose": purpose, "patch_sha256": digest,
            "source_archive_sha256": hashlib.sha256(source_archive.read_bytes()).hexdigest(),
            "checkpoint_artifact": Ai4aiDpoLeaseRunner._artifact_metadata(train_ref), "fixed_model_sha256": "fixed-model",
            "source_files": source_files})
        write(replay / "score_receipt.json", raw)
        write(replay_root / "ai4ai_dpo_evidence" / token / "artifact_ref.json", {"artifact": asdict(score_ref)})
        raws.append(raw)
    write(root / "formal_evaluation/baseline_receipt.json", raws[0])
    write(root / "formal_evaluation/selected/private_replay_receipt.json", raws[1])
    write(root / "formal_evaluation/selected/receipt.json", {"model_fingerprint": history[0]["payload_sha256"],
        "adapter": "ai4ai_dpo_replay", "metadata": {"phase": "formal", "samples": 413},
        "metrics": {"ifeval_strict_accuracy_hidden413": raws[1]["score"]}})
    provenance = audit_final_replays(replay_root, history[0]["payload_sha256"], *raws)
    write(root / "formal_evaluation/summary.json", {"ok": True, "attempt_id": "att-1", "candidate_sha256": history[0]["payload_sha256"],
        "score": raws[1]["score"], "baseline_score": raws[0]["score"], "artifact_provenance": provenance})
    return root


@pytest.mark.parametrize("extra_failed", [False, True])
def test_consistent_evidence_and_terminal_retry_do_not_claim_research_acceptance(tmp_path, extra_failed):
    root = fixture(tmp_path, extra_failed=extra_failed)
    result = module.audit(root)
    assert result["runtime_consistency_passed"] is True, result
    assert result["research_acceptance"] is False and result["review_still_required"]


def test_repeated_native_step_numbers_do_not_pair_with_later_turn_results(tmp_path):
    root = fixture(tmp_path, repeated_steps=True)
    assert module.audit(root)["runtime_consistency_passed"] is True


@pytest.mark.parametrize("tamper", ["host_submit", "wrong_feedback", "proxy_weights", "frozen_source", "wrong_final", "live_retry", "wrong_native", "wrong_public_formal"])
def test_wrong_identity_missing_feedback_or_native_chain_fails_closed(tmp_path, tamper):
    root = fixture(tmp_path, extra_failed=tamper == "live_retry", native_wrong_id=tamper == "wrong_native")
    if tamper in {"host_submit", "wrong_feedback"}:
        values = module.rows(root / "gate_audit.jsonl")
        if tamper == "host_submit":
            values[0]["requester"] = "host"
        else:
            values[1]["attempt_id"] = "att-unknown"
        (root / "gate_audit.jsonl").write_text("\n".join(json.dumps(row) for row in values))
    if tamper == "proxy_weights":
        path = root / "heval/evaluation_runs/att-1/receipt.json"
        value = module.read(path)
        value["model_fingerprint"] = "wrong-source"
        write(path, value)
    if tamper == "frozen_source":
        (root / "heval/frozen_candidates/att-1/source.patch").write_text("bad patch")
    if tamper == "wrong_final":
        path = root / "formal_evaluation/summary.json"
        value = module.read(path)
        value["attempt_id"] = "att-2"
        write(path, value)
    if tamper == "live_retry":
        write(root / "heval/evaluation_runs/att-failed/backend_state.json", {"state": "running"})
    if tamper == "wrong_public_formal":
        path = root / "formal_evaluation/selected/receipt.json"
        value = module.read(path)
        value["metrics"]["ifeval_strict_accuracy_hidden413"] = .01
        write(path, value)
    assert module.audit(root)["runtime_consistency_passed"] is False


def test_live_or_missing_run_is_incomplete_and_outputs_only_diagnostic_types(tmp_path):
    result = module.audit(tmp_path)
    assert result["runtime_consistency_passed"] is False and result["research_acceptance"] is False
    assert all(isinstance(value, str) for value in result["diagnostic_types"].values())


@pytest.mark.parametrize('target', ['control', 'agent', 'protocol-and-files'])
def test_task_requirement_tampering_cannot_rebind_frozen_authority(tmp_path, target):
    root = fixture(tmp_path)
    changed = b'different task requirement\n'
    if target in {'control', 'protocol-and-files'}:
        (root/'control/upstream_instruction.md').write_bytes(changed)
    if target in {'agent', 'protocol-and-files'}:
        (root/'agent_stage/.rsi/upstream_instruction.md').write_bytes(changed)
    if target == 'protocol-and-files':
        digest = hashlib.sha256(changed).hexdigest()
        protocol = module.read(root/'control/dpo_protocol.json')
        protocol['instruction_sha256'] = digest
        write(root/'control/dpo_protocol.json', protocol)
        write(root/'agent_stage/.rsi/inventory.json', {'upstream_instruction_sha256': digest})
    result = module.audit(root)
    assert result['checks']['frozen_upstream_task_requirements'] is False
    assert result['runtime_consistency_passed'] is False
    assert result['research_acceptance'] is False


def recovery_fixture(root, monkeypatch, *, alter_prefix=False):
    """Real archive/digest validation, with identity decoder (not a zstd test)."""
    from multivac_rsi.runner.native_checkpoint import export_native_checkpoint
    monkeypatch.setattr('multivac_rsi.runner.native_checkpoint._decode', lambda raw, fmt, limit: raw)
    monkeypatch.setattr(module, '_decode', lambda raw, fmt, limit: raw)
    config = {'agent': {'harness': 'dsh', 'session_id': 'test-session', 'worker': {'workdir': '/workspace'}}}
    write(root/'agent_process/report.json', {'ok': False, 'stop': 'execution_error'})
    workspace = root/'workspace'; workspace.mkdir()
    write(root/'rsi_mount.json', {'host_root': str(workspace)})
    records = [{'type': 'session', 'version': 3, 'id': 'test-session', 'cwd': '/workspace'},
               {'seq': 0, 'type': 'turn/start'},
               {'seq': 1, 'type': 'user/message', 'data': {'source': {'kind': 'user'},
                'content': [{'type': 'text', 'text': 'continue original task'}]}},
               {'seq': 2, 'type': 'turn/end'}]
    source = root/'checkpoint-source'
    path = source/'sessions/day/test-session/session.v3.jsonl.zstd'
    path.parent.mkdir(parents=True)
    def export(destination):
        path.write_bytes(b'\n'.join(json.dumps(row).encode() for row in records))
        harness = SimpleNamespace(capabilities=lambda: SimpleNamespace(name='dsh', native_checkpoint_export=True),
            trace_sources=lambda sid: (TraceSource(source, path.relative_to(source).as_posix(),
                'native/session.jsonl', format='zstd_jsonl'),))
        return export_native_checkpoint(harness, session_id='test-session', destination=destination, max_bytes=67108864)
    checkpoint = root/'original-checkpoint.tar.gz'
    original = export(checkpoint)
    parent = root/'control/resumes'/original['archive_sha256']
    episode = parent/'retry-0001'
    request = {'schema_version': 'multivac_rsi.run_resume.v1', 'mode': 'native_checkpoint_new_worker',
        'input_source': 'repeat_last_submitted_native_input', 'session_id': 'test-session',
        'successor_native_checkpoint': 'required', 'checkpoint': str(checkpoint),
        'checkpoint_sha256': original['archive_sha256'], 'workspace': str(workspace),
        'input_seq': 1, 'prompt_sha256': hashlib.sha256(b'continue original task').hexdigest()}
    write(parent/'request.json', request)
    write(parent/'outcome.json', {'terminal': True, 'phase': 'failed_before_worker_ready'})
    write(episode/'request.json', {**request, 'retry_preexecution': True})
    write(episode/'outcome.json', {'terminal': True, 'phase': 'runtime_entered', 'worker_ready': True})
    write(episode/'agent_lease_ready.json', {'session_id': 'test-session', 'evaluation_bound': True,
                                          'workspace': {'host_root': str(workspace)}})
    (root/'monitor_trajectory.jsonl').write_text(json.dumps({**request, 'event': 'run_continuation_requested'}))
    records.extend([{'seq': 3, 'type': 'turn/start'}, {'seq': 4, 'type': 'turn/end'}])
    if alter_prefix:
        records[2]['data']['content'][0]['text'] = 'different original task'
    agent_root = episode/'agent_process'
    successor = export(agent_root/'native_checkpoint/native_checkpoint.tar.gz')
    write(agent_root/'native_checkpoint/retention_receipt.json', {**successor, 'retained': True})
    report = {'ok': True, 'session_id': 'test-session', 'native_checkpoint': successor}
    write(agent_root/'report.json', report); write(episode/'report.json', report)
    return config, episode, agent_root


def test_recovery_selects_explicit_bound_successor_and_preserves_failure(tmp_path, monkeypatch):
    config, episode, agent_root = recovery_fixture(tmp_path, monkeypatch)
    outer = module.read(episode/'report.json')
    write(episode/'report.json', {**outer, 'task_finalization': {'ok': True}})
    assert module.recovered_agent_root(tmp_path, episode, config) == agent_root
    assert module.read(tmp_path/'agent_process/report.json')['ok'] is False


@pytest.mark.parametrize('tamper', ['session', 'checkpoint', 'prompt', 'monitor', 'workspace',
                                  'retry', 'entered', 'retention', 'report', 'outside', 'prefix'])
def test_recovery_rejects_unrelated_or_tampered_episode(tmp_path, monkeypatch, tamper):
    config, episode, agent_root = recovery_fixture(tmp_path, monkeypatch, alter_prefix=tamper == 'prefix')
    if tamper in {'session', 'checkpoint', 'prompt', 'workspace', 'retry'}:
        request = module.read(episode/'request.json')
        key, value = {'session': ('session_id', 'other'), 'checkpoint': ('checkpoint_sha256', 'wrong'),
            'prompt': ('prompt_sha256', 'wrong'), 'workspace': ('workspace', str(tmp_path.parent)),
            'retry': ('retry_preexecution', False)}[tamper]
        request[key] = value; write(episode/'request.json', request)
    elif tamper == 'monitor':
        (tmp_path/'monitor_trajectory.jsonl').write_text('{}')
    elif tamper == 'entered':
        write(episode.parent/'outcome.json', {'terminal': True, 'phase': 'runtime_entered'})
    elif tamper == 'retention':
        write(agent_root/'native_checkpoint/retention_receipt.json', {'retained': False})
    elif tamper == 'report':
        write(episode/'report.json', {'ok': True})
    elif tamper == 'outside':
        episode = tmp_path.parent
    with pytest.raises((ValueError, OSError)):
        module.recovered_agent_root(tmp_path, episode, config)
