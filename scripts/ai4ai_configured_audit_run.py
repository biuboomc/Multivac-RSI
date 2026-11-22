#!/usr/bin/env python3
"""Read-only configured DPO consistency audit; never claim research acceptance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from multivac_rsi.iteration_stop import IterationStop, budget_mapping
from multivac_rsi.run_authority import RunAuthority, SCHEMA_VERSION
from multivac_rsi.runner.trace_evidence import validate_native_trace
from multivac_rsi.runner.trace_evidence import _decode
from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
from multivac_rsi_evals_ai4ai.ai4ai_dpo import validate_receipt, validate_source_patch
from multivac_rsi_evals_ai4ai.ai4ai_dpo_provenance import audit_final_replays


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()]


def checkpoint_rows(path, verified, max_bytes):
    with tarfile.open(path) as archive:
        raw = archive.extractfile(verified['session_relative_path']).read()
    return [json.loads(line) for line in _decode(raw, 'zstd_jsonl', max_bytes).split(b'\n') if line.strip()]


def recovered_agent_root(run, episode, config):
    """Explicit, retained continuation evidence; never auto-pick a successful run.

    This proves consistency of retained Host records, not their authenticity
    against a hostile Host or a writer able to replace all control-plane files.
    """
    run = run.resolve()
    requested = run / episode
    if requested.is_symlink():
        raise ValueError('recovery episode cannot be a symlink')
    episode = requested.resolve(strict=True)
    relative = episode.relative_to(run / 'control/resumes')
    if len(relative.parts) not in {1, 2}:
        raise ValueError('unexpected continuation episode layout')
    if any((run / 'control/resumes' / Path(*relative.parts[:n])).is_symlink()
           for n in range(1, len(relative.parts) + 1)):
        raise ValueError('recovery episode traverses a symlink')
    request = read(episode / 'request.json')
    agent = config['agent']
    if (request.get('schema_version') != 'multivac_rsi.run_resume.v1'
            or request.get('mode') != 'native_checkpoint_new_worker'
            or request.get('input_source') != 'repeat_last_submitted_native_input'
            or request.get('session_id') != agent['session_id']
            or request.get('successor_native_checkpoint') != 'required'
            or relative.parts[0] != request.get('checkpoint_sha256')):
        raise ValueError('recovery request identity differs')
    original = read(run / 'agent_process/report.json')
    if original.get('ok') is not False or original.get('stop') in {'agent', 'attempts', 'wall_time'}:
        raise ValueError('recovery predecessor is not failed')
    if len(relative.parts) == 2:
        retry = relative.parts[1]
        if not retry.startswith('retry-') or len(retry) != 10 or not retry[6:].isdigit() or int(retry[6:]) < 1:
            raise ValueError('invalid retry identity')
        if request.get('retry_preexecution') is not True:
            raise ValueError('retry was not explicitly requested')
        parent = episode.parent
        first = read(parent / 'request.json')
        if any(first.get(key) != request.get(key) for key in
               ('checkpoint', 'checkpoint_sha256', 'workspace', 'session_id', 'input_seq', 'prompt_sha256')):
            raise ValueError('retry binding differs from original request')
        number = int(retry[6:])
        previous = parent if number == 1 else parent / f'retry-{number-1:04d}'
        outcome = read(previous / 'outcome.json')
        if outcome.get('terminal') is not True or outcome.get('phase') != 'failed_before_worker_ready' or (previous / 'agent_lease_ready.json').exists():
            raise ValueError('retry predecessor entered execution')
    checkpoint = Path(request['checkpoint'])
    if checkpoint.is_symlink() or not checkpoint.resolve().is_relative_to(run):
        raise ValueError('checkpoint is outside this run')
    limit = agent.get('evidence', {}).get('max_bytes', 67108864)
    verified = validate_native_checkpoint(checkpoint, session_id=agent['session_id'], max_bytes=limit)
    # RunConfig.to_dict() serializes worker settings inside agent, not at root.
    if verified['archive_sha256'] != request['checkpoint_sha256'] or verified['cwd'] != agent['worker']['workdir']:
        raise ValueError('checkpoint binding differs')
    predecessor = checkpoint_rows(checkpoint, verified, limit)
    inputs = [row for row in predecessor if row.get('type') == 'user/message'
              and row.get('data', {}).get('source', {}).get('kind') == 'user']
    last = inputs[-1]
    content = last['data']['content']
    if (len(content) != 1 or content[0].get('type') != 'text'
            or last['seq'] != request['input_seq']
            or hashlib.sha256(content[0]['text'].encode()).hexdigest() != request['prompt_sha256']):
        raise ValueError('resumed input differs from checkpoint')
    workspace = Path(request['workspace'])
    if workspace.is_symlink() or workspace.resolve().parent != run:
        raise ValueError('retained workspace differs')
    marker = run / 'rsi_mount.json'
    binding = read(marker) if marker.is_file() else read(run / 'control/agent_lease_ready.json')['workspace']
    if Path(binding['host_root']).resolve() != workspace.resolve():
        raise ValueError('original workspace binding differs')
    ready = read(episode / 'agent_lease_ready.json')
    outcome = read(episode / 'outcome.json')
    if (ready.get('session_id') != agent['session_id'] or ready.get('evaluation_bound') is not True
            or Path(ready['workspace']['host_root']).resolve() != workspace.resolve()
            or outcome.get('terminal') is not True or outcome.get('phase') != 'runtime_entered'
            or outcome.get('worker_ready') is not True):
        raise ValueError('recovery worker binding differs')
    if not any(row.get('event') == 'run_continuation_requested'
               and all(row.get(key) == request[key] for key in
                       ('session_id', 'mode', 'checkpoint_sha256', 'input_seq', 'prompt_sha256'))
               for row in rows(run / 'monitor_trajectory.jsonl')):
        raise ValueError('recovery lacks Monitor request binding')
    root = episode / 'agent_process'
    report = read(root / 'report.json')
    # The outer Host report adds fixed task finalization after the Agent exits.
    # Its provenance is checked separately below by the Formal audit.
    outer = read(episode / 'report.json')
    agent_fields = lambda value: {key: item for key, item in value.items() if key != 'task_finalization'}
    if report.get('ok') is not True or report.get('session_id') != agent['session_id'] or agent_fields(outer) != agent_fields(report):
        raise ValueError('recovery successful report differs')
    successor_path = root / 'native_checkpoint/native_checkpoint.tar.gz'
    successor = validate_native_checkpoint(successor_path, session_id=agent['session_id'], max_bytes=limit)
    retention = read(root / 'native_checkpoint/retention_receipt.json')
    if retention.get('retained') is not True or any(retention.get(key) != successor[key] for key in
            ('archive_sha256', 'session_sha256', 'minimum_seq')):
        raise ValueError('successor checkpoint retention differs')
    if any(report.get('native_checkpoint', {}).get(key) != successor[key] for key in
            ('archive_sha256', 'session_sha256', 'minimum_seq')):
        raise ValueError('successor report checkpoint differs')
    next_rows = checkpoint_rows(successor_path, successor, limit)
    if len(next_rows) <= len(predecessor) or next_rows[:len(predecessor)] != predecessor:
        raise ValueError('successor does not extend the exact predecessor')
    return root


def native_calls(archive_path, *, engine, session_id, max_bytes):
    verified = validate_native_trace(archive_path, engine=engine, session_id=session_id, max_bytes=max_bytes)
    with tarfile.open(archive_path) as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
        native = [entry for entry in manifest["files"] if entry["kind"] == "native_jsonl"]
        if len(native) != 1 or not any(entry["kind"] == "sdk_events" for entry in manifest["files"]):
            raise ValueError("configured DSH audit requires canonical and native session evidence")
        events = [json.loads(line) for line in archive.extractfile(native[0]["path"]).read().split(b"\n") if line.strip()]
    calls = []
    for index, event in enumerate(events):
        data = event.get("data", {})
        if event.get("type") != "tool/call" or data.get("name") != "bash":
            continue
        arguments = data.get("arguments", {})
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        following = []
        for item in events[index + 1:]:
            if item.get("type") == "tool/call" and item.get("data", {}).get("step") == data.get("step"):
                break
            following.append(item)
        results = [item for item in following if item.get("type") == "tool/result"
                   and item.get("data", {}).get("step") == data.get("step")]
        # Ambiguous parallel tool calls require manual correlation, not an
        # invented successful pairing. Raw text stays private in this helper.
        if len(results) != 1:
            continue
        calls.append((str(arguments.get("command", "")), json.dumps(results[0]["data"])))
    return verified, calls


def audit(run: Path, *, episode: Path | None = None):
    run = run.resolve()
    checks, diagnostics = {}, {}
    def check(name, action):
        try:
            checks[name] = action() is True
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, tarfile.TarError) as error:
            checks[name] = False
            diagnostics[name] = type(error).__name__
    context = {}
    def authority():
        document = read(run / "control/authority.json")
        configured = RunAuthority(document["configuration"])
        context["intent"] = configured.to_dict()["run_intent"]
        context["config"] = read(run / "control/run_config.json")
        # Either spelling: this audit reads authorities frozen before the
        # Agent's iteration budget got a name of its own.
        context["stop"] = IterationStop.from_mapping(
            budget_mapping(context["intent"], label="audited run intent iteration budget"))
        return (document["schema_version"] == SCHEMA_VERSION and document["sha256"] == configured.fingerprint
                and context["intent"]["ownership"] == "agent_owned")
    check("frozen_authority", authority)
    def requirements():
        protocol = read(run / "control/dpo_protocol.json")
        expected = context['intent']['evaluation']['evaluator_runtime']['instruction_sha256']
        control = (run / "control/upstream_instruction.md").read_bytes()
        staged = (run / "agent_stage/.rsi/upstream_instruction.md").read_bytes()
        inventory = read(run / "agent_stage/.rsi/inventory.json")
        return (protocol['instruction_sha256'] == expected
                and hashlib.sha256(control).hexdigest() == expected and control == staged
                and inventory["upstream_instruction_sha256"] == expected)
    check("frozen_upstream_task_requirements", requirements)
    context['agent_root'] = run / 'agent_process'
    if episode is not None:
        def recovery():
            context['agent_root'] = recovered_agent_root(run, episode, context['config'])
            return True
        check('explicit_recovery_binding', recovery)
    check("successful_agent_session", lambda: read(context['agent_root'] / "report.json").get("ok") is True)
    gate = []
    try:
        gate = rows(run / "gate_audit.jsonl")
        context["broker"] = read(run / "heval/broker_state.json")
        context["history"] = context["broker"]["history"]
    except (OSError, ValueError, KeyError) as error:
        diagnostics["broker_and_gate"] = type(error).__name__
    def iterations():
        ids = [entry["attempt_id"] for entry in context["history"]]
        stop = context["stop"]
        return len(ids) == len(set(ids)) and len(ids) >= stop.min_attempts and (
            stop.mode != "attempts" or len(ids) <= stop.max_attempts)
    check("configured_completed_iterations", iterations)
    def submissions():
        accepted = [entry for entry in gate if entry.get("op") == "eval.submit_attempt" and entry.get("ok") is True]
        ids = [entry["attempt_id"] for entry in context["history"]]
        positions = []
        for attempt_id in ids:
            matches = [index for index, event in enumerate(gate) if event in accepted and event.get("attempt_id") == attempt_id]
            if len(matches) != 1 or gate[matches[0]].get("requester") != "agent":
                return False
            positions.append(matches[0])
        for event in accepted:
            if event.get("attempt_id") not in ids:
                state = read(run / "heval/evaluation_runs" / event["attempt_id"] / "backend_state.json")
                if state["state"] not in {"failed", "cancelled"}:
                    return False
        return positions == sorted(positions)
    check("agent_submissions_and_terminal_retries", submissions)
    def feedback():
        ids = [entry["attempt_id"] for entry in context["history"]]
        for previous, following in zip(ids, ids[1:]):
            begin = next(i for i, event in enumerate(gate) if event.get("op") == "eval.submit_attempt" and event.get("attempt_id") == previous and event.get("ok") is True)
            end = next(i for i, event in enumerate(gate) if event.get("op") == "eval.submit_attempt" and event.get("attempt_id") == following and event.get("ok") is True)
            if not any(event.get("op") == "eval.last_result" and event.get("attempt_id") == previous and event.get("ok") is True
                       for event in gate[begin + 1:end]):
                return False
        return bool(ids) and context["broker"].get("saw_last_result") is True
    check("feedback_before_next_submission", feedback)
    def frozen_proxy():
        hashes = {}
        fingerprint = context["intent"]["evaluation"]["evaluator_runtime"]["fingerprint"]
        for entry in context["history"]:
            aid = entry["attempt_id"]
            path = Path(entry["candidate_ref"]["frozen_path"]).resolve()
            if not path.is_relative_to(run / "heval/frozen_candidates" / aid):
                return False
            digest = validate_source_patch(path)
            receipt = read(run / "heval/evaluation_runs" / aid / "receipt.json")
            raw = read(run / "heval/evaluation_runs" / aid / "private_replay_receipt.json")
            score = validate_receipt(raw, expected_metric="ifeval_strict_accuracy_public128", expected_rows=128)
            if (digest != entry["payload_sha256"] or receipt["model_fingerprint"] != digest
                    or receipt["evaluator_fingerprint"] != fingerprint
                    or receipt.get("adapter") != "ai4ai_dpo_replay"
                    or receipt.get("metadata", {}).get("samples") != 128
                    or receipt.get("metadata", {}).get("phase") != "proxy"
                    or receipt.get("metadata", {}).get("fresh_retrain") is not True
                    or receipt["metrics"].get("ifeval_strict_accuracy_public128") != score):
                return False
            hashes[aid] = digest
        context["hashes"] = hashes
        return bool(hashes) and len(set(hashes.values())) == len(hashes)
    check("frozen_patches_and_proxy_receipts", frozen_proxy)
    def selection():
        selected = context["broker"]["selected_attempt_id"]
        context["selected"] = selected
        return selected in context["hashes"] and any(event.get("op") == "eval.request_final" and event.get("attempt_id") == selected
            and event.get("ok") is True and event.get("requester") == "agent" for event in gate)
    check("explicit_agent_selection", selection)
    def native():
        agent = context["config"]["agent"]
        root = context['agent_root'] / "native_trace"
        verified, calls = native_calls(root / "session_evidence.tar.gz", engine=agent["harness"],
            session_id=agent["session_id"], max_bytes=agent.get("evidence", {}).get("max_bytes", 67108864))
        retention = read(root / "retention_receipt.json")
        if retention.get("retained") is not True or retention.get("archive_sha256") != verified["archive_sha256"]:
            return False
        for aid in context["hashes"]:
            if not any("submit-attempt" in command and aid in result for command, result in calls):
                return False
        for aid in [entry["attempt_id"] for entry in context["history"]]:
            if not any("last-result" in command and aid in result for command, result in calls):
                return False
        selected = context["selected"]
        return any("request-final" in command and selected in command and selected in result for command, result in calls)
    check("retained_native_submission_and_selection", native)
    def formal():
        selected = context["selected"]
        digest = context["hashes"][selected]
        baseline = read(run / "formal_evaluation/baseline_receipt.json")
        raw = read(run / "formal_evaluation/selected/private_replay_receipt.json")
        provenance = audit_final_replays(run / "formal_host", digest, baseline, raw)
        summary = read(run / "formal_evaluation/summary.json")
        typed = read(run / "formal_evaluation/selected/receipt.json")
        return (summary.get("ok") is True and summary["attempt_id"] == selected and summary["candidate_sha256"] == digest
                and typed["model_fingerprint"] == digest and summary["artifact_provenance"] == provenance
                and typed.get("adapter") == "ai4ai_dpo_replay" and typed.get("metadata", {}).get("phase") == "formal"
                and typed.get("metadata", {}).get("samples") == 413
                and typed.get("metrics", {}).get("ifeval_strict_accuracy_hidden413") == summary["score"]
                and summary["score"] == validate_receipt(raw, expected_metric="ifeval_strict_accuracy_hidden413", expected_rows=413)
                and summary["baseline_score"] == validate_receipt(baseline, expected_metric="ifeval_strict_accuracy_hidden413", expected_rows=413))
    check("matched_baseline_and_selected_fresh_formal", formal)
    return {"runtime_consistency_passed": all(checks.values()), "checks": checks,
            "diagnostic_types": diagnostics, "research_acceptance": False,
            "review_still_required": ["Agent method and feedback reasoning", "Formal long-recipe design and actual stopping evidence",
                                      "source/image/input provenance",
                                      "writable native trace authenticity", "private-data and execution boundary", "actual scheduler cleanup"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episode", type=Path, help="Explicit continuation path under this run's control/resumes")
    args = parser.parse_args()
    print(json.dumps(audit(args.run_dir, episode=args.episode), indent=2))
