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
from rsiplat.iteration_stop import IterationStop
from rsiplat.run_authority import RunAuthority, SCHEMA_VERSION
from rsiplat.runner.trace_evidence import validate_native_trace
from rsiplat.score_backends.ai4ai_dpo import validate_receipt, validate_source_patch
from rsiplat.score_backends.ai4ai_dpo_provenance import audit_final_replays


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()]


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


def audit(run: Path):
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
        context["stop"] = IterationStop.from_mapping(context["intent"]["stop"])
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
    check("successful_agent_session", lambda: read(run / "agent_process/report.json").get("ok") is True)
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
        root = run / "agent_process/native_trace"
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
    print(json.dumps(audit(parser.parse_args().run_dir), indent=2))
