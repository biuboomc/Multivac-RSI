"""Summarize a finished pilot without copying prompts, samples, or credentials."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = args.run
    trace = run / "monitor_trajectory.jsonl"
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    report = load(run / "agent_process/report.json")
    broker = load(run / "heval/broker_state.json")
    launch = load(run / "launch.json")
    training = []
    for state_path in sorted((run / "control/training").glob("*/state.json")):
        state = load(state_path)
        training.append({key: state.get(key) for key in ("job_id", "state", "plan_sha256", "usage")})
    evaluations = []
    for receipt in sorted((run / "heval/evaluation_runs").glob("*/compute_output/worker_receipt.json")):
        item = load(receipt)
        evaluations.append({"attempt_id": receipt.parents[1].name,
                            "adapter": item.get("adapter"), "metrics": item.get("metrics")})
    relevant = {"training_submitted", "training_finished", "training_evaluation_requested",
                "submit", "last_result", "request_final", "agent_session_end"}
    sequence = []
    for event in events:
        if event.get("event") in relevant:
            sequence.append({key: event.get(key) for key in
                             ("ts", "event", "job_id", "attempt_id", "state", "aggregate",
                              "data_sha256", "plan_sha256", "selected", "ok", "stop_reason")
                             if key in event})
    output = {"run_id": run.name, "monitor_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
              "source": launch["agent"]["worker"]["runtime_source_root"],
              "framework_images": [{key: image[key] for key in ("role", "adapter", "image")}
                                   for image in launch["framework_images"]["images"]],
              "driver_model": launch["agent"]["driver"]["model"],
              "native_trace_sha256": report.get("native_evidence", {}).get("archive_sha256"),
              "native_checkpoint_sha256": report.get("native_checkpoint", {}).get("archive_sha256"),
              "training": training, "evaluations": evaluations,
              "selected_attempt_id": broker.get("selected_attempt_id"),
              "agent_report": {key: report.get(key) for key in
                               ("ok", "stop", "completed_attempts", "turns", "task_finalization")},
              "sequence": sequence}
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
