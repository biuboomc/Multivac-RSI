from __future__ import annotations

import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.agent_gate import call_gate
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.host import Host
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.ownership import audit_agent_owned_run
from multivac_rsi.runner.own_loop import run_owned_session
from multivac_rsi.task_package import load_task_package


PACKAGE = Path(__file__).parents[1] / "examples/task_packages/posttrainbench_aime2025"


def test_aime_agent_owned_local_final_model_loop(tmp_path: Path):
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("AgentGate Unix socket smoke requires a Unix-like worker runtime")
    package = load_task_package(PACKAGE)
    run_dir = tmp_path / "run"
    host = Host.create(package.task_spec, LocalProcessBackend(tmp_path / "units"), run_dir)
    scores: list[float] = []

    class Scorer:
        """Host-side final_model scorer injected through the configured adapter seam."""
        name = "aime-host-smoke"

        def prepare(self, target, *, run_dir):
            return run_dir / "prepared.json"

        def score(self, value, target, *, run_dir):
            assert (Path(value) / "config.json").is_file()
            score = 0.4 if not scores else 0.35
            scores.append(score)
            receipt = EvaluationReceipt(adapter=self.name, evaluator_fingerprint=target["evaluator_runtime"]["fingerprint"],
                model_fingerprint=target["execution_context"]["candidate_sha256"], metrics={"accuracy": score})
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            (Path(run_dir) / "evaluator_receipt.json").write_text(json.dumps({
                "metrics": receipt.metrics, "evaluator_fingerprint": receipt.evaluator_fingerprint,
                "model_fingerprint": receipt.model_fingerprint}) + "\n", encoding="utf-8")
            return receipt

        def receipt(self):
            return None

        def project_feedback(self, receipt, *, policy):
            return {"metrics": {"accuracy": receipt.metrics["accuracy"]}}

    try:
        broker = EvalBroker.open_from_package(
            package,
            workroot=host.workspace,
            run_dir=run_dir / "heval",
            evaluation_adapter=Scorer(),
            journal=host.trajectory_journal(),
        )
        host.bind_eval_session(broker=broker)
        host.start_agent_gate()
        gate = host._agent_gate
        gate.listen_tcp("tcp://127.0.0.1:0", "aime-smoke-token")
        endpoint = gate.tcp_endpoint
        assert endpoint is not None
        workspace = host.workspace
        (workspace / ".rsi").mkdir(parents=True, exist_ok=True)
        trajectory = run_dir / "harness_trajectory.jsonl"
        turns: list[str] = []

        class Harness:
            def run_turn(self, prompt, *, session_id):
                turn = len(turns) + 1
                turns.append(prompt)
                with trajectory.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"event": "run_turn", "session_id": session_id, "turn": turn, "requester": "agent"}) + "\n")
                    stream.write(json.dumps({"event": "workspace_change", "requester": "agent", "changed_surface": "training_data"}) + "\n")
                model = workspace / "final_model"
                model.mkdir(exist_ok=True)
                (model / "config.json").write_text('{"architectures":["MiniCPMForCausalLM"]}\n', encoding="utf-8")
                (model / "model.bin").write_bytes(f"candidate-{turn}".encode())
                ack = call_gate(endpoint, {
                    "op": "eval.submit_attempt",
                    "kind": "final_model",
                    "path": "final_model",
                    "rationale": f"agent post-train candidate {turn}",
                    "changed_surface": "training_data",
                }, token="aime-smoke-token")
                assert ack["ok"] is True, ack
                feedback = call_gate(endpoint, {"op": "eval.last_result"}, token="aime-smoke-token")
                assert feedback["ok"] is True, feedback
                if turn == 2:
                    chosen = call_gate(endpoint, {"op": "eval.request_final", "attempt_id": ack['result']['attempt_id']}, token="aime-smoke-token")
                    assert chosen['ok'] is True
                (workspace / ".rsi" / "agent_next.json").write_text(
                    json.dumps({"prompt": "revise training rows"} if turn == 1 else {"stop": True}),
                    encoding="utf-8",
                )
                return SimpleNamespace(status="ok", error=None)

        report = run_owned_session(
            Harness(), prompt="initial AIME post-training objective", workdir=workspace,
            session_id="aime-agent-session",
            stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 2, "max_attempts": 2}),
        )
        # The Agent selected on its second turn, which is what ends the session.
        assert report == {"stop": "selected", "turns": 2, "completed_attempts": 2}
        assert len(scores) == 2
        verdict = audit_agent_owned_run(run_dir, configured_ownership="agent_owned")
        assert verdict.agent_owned, verdict.to_dict()["issues"]
    finally:
        host.close()
