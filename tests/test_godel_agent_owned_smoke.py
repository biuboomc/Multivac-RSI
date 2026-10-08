from __future__ import annotations

import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from rsiplat.agent_gate import call_gate
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.eval_broker import EvalBroker
from rsiplat.godel_eval import validate_solver_source
from rsiplat.host import Host
from rsiplat.iteration_stop import IterationStop
from rsiplat.ownership import audit_agent_owned_run
from rsiplat.runner.own_loop import run_owned_session
from rsiplat.score_backends.godel_solver import GodelSourceScorer
from rsiplat.task_package import load_task_package


PACKAGE = Path(__file__).parents[1] / "examples/task_packages/godel_gpqa_drop"


def test_godel_agent_owned_local_worker_loop_has_gate_monitor_and_receipt(tmp_path: Path):
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("AgentGate Unix socket smoke requires a Unix-like worker runtime")
    package = load_task_package(PACKAGE)
    run_dir = tmp_path / "run"
    host = Host.create(
        package.task_spec,
        LocalProcessBackend(tmp_path / "units"),
        run_dir,
    )
    calls: list[Path] = []

    def scorer(source: Path, profile):
        validate_solver_source(source)
        calls.append(Path(source))
        score = 0.25 if len(calls) == 1 else 0.20
        receipt = run_dir / "evaluator_receipt.json"
        receipt.write_text(json.dumps({
            "metrics": {profile.primary_metric: score},
            "evaluator_fingerprint": "godel-host-smoke@sha256:test",
            "model_fingerprint": "controller-smoke",
        }) + "\n", encoding="utf-8")
        return {profile.primary_metric: {"_aggregate": score}}

    try:
        broker = EvalBroker.open_from_package(
            package,
            workroot=host.workspace,
            run_dir=run_dir / "heval",
            code_scorer=GodelSourceScorer(scorer),
        )
        host.bind_eval_session(broker=broker)
        host.start_agent_gate()
        gate = host._agent_gate
        _host, _port = gate.listen_tcp("tcp://127.0.0.1:0", "godel-smoke-token")
        endpoint = gate.tcp_endpoint
        assert endpoint is not None

        workspace = host.workspace
        (workspace / ".rsi").mkdir(parents=True, exist_ok=True)
        trajectory = run_dir / "harness_trajectory.jsonl"
        turns = []

        class Harness:
            def run_turn(self, prompt, *, session_id):
                turn = len(turns) + 1
                turns.append(prompt)
                with trajectory.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "event": "run_turn",
                        "session_id": session_id,
                        "turn": turn,
                        "requester": "agent",
                    }) + "\n")
                    stream.write(json.dumps({
                        "event": "workspace_change",
                        "session_id": session_id,
                        "requester": "agent",
                        "changed_surface": "solver",
                    }) + "\n")
                source = (
                    "def solve(task, model_call): return model_call(task)\n"
                    if turn == 1 else
                    "def solve(task, model_call): return model_call('vote '+task)\n"
                )
                (workspace / "solver.py").write_text(source, encoding="utf-8")
                submitted = call_gate(endpoint, {
                    "op": "eval.submit_attempt",
                    "kind": "code",
                    "path": "solver.py",
                    "rationale": f"agent revision {turn}",
                    "changed_surface": "solver",
                }, token="godel-smoke-token")
                assert submitted["ok"] is True, submitted
                feedback = call_gate(endpoint, {"op": "eval.last_result"}, token="godel-smoke-token")
                assert feedback["ok"] is True, feedback
                if turn == 1:
                    (workspace / ".rsi" / "agent_next.json").write_text(
                        json.dumps({"prompt": "agent chose a solver revision after feedback"}),
                        encoding="utf-8",
                    )
                else:
                    (workspace / ".rsi" / "agent_next.json").write_text(
                        json.dumps({"stop": True}), encoding="utf-8"
                    )
                return SimpleNamespace(status="ok", error=None)

        report = run_owned_session(
            Harness(),
            prompt="initial Gödel source objective",
            workdir=workspace,
            session_id="godel-agent-session",
            stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 2, "max_attempts": 2}),
        )
        assert report == {"stop": "attempts", "turns": 2, "completed_attempts": 2}
        assert len(turns) == 2
        assert len(calls) == 2

        verdict = audit_agent_owned_run(run_dir, configured_ownership="agent_owned")
        assert verdict.agent_owned, verdict.to_dict()
    finally:
        host.close()
