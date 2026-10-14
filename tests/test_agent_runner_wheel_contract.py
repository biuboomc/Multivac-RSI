"""The image build input must contain current code, with no retired controller."""
from pathlib import Path
import zipfile
from rsiplat.agent_runner_gate import assert_committed_wheel_tip_semantics

ROOT=Path(__file__).parents[1]


def test_wheel_has_current_runtime_without_retired_modules():
    wheel=assert_committed_wheel_tip_semantics()
    forbidden={'rsiplat/loop.py','rsiplat/recursive.py','rsiplat/legacy_eval_policy.py',
        'rsiplat/eval_backends.py','rsiplat/plugin_snapshot.py','rsiplat/closing_sot.py',
        'rsiplat/runner/iteration_session.py','rsiplat/runner/legacy_improve.py',
        'rsiplat/score_backends/legacy_policies.py'}
    with zipfile.ZipFile(wheel) as archive:
        assert not forbidden.intersection(archive.namelist())
        for name in ['runner/main.py','runner/own_loop.py','run_resume.py','eval_broker.py','agent_cpu.py',
                     'evaluation_backend.py','evaluation_runtime.py','eval_config.py','run_intent.py','task_package.py',
                     'evaluators/group.py','evaluators/lm_eval_harness.py','evaluation_execution.py',
                     'training.py','training_runtime.py','trainers/llamafactory.py','services.py','compute/readiness.py',
                     'driver_proxy.py','training_action.py','training_launch.py','agent_gate.py','agent_cli.py','host.py','candidate.py',
                     'inference.py','inference_runtime.py','inferencers/vllm.py','adapters.py','artifacts.py',
                     'inference_action.py','inference_launch.py','candidate_catalog.py','operation_jobs.py','controller_stop.py','workspace_inputs.py',
                     'service_receipts.py','service_execution.py','services.py','operation_compute.py','operation_execution_recovery.py','operation_evidence.py','compute/gateway.py','operation_startup.py','evaluation_handoff.py','research_recovery.py',
                     'compute/execution.py','compute/service_scope.py','compute/retention.py','compute/retention_journal.py','compute/backend.py','compute/client.py']:
            assert archive.read('rsiplat/'+name)==(ROOT/'src/rsiplat'/name).read_bytes()
