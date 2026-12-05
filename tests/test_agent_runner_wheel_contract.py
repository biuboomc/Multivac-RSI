"""The image build input must contain current code, with no retired controller."""
from pathlib import Path
import zipfile
from multivac_rsi.agent_runner_gate import assert_committed_wheel_tip_semantics

ROOT=Path(__file__).parents[1]


def test_wheel_has_current_runtime_without_retired_modules():
    wheel=assert_committed_wheel_tip_semantics()
    forbidden={'multivac_rsi/loop.py','multivac_rsi/recursive.py','multivac_rsi/legacy_eval_policy.py',
        'multivac_rsi/eval_backends.py','multivac_rsi/plugin_snapshot.py','multivac_rsi/closing_sot.py',
        'multivac_rsi/runner/iteration_session.py','multivac_rsi/runner/legacy_improve.py',
        'multivac_rsi/score_backends/legacy_policies.py',
        # Evaluation plugins are their own distributions, never in the core wheel.
        'multivac_rsi/evaluators/group.py','multivac_rsi/evaluators/lm_eval_harness.py',
        'multivac_rsi/task_evaluations/aime.py','multivac_rsi/score_backends/solver_checker.py',
        'multivac_rsi/inferencers/vllm.py','multivac_rsi/driver_services/vllm.py','multivac_rsi/driver_services/sglang.py'}
    with zipfile.ZipFile(wheel) as archive:
        assert not forbidden.intersection(archive.namelist())
        for name in ['runner/main.py','runner/own_loop.py','run_resume.py','eval_broker.py','agent_cpu.py',
                     'evaluation_backend.py','evaluation_runtime.py','eval_config.py','run_intent.py','task_package.py',
                     'evaluation_group.py','evaluation_execution.py','plugin_trees.py',
                     'training.py','training_runtime.py','trainers/python_method.py','services.py','compute/readiness.py',
                     'driver_proxy.py','training_action.py','training_launch.py','agent_gate.py','agent_cli.py','host.py','candidate.py',
                     'inference.py','inference_runtime.py','driver_services/contract.py','driver_services/reviewed_bounds.py','adapters.py','artifacts.py',
                     'inference_action.py','inference_launch.py','candidate_catalog.py','operation_jobs.py','controller_stop.py','workspace_inputs.py',
                     'service_receipts.py','service_execution.py','services.py','operation_compute.py','operation_execution_recovery.py','operation_evidence.py','compute/gateway.py','operation_startup.py','evaluation_handoff.py','research_recovery.py',
                     'compute/execution.py','compute/service_scope.py','compute/retention.py','compute/retention_journal.py','compute/backend.py','compute/client.py']:
            assert archive.read('multivac_rsi/'+name)==(ROOT/'src/multivac_rsi'/name).read_bytes()


def test_every_packaged_module_matches_the_tracked_source():
    """The list above is kept by hand, so five stale modules once shipped unnoticed."""
    import subprocess
    wheel = assert_committed_wheel_tip_semantics()
    tracked = {line[len('src/'):] for line in subprocess.run(
        ['git', '-C', str(ROOT), 'ls-files', 'src'], capture_output=True, text=True, check=True).stdout.split()}
    with zipfile.ZipFile(wheel) as archive:
        packaged = {name for name in archive.namelist() if not name.startswith('multivac_rsi-0.1.0.dist-info/')}
        assert packaged == tracked, sorted(packaged ^ tracked)
        stale = [name for name in sorted(packaged) if archive.read(name) != (ROOT / 'src' / name).read_bytes()]
        assert not stale, stale
