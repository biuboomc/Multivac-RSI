"""Task-specific semantics survive the common asynchronous evaluator path."""
from dataclasses import replace
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from rsiplat.eval_broker import EvalBroker
from rsiplat.evaluation_backend import EvaluationCapabilityError
from rsiplat.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from rsiplat.run_intent import from_mapping
from rsiplat.score_backends.ai4ai_dpo import DpoProtocolError
from rsiplat.score_backends.ai4ai_dpo_evaluation import NAME, evaluator_fingerprint, register_dpo_evaluation
from rsiplat.task_package import load_task_package

PACKAGE = Path(__file__).resolve().parents[1] / "examples/task_packages/ai4ai_dpo_preference_alignment"
IMAGE = "registry/image@sha256:" + "a" * 64
PROTOCOL = {"model_sha256": "fixed-model", "source_sha256": "frozen-upstream", "proxy_sha256": "public", "formal_sha256": "private"}


def patch(path, value=2):
    path.write_text(f"diff --git a/train.py b/train.py\n--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old = 1\n+new = {value}\n", encoding="utf-8")
    return path


def receipt(profile, phase):
    result = {"status": "passed", "metric": profile.primary_metric, "n": 128 if phase == "proxy" else 413,
              "score": .4, "offline": True, "artifact": {"kind": "peft_adapter", "weight_sha256": "trained"},
              "private_rows": [{"question": "DO_NOT_PROJECT"}]}
    if phase == "proxy":
        result.update(partial=False, proxy_rows=128)
    else:
        result["split"] = {"rows_proxy": 128, "rows_held_out": 285}
    return result


def configured(profile, runner):
    registry = default_evaluation_registry()
    fingerprint = register_dpo_evaluation(registry, runner=runner, profile=profile, image=IMAGE, protocol=PROTOCOL)
    target = {"adapter": NAME, "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
              "required_capabilities": ["asynchronous"], "modality": "llm", "candidate_kind": "source_patch",
              "feedback": "aggregate", "split": "public128" if profile.raw["ai4ai_phase"] == "proxy" else "hidden413",
              "metrics": [{"id": profile.primary_metric, "public": True}], "evaluator_runtime": {"fingerprint": fingerprint}}
    return registry, target


def test_compute_failure_is_infrastructure_without_automatic_replay(tmp_path):
    from rsiplat.compute.backend import BackendError
    private = 'cannot resolve interpreter /control/private-asset-path'
    calls = []
    def runner(*args):
        calls.append(args)
        raise BackendError(private)
    profile = load_task_package(PACKAGE).primary_profile
    registry, target = configured(profile, runner)
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        handle = backend.evaluate(patch(tmp_path / 'candidate.patch'), target, run_dir=tmp_path / 'eval')
        state = backend.wait(handle, timeout_s=5)
        assert state.state == 'failed' and state.failure.agent_projection() == {'kind': 'infrastructure', 'retryable': False}
        assert state.error == private and backend.receipt(handle) is None
        for _ in range(3):
            assert backend.status(handle).failure.kind == 'infrastructure'
        assert len(calls) == 1
    finally:
        backend.close()


def test_outer_evaluation_binds_frozen_patch_and_replay_token_before_runner(tmp_path):
    from rsiplat.artifacts import ArtifactStore
    from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
    profile=load_task_package(PACKAGE).primary_profile
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.host=SimpleNamespace(artifacts=ArtifactStore(tmp_path/'artifacts'),authority=SimpleNamespace(fingerprint='a'*64))
    runner.runtime=SimpleNamespace(bundle=SimpleNamespace(sha256='b'*64))
    runner.forbidden_agent_root=tmp_path/'agent';runner.forbidden_agent_root.mkdir()
    candidate=patch(tmp_path/'candidate.patch');run=tmp_path/'evaluation';run.mkdir()
    calls=[]
    def replay(frozen,phase,bound_profile,token):
        document=json.loads((run/'replay_execution.json').read_text())
        assert document['binding']['token']==token and document['binding']['phase']==phase
        assert frozen!=candidate and frozen.read_bytes()==candidate.read_bytes()
        assert document['binding']['run_authority_sha256']=='a'*64
        assert document['binding']['protected_runtime_sha256']=='b'*64
        calls.append(token)
        return receipt(bound_profile,phase)
    runner._run_replay=replay
    registry,target=configured(profile,runner)
    adapter=registry.create('evaluation',NAME,target=target)
    assert adapter.score(candidate,target,run_dir=run).metrics[profile.primary_metric]==.4
    assert json.loads((run/'replay_execution.json').read_text())['binding']['evaluator_fingerprint']==target['evaluator_runtime']['fingerprint']
    with pytest.raises(FileExistsError):adapter.score(candidate,target,run_dir=run)
    assert len(calls)==1


def test_selected_proxy_backend_recovers_original_handle_without_scoring_again(tmp_path):
    from rsiplat.evaluation_backend import _digest
    profile=load_task_package(PACKAGE).primary_profile;calls=[]
    def score(*a,**kw):calls.append('score');return receipt(profile,'proxy')
    def restore_score(**kw):
        assert kw['phase']=='proxy' and kw['candidate_sha256']==digest
        calls.append('recover');return receipt(profile,'proxy')
    runner=SimpleNamespace(score=score,restore_score=restore_score)
    registry=default_evaluation_registry();protocol={**PROTOCOL,'replay_recovery':'settled'}
    fingerprint=register_dpo_evaluation(registry,runner=runner,profile=profile,image=IMAGE,protocol=protocol)
    _,target=configured(profile,lambda *a:None)
    candidate=patch(tmp_path/'candidate.patch')
    from rsiplat.score_backends.ai4ai_dpo import validate_source_patch
    digest=validate_source_patch(candidate)
    target['evaluator_runtime']['fingerprint']=fingerprint;target['execution_context']={'candidate_sha256':digest}
    first=evaluation_backend_from_config(target,registry=registry)
    handle=first.evaluate(candidate,target,run_dir=tmp_path/'evaluation')
    assert first.wait(handle,timeout_s=3).state=='completed';first.close()
    state_path=handle.run_dir/'backend_state.json';body=json.loads(state_path.read_text());body.pop('sha256')
    body.update(state='running',receipt=None,ended_at=None,failure=None)
    body['sha256']=_digest(body);state_path.write_text(json.dumps(body))
    recovered=evaluation_backend_from_config(target,registry=registry)
    try:
        assert recovered.capabilities().resume_running
        recovered.resume(handle);recovered.resume(handle)
        assert recovered.wait(handle,timeout_s=3).state=='completed'
        assert recovered.receipt(handle).metrics[profile.primary_metric]==.4
        assert calls==['score','recover']
    finally:recovered.close()


def test_real_runner_restore_validates_binding_before_original_training_collection(tmp_path):
    from rsiplat.artifacts import ArtifactStore
    from rsiplat.score_backends.ai4ai_dpo import validate_source_patch
    from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
    runner=object.__new__(Ai4aiDpoLeaseRunner);root=tmp_path/'host';root.mkdir()
    runner.host=SimpleNamespace(run_dir=root,artifacts=ArtifactStore(root/'artifacts'),resumed=False,
        authority=SimpleNamespace(fingerprint='a'*64))
    runner.runtime=SimpleNamespace(bundle=SimpleNamespace(sha256='b'*64))
    runner.forbidden_agent_root=tmp_path/'agent';runner.forbidden_agent_root.mkdir()
    profile=load_task_package(PACKAGE).primary_profile
    candidate=patch(tmp_path/'candidate.patch');digest=validate_source_patch(candidate);run=tmp_path/'evaluation';run.mkdir()
    def start(frozen,phase,profile,token):
        folder=root/'ai4ai_dpo_replay'/f'{digest[:16]}-{token}';folder.mkdir(parents=True)
        (folder/'source.tar.gz').write_bytes(b'explicit source protocol fixture')
        return receipt(profile,phase)
    runner._run_replay=start
    runner.score(candidate,'proxy',profile,run_dir=run,evaluator_fingerprint='frozen-evaluator')
    calls=[]
    def collect(patch_path,source,phase,token,bound_profile):
        assert validate_source_patch(patch_path)==digest and source.is_file()
        calls.append(token);return receipt(bound_profile,phase),None,{'offline':True,'steps_completed':1}
    runner.restore_training=collect;runner.host.resumed=True
    args={'run_dir':run,'phase':'proxy','profile':profile,'evaluator_fingerprint':'frozen-evaluator','candidate_sha256':digest}
    assert runner.restore_score(**args)['score']==.4
    with pytest.raises(ValueError,match='identity differs'):runner.restore_score(**{**args,'candidate_sha256':'changed'})
    with pytest.raises(ValueError,match='own original operation'):runner.restore_score(**{**args,'phase':'formal'})
    assert len(calls)==1


def test_settled_proxy_configuration_does_not_advertise_formal_recovery():
    profile=load_task_package(PACKAGE).host.eval_profiles[1]
    registry=default_evaluation_registry();protocol={**PROTOCOL,'replay_recovery':'settled'}
    runner=lambda *a:receipt(profile,'formal')
    fingerprint=register_dpo_evaluation(registry,runner=runner,profile=profile,image=IMAGE,protocol=protocol)
    _,target=configured(profile,runner);target['evaluator_runtime']['fingerprint']=fingerprint
    backend=evaluation_backend_from_config(target,registry=registry)
    try:assert not backend.capabilities().resume_running
    finally:backend.close()


@pytest.mark.parametrize('label', ['setup', 'score setup'])
def test_fixed_setup_failure_projects_infrastructure_without_rescoring(tmp_path, label):
    from rsiplat.compute.lease import ExecResult
    from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
    lease_runner = object.__new__(Ai4aiDpoLeaseRunner)
    lease_runner.host = SimpleNamespace(run_dir=tmp_path / 'private-replay')
    calls = []
    def runner(*args):
        calls.append(args)
        lease_runner._check(ExecResult(1, '', 'PRIVATE_ENV_PATH permission denied', 0), label, token='fixed-setup')
    profile = load_task_package(PACKAGE).primary_profile
    registry, target = configured(profile, runner)
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        handle = backend.evaluate(patch(tmp_path / 'candidate.patch'), target, run_dir=tmp_path / 'eval')
        state = backend.wait(handle, timeout_s=5)
        assert state.state == 'failed'
        assert state.failure.agent_projection() == {'kind': 'infrastructure', 'retryable': False}
        assert 'PRIVATE_ENV_PATH' not in json.dumps(state.failure.agent_projection())
        evidence = tmp_path / 'private-replay/ai4ai_dpo_failures/fixed-setup' / (label.replace(' ', '_') + '.json')
        assert json.loads(evidence.read_text())['stderr'] == 'PRIVATE_ENV_PATH permission denied'
        assert backend.receipt(handle) is None
        assert backend.status(handle).failure.kind == 'infrastructure'
        assert len(calls) == 1
    finally:
        backend.close()


def test_training_failure_is_not_blanket_infrastructure(tmp_path):
    from rsiplat.compute.lease import ExecResult
    from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
    runner = object.__new__(Ai4aiDpoLeaseRunner)
    runner.host = SimpleNamespace(run_dir=tmp_path)
    with pytest.raises(DpoProtocolError, match='train phase failed'):
        runner._check(ExecResult(1, '', 'candidate training failed', 0), 'train', token='candidate')


@pytest.mark.parametrize("index,phase", [(0, "proxy"), (1, "formal")])
def test_both_phases_use_shared_handles_and_restore_without_replay(tmp_path, index, phase):
    profile = load_task_package(PACKAGE).host.eval_profiles[index]
    calls = []
    def runner(candidate, actual_phase, bound_profile):
        calls.append((candidate, actual_phase))
        return receipt(bound_profile, actual_phase)
    registry, target = configured(profile, runner)
    backend = evaluation_backend_from_config(target, registry=registry)
    restored = evaluation_backend_from_config(target, registry=registry)
    try:
        handle = backend.evaluate(patch(tmp_path / "candidate.patch"), target, run_dir=tmp_path / "evaluation")
        assert backend.wait(handle, timeout_s=3).state == "completed"
        result = backend.receipt(handle)
        assert result.metrics[profile.primary_metric] == .4
        assert result.metadata["samples"] == (128 if phase == "proxy" else 413)
        assert calls[0][1] == phase
        assert "DO_NOT_PROJECT" not in json.dumps(dict(result.metadata))
        assert "DO_NOT_PROJECT" in (tmp_path / "evaluation/private_replay_receipt.json").read_text()
        assert restored.resume(handle) == handle
        assert restored.receipt(handle).model_fingerprint == result.model_fingerprint
        assert len(calls) == 1
        assert backend.capabilities().resume_running is False
    finally:
        backend.close()
        restored.close()


@pytest.mark.parametrize("field,value", [("split", "hidden413"), ("candidate_kind", "weights"),
                                        ("metrics", [{"id": "wrong"}]), ("evaluator_runtime", {"fingerprint": "wrong"})])
def test_bad_protocol_fails_before_runner(tmp_path, field, value):
    calls = []
    profile = load_task_package(PACKAGE).primary_profile
    registry, target = configured(profile, lambda *args: calls.append(args))
    target[field] = value
    with pytest.raises(DpoProtocolError):
        evaluation_backend_from_config(target, registry=registry)
    assert not calls


def test_async_broker_freezes_patch_and_feedback_precedes_next_submission(tmp_path):
    package = load_task_package(PACKAGE)
    entered, release = threading.Event(), threading.Event()
    calls = []
    def runner(candidate, phase, profile):
        calls.append(candidate)
        entered.set()
        assert release.wait(4)
        return receipt(profile, phase)
    registry, target = configured(package.primary_profile, runner)
    raw = package.host.run_intent.to_dict()
    raw.update(ownership="agent_owned", evaluation=target)
    intent = from_mapping(raw)
    package = replace(package, host=replace(package.host, run_intent=intent), agent=replace(package.agent, run_intent=intent.agent_projection()))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = patch(workspace / "candidate.patch")
    broker = EvalBroker.open_from_package(package, workroot=workspace, run_dir=tmp_path / "heval", adapter_registry=registry)
    try:
        submitted = broker.submit_attempt({"kind": "source_patch", "path": "candidate.patch", "async": True,
                                           "rationale": "test frozen candidate", "changed_surface": "train.py"})
        assert entered.wait(2)
        assert submitted["status"] in {"running", "queued"}
        assert calls[0].is_relative_to(tmp_path / "heval")
        patch(source, value=99)
        assert "new = 2" in calls[0].read_text()
        assert "new = 99" not in calls[0].read_text()
        with pytest.raises(EvaluationCapabilityError):
            broker.evaluation_backend.cancel(broker._pending_evaluations[submitted["attempt_id"]]["handle"])
        release.set()
        broker.wait_attempt({"attempt_id": submitted["attempt_id"], "timeout_s": 3})
        feedback = broker.last_result()
        assert feedback["aggregate"] == .4
        assert "DO_NOT_PROJECT" not in json.dumps(feedback)
        assert broker.iteration_status()["feedback_read"] is True
    finally:
        release.set()
        broker.close()


def test_fixed_source_or_runtime_changes_protocol_identity():
    profile = load_task_package(PACKAGE).primary_profile
    original = evaluator_fingerprint(profile, IMAGE, PROTOCOL)
    assert evaluator_fingerprint(profile, IMAGE, {**PROTOCOL, "source_sha256": "changed"}) != original
    assert evaluator_fingerprint(profile, IMAGE + "changed", PROTOCOL) != original
