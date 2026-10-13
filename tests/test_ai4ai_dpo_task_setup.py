"""Configured task setup must preserve the Agent-selected source boundary."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.task_package import load_task_package
from rsiplat.task_setups.ai4ai_dpo import Ai4aiDpoTaskSetup
from rsiplat.score_backends.ai4ai_dpo_lease import _SOURCE_FILES
from test_ai4ai_dpo_evaluation import PACKAGE, patch, receipt


def test_formal_compute_uses_run_selected_external_factory(tmp_path):
    from rsiplat.compute.resolver import ComputeBackendResolver
    from rsiplat.compute.backend import NetworkMode
    plugin=setup(tmp_path)
    calls=[]
    backend=SimpleNamespace(capabilities=lambda:SimpleNamespace(protected_runtime=True,
        network_modes=frozenset({NetworkMode.NONE,NetworkMode.OPEN})))
    def factory(marker):calls.append(marker);return backend
    plugin.formal_compute={'backend':'user-physical-system','options':{'marker':'configured'}}
    plugin.configure_compute(ComputeBackendResolver({'user-physical-system':factory}))
    assert plugin.prepare_package(load_task_package(PACKAGE)).host.run_intent.ownership=='agent_owned'
    assert plugin._formal_backend() is backend
    assert calls==['configured','configured']

INSTRUCTION = 'Full upstream task: preserve read-only inputs.\nThe submitted source must encode a long-running Formal recipe, not a short fixed endpoint.\n'

def setup(tmp_path, *, replay_budget=None):
    upstream = tmp_path / "upstream"
    for name in _SOURCE_FILES:
        path = upstream / name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = '# public original source\n'
        if name.endswith('solution/train.py') or name.endswith('harness/final_eval.py'):
            text += 'POLICY_START_REVISION = (\n    "old"\n)\n'
        if name.endswith('harness/final_eval.py'):
            text += 'POLICY_START_SOURCE = "old"\n'
        path.write_text(text)
    (upstream / 'tasks/dpo_preference_alignment/instruction.md').write_bytes(INSTRUCTION.encode())
    model, data = tmp_path / "model", tmp_path / "pairs"
    model.mkdir()
    data.mkdir()
    (model / "config.json").write_text("{}")
    proxy, final = tmp_path / "proxy.jsonl", tmp_path / "private.jsonl"
    proxy.write_text("public\n")
    final.write_text("SECRET_FORMAL_ROWS\n")
    image=load_task_package(PACKAGE).task_spec.extra['lease_images']['train']
    return Ai4aiDpoTaskSetup(upstream=str(upstream), model_source=str(model), ultrafeedback_source=str(data),
        proxy_file=str(proxy), final_file=str(final), expected_model_sha256="b" * 64,
        formal_compute={"backend": "rjob", "options": {'enforce_network_policy': True}},
        replay_execution={'mode':'sync','ready_timeout_s':172800},
        replay_leases={kind:{'role':role,'image':image,'gpu':1,'cpu':8,'mem_gb':128}
            for kind,role in (('train','train'),('score','heval'))},replay_budget=replay_budget)


def test_preparation_freezes_source_without_research_or_private_assets(tmp_path):
    plugin = setup(tmp_path)
    package = plugin.prepare_package(load_task_package(PACKAGE))
    host = SimpleNamespace(run_dir=tmp_path / "run")
    stage = plugin.prepare_agent(host, package)
    assert plugin.runner is None and plugin.formal_host is None
    assert package.host.run_intent.evaluation["execution_mode"] == "async"
    assert package.host.run_intent.candidate_kind == "source_patch"
    assert package.host.run_intent.evaluation["candidate_kind"] == "source_patch"
    from rsiplat.compute.lease import Role
    assert package.task_spec.roles[Role.DEPLOY] == load_task_package(PACKAGE).task_spec.roles[Role.DEPLOY]
    inventory = json.loads((stage / ".rsi/inventory.json").read_text())
    from rsiplat.runner.main import select_loop_mode
    assert select_loop_mode(inventory) == "agent_owned"
    assert inventory["iteration_stop"] == dict(package.host.run_intent.stop)
    public = "".join(p.read_text() for p in stage.rglob("*") if p.is_file())
    assert "SECRET_FORMAL_ROWS" not in public
    assert str(plugin.final_file) not in public
    assert "evaluator_runtime" not in (stage / ".rsi/run_intent.json").read_text()
    original = plugin.frozen_upstream / "tasks/dpo_preference_alignment/solution/train.py"
    (plugin.upstream / "tasks/dpo_preference_alignment/solution/train.py").write_text("changed later")
    assert original.read_bytes() == plugin.runtime.source_bytes['tasks/dpo_preference_alignment/solution/train.py']


def test_full_requirements_and_package_brief_reach_initial_agent_goal(tmp_path):
    plugin = setup(tmp_path)
    package = plugin.prepare_package(load_task_package(PACKAGE))
    stage = plugin.prepare_agent(SimpleNamespace(run_dir=tmp_path/'run'), package)
    requirements = stage/'.rsi/upstream_instruction.md'
    assert requirements.read_bytes() == INSTRUCTION.encode()
    assert (tmp_path/'run/control/upstream_instruction.md').read_bytes() == requirements.read_bytes()
    brief = (stage/'.rsi/opening_brief.md').read_text(encoding='utf-8')
    assert package.agent.opening_brief in brief
    assert '.rsi/upstream_instruction.md' in brief and 'long-running Formal' in brief
    digest = hashlib.sha256(requirements.read_bytes()).hexdigest()
    assert plugin.protocol['instruction_sha256'] == digest
    inventory = json.loads((stage/'.rsi/inventory.json').read_text())
    assert inventory['upstream_instruction_sha256'] == digest
    assert inventory['training_outputs'] == plugin.protocol['training_outputs']
    assert inventory['training_outputs']['formal_checkpoint_series'] == 'checkpoints/checkpoint-<numeric-progress>'
    assert 'Formal exports' in brief and 'does not require a separate proxy checkpoint' in brief
    assert inventory['formal_train_budget_s'] == 43200


@pytest.mark.parametrize('content', [None, b'\xff', b''])
def test_missing_or_invalid_instruction_rejected_before_research(tmp_path, content):
    plugin = setup(tmp_path)
    path = plugin.upstream/'tasks/dpo_preference_alignment/instruction.md'
    if content is None:
        path.unlink()
    else:
        path.write_bytes(content)
    with pytest.raises(ValueError, match='instruction'):
        plugin.prepare_package(load_task_package(PACKAGE))
    assert plugin.runner is None and plugin.formal_host is None


def test_changed_instruction_is_not_silently_rebound_during_staging(tmp_path):
    plugin = setup(tmp_path)
    package = plugin.prepare_package(load_task_package(PACKAGE))
    (plugin.upstream/'tasks/dpo_preference_alignment/instruction.md').write_text('changed')
    with pytest.raises(ValueError, match='instruction changed'):
        plugin.prepare_agent(SimpleNamespace(run_dir=tmp_path/'run'), package)
    assert not (tmp_path/'run/agent_stage').exists()


def test_instruction_identity_changes_frozen_evaluator_protocol(tmp_path):
    plugin = setup(tmp_path)
    original = load_task_package(PACKAGE)
    first = plugin.prepare_package(original)
    first_fp = first.host.run_intent.evaluation['evaluator_runtime']['fingerprint']
    first_hash = plugin.instruction_sha256
    (plugin.upstream/'tasks/dpo_preference_alignment/instruction.md').write_bytes(b'Changed full task requirement\n')
    second = plugin.prepare_package(original)
    assert second.host.run_intent.evaluation['evaluator_runtime']['fingerprint'] != first_fp
    assert second.host.run_intent.evaluation['evaluator_runtime']['instruction_sha256'] != first_hash


@pytest.mark.parametrize("stop", [{"mode": "agent_decides"}, {"mode": "wall_time", "wall_s": 600}])
def test_missing_resource_budget_rejected_without_inventing_attempt_limit(tmp_path, stop):
    from dataclasses import replace
    from rsiplat.run_intent import from_mapping
    plugin = setup(tmp_path)
    package = load_task_package(PACKAGE)
    raw = package.host.run_intent.to_dict()
    raw["stop"] = stop
    package = replace(package, host=replace(package.host, run_intent=from_mapping(raw)))
    with pytest.raises(ValueError, match="explicit replay_budget"):
        plugin.prepare_package(package)
    assert plugin.formal_host is None


@pytest.mark.parametrize("stop", [None, {"mode": "agent_decides"}, {"mode": "wall_time", "wall_s": 600}])
def test_worker_binding_uses_distinct_workroots_and_starts_no_replay(tmp_path, monkeypatch, stop):
    from dataclasses import replace
    from rsiplat.run_intent import from_mapping
    from rsiplat.compute.backends.local import LocalProcessBackend
    from rsiplat.host import Host
    resources = {"wall_s": 250000, "gpu_s": 225000, "lease_count": 24} if stop else None
    plugin = setup(tmp_path, replay_budget=resources)
    package = load_task_package(PACKAGE)
    if stop:
        raw = package.host.run_intent.to_dict()
        raw["stop"] = stop
        package = replace(package, host=replace(package.host, run_intent=from_mapping(raw)))
    package = plugin.prepare_package(package)
    agent_backend = LocalProcessBackend(tmp_path / "agent-units")
    formal_backend = LocalProcessBackend(tmp_path / "formal-units")
    from rsiplat.compute.backend import NetworkMode
    original_capabilities = formal_backend.capabilities()
    formal_backend.capabilities = lambda: replace(original_capabilities, protected_runtime=True, network_modes=frozenset({NetworkMode.OPEN, NetworkMode.NONE}))
    monkeypatch.setattr("rsiplat.compute.backends.get_backend", lambda *args, **kw: formal_backend)
    calls = []
    class Runner:
        def __init__(self, host, **kwargs):
            self.host = host
            self.kwargs = kwargs
        def _verify_assets(self):
            calls.append("verify_only")
        def __call__(self, *args):
            raise AssertionError("binding must not start research or baseline scoring")
    monkeypatch.setattr("rsiplat.task_setups.ai4ai_dpo.Ai4aiDpoLeaseRunner", Runner)
    host = Host.from_task_package(package, agent_backend, tmp_path / "run", defer_evaluation=True)
    agent_mount=host.run_dir/'agent-owned';agent_mount.mkdir()
    compute=SimpleNamespace(host_mount_path=lambda lease:agent_mount,
        agent_mount_path=lambda lease:'/custom/agent-workspace')
    try:
        plugin.prepare_agent(host, package)
        plugin.bind_worker(host, package, compute, "existing-worker")
        from rsiplat.compute.lease import Role
        assert host.task.roles[Role.DEPLOY].network is NetworkMode.OPEN
        assert plugin.formal_host.task.roles[Role.DEPLOY].network is NetworkMode.OPEN
        assert plugin.formal_host.task.roles[Role.TRAIN].network is NetworkMode.NONE
        assert plugin.formal_host.task.roles[Role.HEVAL].network is NetworkMode.NONE
        assert plugin.formal_host.budget is host.budget
        assert plugin.formal_host.gateway.accounting_group is host.gateway.accounting_group
        assert (plugin.formal_host.run_dir/'control/execution_accounting.json').is_file()
        assert calls == ["verify_only"]
        inventory=json.loads((host.run_dir/'agent_stage/.rsi/inventory.json').read_text())
        assert inventory['public_assets']=='/custom/agent-workspace/assets'
        assert plugin.broker.evaluation_backend.capabilities().name == "ai4ai_dpo_replay"
        assert plugin.broker.monitor.journal is host.trajectory_journal()
        assert plugin.runner.kwargs["upstream"] == plugin.frozen_upstream
        assert plugin.runner.kwargs["asset_dir"].parent != plugin.broker.workroot
        assert plugin.runner.kwargs['asset_dir']==host.run_dir/'formal_host/staging/assets'
        assert plugin.runner.kwargs['forbidden_agent_root']==agent_mount
        assert plugin.final_file not in list(plugin.broker.workroot.rglob("*"))
        assert not (host.run_dir / "formal_evaluation").exists()
        if resources:
            budget = plugin.formal_host.task.budget
            assert (budget.wall_s, budget.gpu_s, budget.lease_count) == (250000, 225000, 24)
            assert budget.max_concurrent_gpus == package.task_spec.budget.max_concurrent_gpus
            inventory = json.loads((host.run_dir / "agent_stage/.rsi/inventory.json").read_text())
            assert inventory["iteration_stop"] == dict(package.host.run_intent.stop)
            assert inventory["iteration_stop"].get("max_attempts") is None
            assert inventory["iteration_stop"]["mode"] == stop["mode"]
            assert "replay_budget" not in inventory
        else:
            assert plugin.formal_host.task.budget.gpu_s == 2 * package.task_spec.extra["formal_gpu_s"] + 3 * (3600 + 14400)
    finally:
        plugin.close(host)
        host.close()


@pytest.mark.parametrize("resources", [
    {}, {"wall_s": 250000, "gpu_s": 225000},
    {"wall_s": 250000, "gpu_s": 225000, "lease_count": 24, "max_attempts": 10},
    {"wall_s": True, "gpu_s": 225000, "lease_count": 24},
    {"wall_s": float("inf"), "gpu_s": 225000, "lease_count": 24},
    {"wall_s": 250000, "gpu_s": float("nan"), "lease_count": 24},
    {"wall_s": 250000, "gpu_s": "225000", "lease_count": 24},
    {"wall_s": 250000, "gpu_s": 225000, "lease_count": True},
    {"wall_s": 250000, "gpu_s": 225000, "lease_count": 3},
    {"wall_s": 250000, "gpu_s": 225000, "lease_count": 4.5},
    {"wall_s": 1000, "gpu_s": 225000, "lease_count": 24},
    {"wall_s": 250000, "gpu_s": 1000, "lease_count": 24},
])
def test_invalid_replay_resources_fail_before_worker_or_staging(tmp_path, resources):
    plugin = setup(tmp_path, replay_budget=resources)
    with pytest.raises(ValueError, match="replay_budget"):
        plugin.prepare_package(load_task_package(PACKAGE))
    assert plugin.formal_host is None and plugin.runner is None
    assert not (tmp_path / "run").exists()


def test_explicit_resources_override_attempt_estimate_without_changing_stop(tmp_path):
    from rsiplat.score_backends.ai4ai_dpo_lease import replay_budget_spec
    resources = {"wall_s": 250000, "gpu_s": 225000, "lease_count": 24}
    plugin = setup(tmp_path, replay_budget=resources)
    original = load_task_package(PACKAGE)
    package = plugin.prepare_package(original)
    budget = replay_budget_spec(package.task_spec, proxy_attempts=999999, formal_replays=2,
                               replay_budget=resources)
    assert (budget.wall_s, budget.gpu_s, budget.lease_count) == (250000, 225000, 24)
    assert package.host.run_intent.stop == original.host.run_intent.stop


@pytest.mark.parametrize("stop", [{"mode": "agent_decides"}, {"mode": "wall_time", "wall_s": 600}])
def test_authoritative_package_config_selects_stop_without_python_overrides(tmp_path, stop):
    import shutil
    copied = tmp_path / "package"
    shutil.copytree(PACKAGE, copied)
    raw_intent = load_task_package(PACKAGE).host.run_intent.to_dict()
    raw_intent["stop"] = stop
    raw_intent["evaluation"]["stop"] = stop
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["run_intent"] = raw_intent
    manifest_path.write_text(json.dumps(manifest))
    plugin = setup(tmp_path, replay_budget={"wall_s": 250000, "gpu_s": 225000, "lease_count": 24})
    package = plugin.prepare_package(load_task_package(copied))
    stage = plugin.prepare_agent(SimpleNamespace(run_dir=tmp_path / "run"), package)
    inventory = json.loads((stage / ".rsi/inventory.json").read_text())
    assert inventory["iteration_stop"] == stop
    assert package.task_spec.extra["iteration_stop"] == stop
    assert plugin.formal_host is None and plugin.runner is None


@pytest.mark.parametrize("failed_agent,selected", [(True, True), (False, False)])
def test_no_formal_replay_on_agent_failure_or_missing_selection(tmp_path, failed_agent, selected):
    plugin = setup(tmp_path)
    plugin.broker = SimpleNamespace(selected_attempt_id="chosen" if selected else None)
    class Runner:
        def run_baseline(self,**kwargs):
            raise AssertionError("must not train without successful Agent selection")
    plugin.runner = Runner()
    assert plugin.finalize(None, None, {"ok": not failed_agent})["ok"] is False


def test_fixed_formal_uses_only_the_frozen_agent_selection(tmp_path, monkeypatch):
    plugin = setup(tmp_path)
    package = plugin.prepare_package(load_task_package(PACKAGE))
    selected = patch(tmp_path / "selected.patch", value=2)
    unselected = patch(tmp_path / "unselected.patch", value=99)
    digest = hashlib.sha256(selected.read_bytes()).hexdigest()
    plugin.broker = SimpleNamespace(selected_attempt_id="att-chosen", selected_payload_path=lambda: selected)
    calls, events = [], []
    class Runner:
        def run_baseline(self,**kwargs):
            calls.append("baseline")
            return receipt(package.host.eval_profiles[1], "formal")
        def __call__(self, candidate, phase, profile):
            calls.append((candidate, phase, candidate.read_bytes()))
            return {**receipt(profile, phase), "score": .5}
    plugin.runner = Runner()
    verified = []
    def verify(root, selected_sha, baseline, chosen):
        verified.append((selected_sha, baseline["score"], chosen["score"]))
        return {"baseline": {"ok": True}, "candidate": {"ok": True}}
    monkeypatch.setattr("rsiplat.score_backends.ai4ai_dpo_provenance.audit_final_replays", verify)
    run = tmp_path / "run"
    run.mkdir()
    host = SimpleNamespace(run_dir=run, trajectory_journal=lambda: SimpleNamespace(append=lambda *args, **kw: events.append((args, kw))))
    result = plugin.finalize(host, package, {"ok": True})
    assert result["ok"] is True and result["samples"] == 413
    assert result["candidate_sha256"] == digest and result["attempt_id"] == "att-chosen"
    assert result["accuracy_gain"] == pytest.approx(.1)
    assert calls[0] == "baseline" and len(calls) == 2
    assert calls[1] == (selected, "formal", selected.read_bytes())
    assert verified == [(digest, .4, .5)]
    assert unselected.read_bytes() != calls[1][2]
    assert len(events) == 3
    state = json.loads((run / "formal_evaluation/selected/backend_state.json").read_text())
    assert state["receipt"]["model_fingerprint"] == digest
    handle_id=state['id']
    host.resumed=True
    resumed_result=plugin.finalize(host,package,{'ok':True})
    assert resumed_result['ok'] is True and resumed_result['evaluation_handle']['id']==handle_id
    assert len([item for item in calls if isinstance(item,tuple)])==1
    assert len(calls)==3  # fixture baseline call again; real baseline identity is tested separately
    plugin.broker.selected_payload_path=lambda:unselected
    with pytest.raises(ValueError,match='original selection'):plugin.finalize(host,package,{'ok':True})
    assert len(calls)==3
