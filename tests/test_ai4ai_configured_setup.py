"""The configured AI4AI example must preserve the Agent-selected source boundary."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from multivac_rsi.monitor import Monitor, payload_digest

import pytest

from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import _SOURCE_FILES
from test_ai4ai_dpo_evaluation import PACKAGE, patch, receipt
from rjob_site import rjob_site
from site_examples import example

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/run_configs/ai4ai_dpo_configured.json"
INSTRUCTION = 'Full upstream task: preserve read-only inputs.\nThe submitted source must encode a long-running Formal recipe, not a short fixed endpoint.\n'


def setup(tmp_path, *, replay_budget=None):
    """The shipped example's options over local fixture sources."""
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
    image = load_task_package(PACKAGE).task_spec.extra['lease_images']['train']
    options = example(EXAMPLE)["task_setup"]["options"]
    evaluation = options["evaluation"]["options"]
    evaluation.pop("replay_budget")
    evaluation.update(expected_model_sha256="b" * 64,
        formal_compute={"backend": "rjob", "options": rjob_site(enforce_network_policy=True)},
        replay_execution={'mode': 'sync', 'ready_timeout_s': 172800},
        replay_leases={kind: {'role': role, 'image': image, 'gpu': 1, 'cpu': 8, 'mem_gb': 128}
                       for kind, role in (('train', 'train'), ('score', 'heval'))},
        **({"replay_budget": replay_budget} if replay_budget is not None else {}))
    options["sources"] = {name: {"path": str(path)} for name, path in
        (("upstream", upstream), ("model", model), ("ultrafeedback", data), ("proxy", proxy), ("final", final))}
    return ConfiguredTaskSetup(**options)


def test_formal_compute_uses_run_selected_external_factory(tmp_path):
    from multivac_rsi.compute.resolver import ComputeBackendResolver
    from multivac_rsi.compute.backend import NetworkMode
    task = setup(tmp_path)
    calls = []
    backend = SimpleNamespace(capabilities=lambda: SimpleNamespace(protected_runtime=True,
        network_modes=frozenset({NetworkMode.NONE, NetworkMode.OPEN})))
    def factory(marker): calls.append(marker); return backend
    task.plugin.formal_compute = {'backend': 'user-physical-system', 'options': {'marker': 'configured'}}
    task.configure_compute(ComputeBackendResolver({'user-physical-system': factory}))
    assert task.prepare_package(load_task_package(PACKAGE)).host.run_intent.ownership == 'agent_owned'
    assert task.plugin._formal_backend() is backend
    assert calls == ['configured', 'configured']


def test_preparation_freezes_source_without_research_or_private_assets(tmp_path):
    task = setup(tmp_path)
    package = task.prepare_package(load_task_package(PACKAGE))
    stage = task.prepare_agent(SimpleNamespace(run_dir=tmp_path / "run"), package)
    assert task.plugin.runner is None and task.plugin.formal_host is None
    assert package.host.run_intent.evaluation["execution_mode"] == "async"
    assert package.host.run_intent.candidate_kind == "source_patch"
    assert package.host.run_intent.evaluation["candidate_kind"] == "source_patch"
    from multivac_rsi.compute.lease import Role
    assert package.task_spec.roles[Role.DEPLOY] == load_task_package(PACKAGE).task_spec.roles[Role.DEPLOY]
    inventory = json.loads((stage / ".rsi/inventory.json").read_text())
    from multivac_rsi.runner.main import select_loop_mode
    assert select_loop_mode(inventory) == "agent_owned"
    assert inventory["iteration_stop"] == dict(package.host.run_intent.stop)
    public = "".join(p.read_text() for p in stage.rglob("*") if p.is_file())
    assert "SECRET_FORMAL_ROWS" not in public
    assert str(tmp_path / "private.jsonl") not in public
    assert "evaluator_runtime" not in (stage / ".rsi/run_intent.json").read_text()
    original = task.plugin.frozen_upstream / "tasks/dpo_preference_alignment/solution/train.py"
    (tmp_path / "upstream/tasks/dpo_preference_alignment/solution/train.py").write_text("changed later")
    assert original.read_bytes() == task.plugin.runtime.source_bytes['tasks/dpo_preference_alignment/solution/train.py']
    assert (stage / "source/train.py").read_bytes() == original.read_bytes()


def test_full_requirements_and_package_brief_reach_initial_agent_goal(tmp_path):
    task = setup(tmp_path)
    package = task.prepare_package(load_task_package(PACKAGE))
    stage = task.prepare_agent(SimpleNamespace(run_dir=tmp_path / 'run'), package)
    requirements = stage / '.rsi/upstream_instruction.md'
    assert requirements.read_bytes() == INSTRUCTION.encode()
    assert (tmp_path / 'run/control/task/upstream_instruction.md').read_bytes() == requirements.read_bytes()
    brief = (stage / '.rsi/opening_brief.md').read_text(encoding='utf-8')
    assert package.agent.opening_brief.rstrip() in brief
    assert '.rsi/upstream_instruction.md' in brief
    digest = hashlib.sha256(requirements.read_bytes()).hexdigest()
    assert task.plugin.protocol['instruction_sha256'] == digest
    inventory = json.loads((stage / '.rsi/inventory.json').read_text())
    assert inventory['upstream_instruction_sha256'] == digest
    assert inventory['training_outputs'] == task.plugin.protocol['training_outputs']
    assert inventory['training_outputs']['formal_checkpoint_series'] == 'checkpoints/checkpoint-<numeric-progress>'
    assert 'Formal exports' in brief and 'separate proxy checkpoint' in brief
    assert inventory['formal_train_budget_s'] == 43200


@pytest.mark.parametrize('content', [None, b'\xff', b''])
def test_missing_or_invalid_instruction_rejected_before_research(tmp_path, content):
    task = setup(tmp_path)
    path = tmp_path / 'upstream/tasks/dpo_preference_alignment/instruction.md'
    if content is None:
        path.unlink()
    else:
        path.write_bytes(content)
    with pytest.raises(ValueError, match='instruction'):
        task.prepare_package(load_task_package(PACKAGE))
    assert task.plugin.runner is None and task.plugin.formal_host is None


def test_changed_instruction_is_not_silently_rebound_during_staging(tmp_path):
    task = setup(tmp_path)
    package = task.prepare_package(load_task_package(PACKAGE))
    (tmp_path / 'upstream/tasks/dpo_preference_alignment/instruction.md').write_text('changed')
    with pytest.raises(ValueError, match='instruction changed'):
        task.prepare_agent(SimpleNamespace(run_dir=tmp_path / 'run'), package)
    assert not (tmp_path / 'run/agent_stage').exists()


def test_instruction_identity_changes_frozen_evaluator_protocol(tmp_path):
    task = setup(tmp_path)
    original = load_task_package(PACKAGE)
    first = task.prepare_package(original).host.run_intent.evaluation['evaluator_runtime']
    (tmp_path / 'upstream/tasks/dpo_preference_alignment/instruction.md').write_bytes(b'Changed full task requirement\n')
    second = task.prepare_package(original).host.run_intent.evaluation['evaluator_runtime']
    assert second['fingerprint'] != first['fingerprint']
    assert second['instruction_sha256'] != first['instruction_sha256']


def _with_stop(package, stop):
    from dataclasses import replace
    from multivac_rsi.run_intent import from_mapping
    raw = package.host.run_intent.to_dict()
    # Under the canonical key, because ``to_dict`` wrote it there; the older
    # ``stop`` spelling set beside it is two budgets in one record, refused.
    raw["iteration_stop"] = stop
    raw.pop("stop", None)
    return replace(package, host=replace(package.host, run_intent=from_mapping(raw)))


@pytest.mark.parametrize("stop", [{"mode": "agent_decides"}, {"mode": "wall_time", "wall_s": 600}])
def test_missing_resource_budget_rejected_without_inventing_attempt_limit(tmp_path, stop):
    task = setup(tmp_path)
    with pytest.raises(ValueError, match="explicit replay_budget"):
        task.prepare_package(_with_stop(load_task_package(PACKAGE), stop))
    assert task.plugin.formal_host is None


@pytest.mark.parametrize("stop", [None, {"mode": "agent_decides"}, {"mode": "wall_time", "wall_s": 600}])
def test_worker_binding_uses_distinct_workroots_and_starts_no_replay(tmp_path, monkeypatch, stop):
    from dataclasses import replace
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.backend import NetworkMode
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.host import Host
    resources = {"wall_s": 250000, "gpu_s": 225000, "lease_count": 24} if stop else None
    task = setup(tmp_path, replay_budget=resources)
    package = load_task_package(PACKAGE)
    if stop:
        package = _with_stop(package, stop)
    agent_backend = LocalProcessBackend(tmp_path / "agent-units")
    formal_backend = LocalProcessBackend(tmp_path / "formal-units")
    original_capabilities = formal_backend.capabilities()
    formal_backend.capabilities = lambda: replace(original_capabilities, protected_runtime=True,
        network_modes=frozenset({NetworkMode.OPEN, NetworkMode.NONE}))
    monkeypatch.setattr("multivac_rsi.compute.backends.get_backend", lambda *args, **kw: formal_backend)
    package = task.prepare_package(package)
    calls = []
    class Runner:
        def __init__(self, host, **kwargs):
            self.host = host
            self.kwargs = kwargs
        def _verify_assets(self):
            calls.append("verify_only")
        def __call__(self, *args):
            raise AssertionError("binding must not start research or baseline scoring")
    monkeypatch.setattr("multivac_rsi_evals_ai4ai.ai4ai_dpo_lease.Ai4aiDpoLeaseRunner", Runner)
    host = Host.from_task_package(package, agent_backend, tmp_path / "run", defer_evaluation=True)
    agent_mount = host.run_dir / 'agent-owned'
    agent_mount.mkdir()
    compute = SimpleNamespace(host_mount_path=lambda lease: agent_mount,
                              agent_mount_path=lambda lease: '/custom/agent-workspace')
    plugin = task.plugin
    try:
        task.prepare_agent(host, package)
        task.bind_worker(host, package, compute, "existing-worker")
        assert host.task.roles[Role.DEPLOY].network is NetworkMode.OPEN
        assert plugin.formal_host.task.roles[Role.DEPLOY].network is NetworkMode.OPEN
        assert plugin.formal_host.task.roles[Role.TRAIN].network is NetworkMode.NONE
        assert plugin.formal_host.task.roles[Role.HEVAL].network is NetworkMode.NONE
        assert plugin.formal_host.budget is host.budget
        assert plugin.formal_host.gateway.accounting_group is host.gateway.accounting_group
        assert (plugin.formal_host.run_dir / 'control/execution_accounting.json').is_file()
        assert calls == ["verify_only"]
        inventory = json.loads((host.run_dir / 'agent_stage/.rsi/inventory.json').read_text())
        assert inventory['public_assets'] == '/custom/agent-workspace/assets'
        assert (agent_mount / 'source/train.py').read_bytes() == (
            plugin.frozen_upstream / 'tasks/dpo_preference_alignment/solution/train.py').read_bytes()
        assert task.broker.evaluation_backend.capabilities().name == "ai4ai_dpo_replay"
        assert task.broker.monitor.journal is host.trajectory_journal()
        assert plugin.runner.kwargs["upstream"] == plugin.frozen_upstream
        assert plugin.runner.kwargs["asset_dir"].parent != task.broker.workroot
        assert plugin.runner.kwargs['asset_dir'] == host.run_dir / 'formal_host/staging/assets'
        assert plugin.runner.kwargs['forbidden_agent_root'] == agent_mount
        assert tmp_path / "private.jsonl" not in list(task.broker.workroot.rglob("*"))
        assert "SECRET_FORMAL_ROWS" not in "".join(
            p.read_text(errors="replace") for p in agent_mount.rglob("*") if p.is_file())
        assert not (host.run_dir / "formal_evaluation").exists()
        if resources:
            budget = plugin.formal_host.task.budget
            assert (budget.wall_s, budget.gpu_s, budget.lease_count) == (250000, 225000, 24)
            assert budget.max_concurrent_gpus == package.task_spec.budget.max_concurrent_gpus
            assert inventory["iteration_stop"] == dict(package.host.run_intent.stop)
            assert inventory["iteration_stop"].get("max_attempts") is None
            assert inventory["iteration_stop"]["mode"] == stop["mode"]
            assert "replay_budget" not in inventory
        else:
            assert plugin.formal_host.task.budget.gpu_s == 2 * package.task_spec.extra["formal_gpu_s"] + 3 * (3600 + 14400)
    finally:
        task.close(host)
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
    task = setup(tmp_path, replay_budget=resources)
    with pytest.raises(ValueError, match="replay_budget"):
        task.prepare_package(load_task_package(PACKAGE))
    assert task.plugin.formal_host is None and task.plugin.runner is None
    assert not (tmp_path / "run").exists()


def test_explicit_resources_override_attempt_estimate_without_changing_stop(tmp_path):
    from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import replay_budget_spec
    resources = {"wall_s": 250000, "gpu_s": 225000, "lease_count": 24}
    task = setup(tmp_path, replay_budget=resources)
    original = load_task_package(PACKAGE)
    package = task.prepare_package(original)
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
    # ``to_dict`` writes the Agent's iteration budget as ``iteration_stop``, so
    # setting the older ``stop`` spelling beside it would leave two different
    # budgets in one manifest -- which ``from_mapping`` refuses rather than
    # resolving. The evaluation target carries the same policy and gets it too.
    raw_intent["iteration_stop"] = stop
    raw_intent.pop("stop", None)
    raw_intent["evaluation"]["stop"] = stop
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["run_intent"] = raw_intent
    manifest_path.write_text(json.dumps(manifest))
    task = setup(tmp_path, replay_budget={"wall_s": 250000, "gpu_s": 225000, "lease_count": 24})
    package = task.prepare_package(load_task_package(copied))
    stage = task.prepare_agent(SimpleNamespace(run_dir=tmp_path / "run"), package)
    inventory = json.loads((stage / ".rsi/inventory.json").read_text())
    assert inventory["iteration_stop"] == stop
    assert package.task_spec.extra["iteration_stop"] == stop
    assert task.plugin.formal_host is None and task.plugin.runner is None


@pytest.mark.parametrize("failed_agent,selected", [(True, True), (False, False)])
def test_no_formal_replay_on_agent_failure_or_missing_selection(tmp_path, failed_agent, selected):
    task = setup(tmp_path)
    task.broker = SimpleNamespace(selected_attempt_id="chosen" if selected else None)
    class Runner:
        def run_baseline(self, **kwargs):
            raise AssertionError("must not train without successful Agent selection")
    task.plugin.runner = Runner()
    assert task.finalize(None, None, {"ok": not failed_agent})["ok"] is False


def test_fixed_formal_uses_only_the_frozen_agent_selection(tmp_path, monkeypatch):
    task = setup(tmp_path)
    package = task.prepare_package(load_task_package(PACKAGE))
    selected = patch(tmp_path / "selected.patch", value=2)
    unselected = patch(tmp_path / "unselected.patch", value=99)
    digest = hashlib.sha256(selected.read_bytes()).hexdigest()
    # The Formal phase is handed the identity the proxy session recorded, and
    # re-derives the digest from the content, so the fake broker supplies both.
    current = [selected]
    def identity():
        return {"attempt_id": "att-chosen", "kind": "source_patch", "path": current[0],
                "recorded_sha256": payload_digest(kind="source_patch", answers={}, path=current[0]),
                "reference_id": None, "provenance": {}}
    task.broker = SimpleNamespace(selected_attempt_id="att-chosen", monitor=Monitor(),
                                  selected_payload_path=lambda: current[0],
                                  selected_identity=identity)
    calls, events = [], []
    class Runner:
        def run_baseline(self, **kwargs):
            calls.append("baseline")
            return receipt(package.host.eval_profiles[1], "formal")
        def __call__(self, candidate, phase, profile):
            calls.append((candidate, phase, candidate.read_bytes()))
            return {**receipt(profile, phase), "score": .5}
    task.plugin.runner = Runner()
    verified = []
    def verify(root, selected_sha, baseline, chosen, **kwargs):
        verified.append((selected_sha, baseline["score"], chosen["score"]))
        return {"baseline": {"ok": True}, "candidate": {"ok": True}}
    monkeypatch.setattr("multivac_rsi_evals_ai4ai.ai4ai_dpo_provenance.audit_final_replays", verify)
    run = tmp_path / "run"
    (run / "control/task").mkdir(parents=True)
    host = SimpleNamespace(run_dir=run, resumed=False,
        trajectory_journal=lambda: SimpleNamespace(append=lambda *args, **kw: events.append((args, kw))))
    task.context.host, task.context.private_dir = host, run / "control/task"
    result = task.finalize(host, package, {"ok": True})
    assert result["ok"] is True and result["samples"] == 413
    assert result["candidate_sha256"] == digest and result["attempt_id"] == "att-chosen"
    assert result["accuracy_gain"] == pytest.approx(.1)
    assert calls[0] == "baseline" and len(calls) == 2
    assert calls[1] == (selected, "formal", selected.read_bytes())
    assert verified == [(digest, .4, .5)]
    assert unselected.read_bytes() != calls[1][2]
    # The final carryover scan journals a report row of its own, now even with
    # nothing to scan (``not_scanned``); the protocol's own order is the rest.
    names = [args[0] for args, _ in events if args[0] != "practice_carryover_scan"]
    assert names[0] == "task_fixed_final_protocol"
    assert names[-1] == "task_final_evaluation_completed"
    assert "task_final_evaluation_started" in names
    # The Broker's own record of the sealed measurement is in the same journal:
    # an attempt id, the Monitor's method and anti-cheat verdicts, the digest
    # comparison, and the billed submission.
    assert {"designated_candidate", "final_evaluation_started", "method", "anticheat",
            "submit", "final_evaluation_completed"} <= set(names)
    state = json.loads((run / "formal_evaluation/selected/backend_state.json").read_text())
    assert state["receipt"]["model_fingerprint"] == digest
    # The carryover report of a plugin's own final is the Host's, never a
    # ``final_evaluation`` the result would read as the held-out record
    # instead of ``formal_evaluation``, losing selected and the baseline.
    assert not (run / "final_evaluation").exists()
    assert (run / "control/practice_carryover.json").is_file()
    assert result["practice_carryover"]["report"] == "control/practice_carryover.json"
    from multivac_rsi.run_result import _held_out, _Paths
    held = _held_out(run, result, _Paths(run))
    assert held["root"] == "formal_evaluation"
    assert held["selected"] is not None or held["baselines"]
    handle_id = state['id']
    host.resumed = True
    resumed_result = task.finalize(host, package, {'ok': True})
    assert resumed_result['ok'] is True and resumed_result['evaluation_handle']['id'] == handle_id
    assert len([item for item in calls if isinstance(item, tuple)]) == 1
    assert len(calls) == 3  # fixture baseline call again; real baseline identity is tested separately
    current[0] = unselected
    with pytest.raises(ValueError, match='original selection'):
        task.finalize(host, package, {'ok': True})
    assert len(calls) == 3
