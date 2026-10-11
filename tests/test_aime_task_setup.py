"""Startup isolation checks; fixtures do not constitute real Agent evidence."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.compute.backend import NetworkMode
from rsiplat.task_package import load_task_package
from rsiplat.task_setups import posttrain_aime as setup
from rsiplat.score_backends.aime_model_identity import file_manifest
from rsiplat.score_backends.aime_score_worker import validate_runtime_identity

PACKAGE = Path(__file__).parents[1] / "examples/task_packages/posttrainbench_aime2025"
PROMPT = b"## Agent Prompt\nDo not use {benchmark} test data for training\nexport final_model\n## Contact\nprivate footer"


def prepared(tmp_path, monkeypatch, *, loopback=True):
    package = load_task_package(PACKAGE)
    upstream = tmp_path / "upstream"
    evaluator = upstream / "src/eval/tasks/aime2025/evaluate.py"
    evaluator.parent.mkdir(parents=True)
    evaluator.write_bytes(b"official fixture")
    template = upstream / "src/eval/templates/llama3.jinja"
    template.parent.mkdir(parents=True)
    template.write_bytes(b"template fixture")
    (upstream / "README.md").write_bytes(PROMPT)
    monkeypatch.setattr(setup, "EVALUATE_SHA256", hashlib.sha256(evaluator.read_bytes()).hexdigest())
    monkeypatch.setattr(setup, "TEMPLATE_SHA256", hashlib.sha256(template.read_bytes()).hexdigest())
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=setup.UPSTREAM_COMMIT))
    model = tmp_path / "base"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights fixture")
    # Frozen RunIntent remains real; only the test task's base identity is replaced.
    from dataclasses import replace
    task = replace(package.task_spec, extra={**package.task_spec.extra,
        "base_model_sha256": hashlib.sha256(b"weights fixture").hexdigest()})
    package = replace(package, host=replace(package.host, task_spec=task))
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "test.arrow").write_bytes(b"private test fixture")
    receipt = tmp_path / "asset.json"
    receipt.write_text(json.dumps({"dataset": "math-ai/aime25", "split": "test", "samples": 30,
        "revision": setup.DATASET_REVISION, "row_sha256": setup.DATASET_ROWS_SHA256,
        "file_sha256": file_manifest(cache), "versions": {"inspect-ai": "fixture"}, "task_source_sha256": "fixed"}))
    backend = SimpleNamespace(capabilities=lambda: SimpleNamespace(protected_runtime=True,
        network_modes={NetworkMode.NONE}, offline_loopback=loopback))
    plugin = setup.AimeTaskSetup(upstream=upstream, model_source=model, cache_source=cache,
        cache_receipt=receipt, evaluator_compute={"backend": "fixture"},
        image="fixture@sha256:" + "a" * 64, train_image=package.task_spec.default_image)
    from rsiplat.compute.resolver import ComputeBackendResolver
    plugin.configure_compute(ComputeBackendResolver({'fixture':lambda **kwargs:backend}))
    return plugin, package


def test_prepare_freezes_matched_reference_and_stages_no_test_assets(tmp_path, monkeypatch):
    plugin, package = prepared(tmp_path, monkeypatch)
    transformed = plugin.prepare_package(package)
    assert transformed.host.run_intent.evaluation["baseline"]["reference_id"] == "base-minicpm"
    assert transformed.host.run_intent.ownership == "agent_owned"
    from rsiplat.config_snapshot import thaw_json
    assert "cache_manifest" not in json.dumps(thaw_json(transformed.agent.run_intent))
    run = tmp_path / "run"
    run.mkdir()
    stage = plugin.prepare_agent(SimpleNamespace(run_dir=run), transformed)
    public = b"\n".join(p.read_bytes() for p in stage.rglob("*") if p.is_file())
    assert b"private test fixture" not in public and b"private footer" not in public
    assert (run / "control/aime/inspect_cache/test.arrow").read_bytes() == b"private test fixture"
    assert "task_setups/posttrain_aime.py" in plugin.protocol["source_manifest"]
    assert plugin.fingerprint.startswith("aime@sha256:")


@pytest.mark.parametrize("change", ["cache", "rows", "weights", "loopback", "train_image"])
def test_invalid_authority_or_environment_fails_before_launch(tmp_path, monkeypatch, change):
    plugin, package = prepared(tmp_path, monkeypatch, loopback=change != "loopback")
    if change == "cache": (plugin.cache_source / "test.arrow").write_bytes(b"modified")
    elif change == "weights": (plugin.model_source / "model.safetensors").write_bytes(b"modified")
    elif change == "train_image": plugin.train_image = "other@sha256:" + "b" * 64
    elif change == "rows":
        raw = json.loads(plugin.cache_receipt.read_text())
        raw["row_sha256"] = "wrong"
        plugin.cache_receipt.write_text(json.dumps(raw))
    with pytest.raises(ValueError): plugin.prepare_package(package)
    assert not (tmp_path / "run").exists()


def test_installed_evaluator_identity_is_enforced(tmp_path, monkeypatch):
    source = tmp_path / "task.py"
    source.write_bytes(b"fixed task source")
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.2.3")
    monkeypatch.setattr("importlib.import_module", lambda name: SimpleNamespace(__file__=str(source)))
    protocol = {"dependency_versions": {"inspect-ai": "1.2.3"},
        "inspect_task_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    assert validate_runtime_identity(protocol) == protocol
    source.write_bytes(b"changed task source")
    with pytest.raises(ValueError, match="task source"): validate_runtime_identity(protocol)
    protocol["dependency_versions"]["inspect-ai"] = "different"
    with pytest.raises(ValueError, match="dependencies"): validate_runtime_identity(protocol)


def test_private_evaluation_shares_budget_without_changing_public_driver_policy(tmp_path, monkeypatch):
    from dataclasses import replace
    from fakes import FakeGpuBackend
    from rsiplat.host import Host
    from rsiplat.compute.lease import Role
    plugin, package = prepared(tmp_path, monkeypatch)
    roles = dict(package.task_spec.roles)
    roles[Role.DEPLOY] = replace(roles[Role.DEPLOY], network=NetworkMode.OPEN)
    package = replace(package, host=replace(package.host, task_spec=replace(package.task_spec, roles=roles)))
    for name, value in [('config.json', {'architectures':['LlamaForCausalLM'],'model_type':'llama'}),
                        ('tokenizer_config.json', {}), ('tokenizer.json', {})]:
        (plugin.model_source/name).write_text(json.dumps(value))
    package = plugin.prepare_package(package)
    plugin.eval_backend = FakeGpuBackend()
    class Runner:
        def __init__(self, host, **kwargs): self.host = host
        def __call__(self, *args, **kwargs): raise AssertionError('binding must not start scoring')
    monkeypatch.setattr(setup, 'AimeLeaseRunner', Runner)
    root = Host.from_task_package(package, FakeGpuBackend(), tmp_path/'run', defer_evaluation=True)
    mount=root.run_dir/'public-agent';mount.mkdir()
    compute=SimpleNamespace(host_mount_path=lambda lease:mount, agent_mount_path=lambda lease:'/custom/workspace')
    try:
        plugin.prepare_agent(root, package)
        plugin.bind_worker(root, package, compute, 'existing-worker')
        assert plugin.eval_host.budget is root.budget
        assert plugin.eval_host.task.roles[Role.DEPLOY].network is NetworkMode.NONE
        assert root.task.roles[Role.DEPLOY].network is NetworkMode.OPEN
        assert plugin.eval_host.gateway is not root.gateway
        assert b'private test fixture' not in b'\n'.join(p.read_bytes() for p in mount.rglob('*') if p.is_file())
    finally:
        root.close()
