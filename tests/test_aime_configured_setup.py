"""Startup isolation checks on the configured AIME example; fixtures are not real Agent evidence."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backend import NetworkMode
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from site_examples import example
from multivac_rsi_evals_posttrain.aime_model_identity import file_manifest
from multivac_rsi_evals_posttrain.aime_score_worker import validate_runtime_identity

PACKAGE = Path(__file__).parents[1] / "examples/task_packages/posttrainbench_aime2025"
EXAMPLE = Path(__file__).parents[1] / "examples/run_configs/posttrain_aime2025_configured.json"
PROMPT = b"## Agent Prompt\nDo not use {benchmark} test data for training\nexport final_model\n## Contact\nprivate footer"


def caps(*, loopback=True):
    return SimpleNamespace(protected_runtime=True, network_modes={NetworkMode.NONE}, offline_loopback=loopback)


def prepared(tmp_path, monkeypatch, *, loopback=True, backend=None):
    """The shipped example's options over local fixture sources."""
    package = load_task_package(PACKAGE)
    upstream = tmp_path / "upstream"
    evaluator = upstream / "src/eval/tasks/aime2025/evaluate.py"
    evaluator.parent.mkdir(parents=True)
    evaluator.write_bytes(b"official fixture")
    template = upstream / "src/eval/templates/llama3.jinja"
    template.parent.mkdir(parents=True)
    template.write_bytes(b"template fixture")
    (upstream / "README.md").write_bytes(PROMPT)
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
        "revision": "fixture-revision", "row_sha256": "fixture-rows",
        "file_sha256": file_manifest(cache), "versions": {"inspect-ai": "fixture"}, "task_source_sha256": "fixed"}))
    if backend is None:
        backend = SimpleNamespace(capabilities=lambda: caps(loopback=loopback))
    options = example(EXAMPLE)["task_setup"]["options"]
    options["evaluation"]["options"].update(evaluator_compute={"backend": "fixture"}, image="fixture@sha256:" + "a" * 64,
        evaluate_sha256=hashlib.sha256(evaluator.read_bytes()).hexdigest(),
        template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),
        dataset_revision="fixture-revision", dataset_rows_sha256="fixture-rows")
    options["sources"] = {name: {"path": str(path)} for name, path in
        (("upstream", upstream), ("model", model), ("cache", cache), ("cache_receipt", receipt))}
    setup = ConfiguredTaskSetup(**options)
    loadable(model)
    train_model(setup, model)
    from multivac_rsi.compute.resolver import ComputeBackendResolver
    setup.configure_compute(ComputeBackendResolver({'fixture': lambda **kwargs: backend}))
    return setup, package


def train_model(setup, model):
    from multivac_rsi.artifacts import path_identity
    setup.validate_research_configuration(SimpleNamespace(training={'model': {'path': str(model),
        'sha256': path_identity(model)['sha256']}, 'allow_model_evolution': False}))


def loadable(model):
    for name, value in [('config.json', {'architectures': ['LlamaForCausalLM'], 'model_type': 'llama'}),
                        ('tokenizer_config.json', {}), ('tokenizer.json', {})]:
        (model / name).write_text(json.dumps(value))


def test_prepare_freezes_matched_reference_and_stages_no_test_assets(tmp_path, monkeypatch):
    setup, package = prepared(tmp_path, monkeypatch)
    transformed = setup.prepare_package(package)
    assert transformed.host.run_intent.evaluation["baseline"]["reference_id"] == "base-minicpm"
    assert transformed.host.run_intent.ownership == "agent_owned"
    from multivac_rsi.config_snapshot import thaw_json
    assert "cache_manifest" not in json.dumps(thaw_json(transformed.agent.run_intent))
    run = tmp_path / "run"
    run.mkdir()
    stage = setup.prepare_agent(SimpleNamespace(run_dir=run), transformed)
    public = b"\n".join(p.read_bytes() for p in stage.rglob("*") if p.is_file())
    assert b"private test fixture" not in public and b"private footer" not in public
    assert (stage / ".rsi/upstream_instruction.md").read_bytes().startswith(b"## Agent Prompt")
    assert (run / "control/task/inspect_cache/test.arrow").read_bytes() == b"private test fixture"
    assert "multivac_rsi_evals_posttrain/aime.py" in setup.plugin.protocol["source_manifest"]
    assert setup.plugin.fingerprint.startswith("aime@sha256:")


@pytest.mark.parametrize("change", ["cache", "rows", "weights", "loopback", "train_route"])
def test_invalid_authority_or_environment_fails_before_launch(tmp_path, monkeypatch, change):
    setup, package = prepared(tmp_path, monkeypatch, loopback=change != "loopback")
    if change == "cache": (tmp_path / "cache/test.arrow").write_bytes(b"modified")
    elif change == "weights": (tmp_path / "base/model.safetensors").write_bytes(b"modified")
    elif change == "train_route":
        from dataclasses import replace
        package=replace(package,host=replace(package.host,task_spec=replace(package.task_spec,
            extra={**package.task_spec.extra,'service_only_roles':[]})))
    elif change == "rows":
        raw = json.loads((tmp_path / "asset.json").read_text())
        raw["row_sha256"] = "wrong"
        (tmp_path / "asset.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError): setup.prepare_package(package)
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


def eval_fixture():
    """FakeGpuBackend with the protected offline capabilities AIME requires."""
    from dataclasses import replace
    from fakes import FakeGpuBackend
    class Backend(FakeGpuBackend):
        def capabilities(self):
            return replace(super().capabilities(), protected_runtime=True, offline_loopback=True)
    return Backend()


def test_private_evaluation_shares_budget_without_changing_public_driver_policy(tmp_path, monkeypatch):
    from dataclasses import replace
    from fakes import FakeGpuBackend
    from multivac_rsi.host import Host
    from multivac_rsi.compute.lease import Role
    setup, package = prepared(tmp_path, monkeypatch, backend=eval_fixture())
    roles = dict(package.task_spec.roles)
    roles[Role.DEPLOY] = replace(roles[Role.DEPLOY], network=NetworkMode.OPEN)
    package = replace(package, host=replace(package.host, task_spec=replace(package.task_spec, roles=roles)))
    loadable(tmp_path / "base")
    train_model(setup, tmp_path / "base")
    package = setup.prepare_package(package)
    class Runner:
        def __init__(self, host, **kwargs): self.host = host
        def __call__(self, *args, **kwargs): raise AssertionError('binding must not start scoring')
    monkeypatch.setattr('multivac_rsi_evals_posttrain.aime_lease.AimeLeaseRunner', Runner)
    root = Host.from_task_package(package, FakeGpuBackend(), tmp_path/'run', defer_evaluation=True)
    mount=root.run_dir/'public-agent';mount.mkdir()
    compute=SimpleNamespace(host_mount_path=lambda lease:mount, agent_mount_path=lambda lease:'/custom/workspace')
    plugin = setup.plugin
    try:
        setup.prepare_agent(root, package)
        setup.bind_worker(root, package, compute, 'existing-worker')
        assert plugin.eval_host.budget is root.budget
        assert plugin.eval_host.task.roles[Role.DEPLOY].network is NetworkMode.NONE
        assert root.task.roles[Role.DEPLOY].network is NetworkMode.OPEN
        assert (mount/'methods/starter/run.py').is_file() and not (mount/'starter_train.py').exists()
        assert (mount/'self/base/model.safetensors').read_bytes() == b'weights fixture'
        assert plugin.eval_host.gateway is not root.gateway
        assert b'private test fixture' not in b'\n'.join(p.read_bytes() for p in mount.rglob('*') if p.is_file())
    finally:
        setup.close(root)
        root.close()


def test_configured_aime_method_code_feedback_and_selected_final_protocol(tmp_path,monkeypatch):
    """Scripted CPU caller and explicit scoring fixture; no actual AIME/model run."""
    from dataclasses import replace
    import shutil,sys
    from fakes import FakeGpuBackend
    from test_run_config import setup_config,worker_settings
    from test_python_method_training import METHOD
    from multivac_rsi.artifacts import path_identity
    from multivac_rsi.run_config import RunConfig,run_from_config
    from multivac_rsi.agent_gate import AgentGateHandler
    from multivac_rsi_evals_posttrain.aime_evaluation import validate_model_directory
    private=eval_fixture()
    setup,package=prepared(tmp_path,monkeypatch,backend=private)
    model=tmp_path/'base';loadable(model)
    package_copy=tmp_path/'aime-package';shutil.copytree(package.root,package_copy)
    roles=dict(package.task_spec.roles)
    # The public CPU process is explicitly dev-open; physical isolation is not tested.
    from multivac_rsi.compute.lease import Role
    roles[Role.TRAIN]=replace(roles[Role.TRAIN],network=NetworkMode.OPEN)
    replace(package.task_spec,roles=roles).save(package_copy/'task_spec.json')
    setup.plugin.compute_config={'backend':'eval-fixture','options':{}}
    calls=[]
    class Runner:
        def __init__(self,host,*,fingerprint,**kwargs):self.host=host;self.fingerprint=fingerprint
        def __call__(self,path,*,run_dir):
            digest,weights=validate_model_directory(path)
            value=(path/'model.safetensors').read_text();score=.1 if value=='weights fixture' else min(float(value)/10,.9)
            calls.append(value)
            return {'status':'passed','samples':30,'model_sha256':digest,'weight_fingerprint':weights,
                'evaluator_fingerprint':self.fingerprint,'accuracy':score}
    monkeypatch.setattr('multivac_rsi_evals_posttrain.aime_lease.AimeLeaseRunner',Runner)
    class SetupEntry:
        name='configured'
        def load(self):return lambda:setup
    class BackendEntry:
        name='eval-fixture'
        def load(self):return lambda **options:private
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{'multivac_rsi.task_setups':[SetupEntry()],
        'multivac_rsi.backends':[BackendEntry()]})
    path,raw=setup_config(tmp_path)
    raw['package']=str(package_copy);raw['plugins']={'compute':['eval-fixture']}
    raw['agent'].update(transport='compute_worker',worker=worker_settings())
    raw['task_setup']={'plugin':'configured','options':{}}
    raw['training']={'adapter_config':{'adapter':'python_method','algorithm':'posttrain','entrypoint':'run.py',
        'python':sys.executable,'output_subdir':'final_model','required_output_files':['config.json','tokenizer_config.json'],
        'nonempty_output_globs':['*.safetensors'],'lease':{'image':'cpu-label','gpu':0,'cpu':1,'mem_gb':1,'timeout_s':30}},
        'model':{'path':str(model),'sha256':path_identity(model)['sha256']},
        'recipe':{'steps':1},'mutable_fields':['/steps'],'data_roots':['methods'],'allow_model_evolution':False}
    path.write_text(json.dumps(raw))
    def launch(host,spec,worker,*,stage_dir,on_ready,finalize_context=None):
        mount=host.run_dir/'agent-workspace';mount.mkdir()
        on_ready(SimpleNamespace(host_mount_path=lambda lease:mount,agent_mount_path=lambda lease:'/workspace/mount_space'),'cpu-fixture-agent')
        gate=AgentGateHandler(host.agent_context().compute,gateway=host.gateway,
            training_action=host.training_action(),eval_broker=host.evaluation_session())
        def call(op,**body):
            response=gate.handle({'op':op,**body});assert response['ok'],response
            return response['result']
        ack=call('eval.submit_reference',reference_id='base-minicpm')
        assert call('eval.wait',attempt_id=ack['attempt_id'],timeout_s=10)['metrics']['accuracy']==.1
        code=METHOD.replace("b'initial'","b'weights fixture'").replace("(out/'config.json').write_text('{}')",
            "[(out/name).write_bytes((model/name).read_bytes()) for name in ['config.json','tokenizer_config.json','tokenizer.json']]")
        for index in (1,2):
            directory=mount/'methods'/str(index);directory.mkdir()
            (directory/'run.py').write_text(code if index==1 else code.replace("cfg['steps']+","cfg['steps']*4+"))
            (directory/'aux.txt').write_text('1' if index==1 else '3')
            (mount/'request.json').write_text(json.dumps({'data_path':f'methods/{index}','changes':{'/steps':index}}))
            job=f'round-{index}';call('train.submit',path='request.json',request_id=job)
            result=call('train.wait',job_id=job,timeout_s=30);assert result['state']=='completed'
            assert len(result['resource_receipts'])==1
            call('train.evaluate',job_id=job,attempt_id=f'eval-{index}',rationale='Agent changes method after aggregate feedback',changed_surface='code,data')
            assert call('eval.wait',attempt_id=f'eval-{index}',timeout_s=10)['status']=='completed'
            assert call('eval.last_result')['metrics']['accuracy']==(.2 if index==1 else .9)
        assert len(host.gateway._live)==2 and all(live.rec.state.terminal for live in host.gateway._live.values())
        assert call('eval.request_final',attempt_id='eval-2')['selected']
        assert b'private test fixture' not in b'\n'.join(file.read_bytes() for file in mount.rglob('*') if file.is_file())
        return {'ok':True,'stop':'agent'}
    monkeypatch.setattr('multivac_rsi.agent_worker.run_configured_worker',launch)
    report=run_from_config(RunConfig.load(path))
    assert report['ok'] and report['task_finalization']['samples']==30
    assert calls==['weights fixture','2','11','11'] and not private.provisioned
