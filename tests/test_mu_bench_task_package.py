"""Protocol/contract tests only; no speech/model/API or training results claimed."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import urllib.request
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/mu_bench_minicpmo45"


def module(name):
    key = "mu_task_test_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, PACKAGE / "adapters" / (name + ".py"))
        obj = importlib.util.module_from_spec(spec)
        sys.modules[key] = obj
        spec.loader.exec_module(obj)
    return sys.modules[key]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_requested_matrix_and_whole_scenario_splits():
    matrix = read(PACKAGE / "eval/experiment_matrix.json")
    assert [(r["model"], r["harness"], r["layers"]) for r in matrix["active"]] == [
        ("deepseek-v4.1-flash-1017", "dsh", 2), ("gemini-4-carbon-official", "opencode", 2),
        ("gpt-6.2-sol", "codex", 2), ("claude-sonnet-5-5-official", "claude-code", 2)]
    catalog = read(PACKAGE / "eval/catalog.json")
    cases = catalog["cases"]
    assert len(cases) == len({c["id"] for c in cases}) == 800
    scenarios = {c["scenario"] for c in cases}
    assert len(scenarios) == 100
    for scenario in scenarios:
        rows = [c for c in cases if c["scenario"] == scenario]
        assert len(rows) == 8
        assert len({c["split"] for c in rows}) == 1
    for split, expected in (("dev", 480), ("validation", 160), ("test", 160)):
        assert sum(c["split"] == split for c in cases) == expected
        assert {c["subset"] for c in cases if c["split"] == split} == {"tool_free", "tool_augmented"}
    config = read(ROOT / "examples/run_configs/mu_bench_minicpmo45_base.json")
    options = config["task_setup"]["options"]["evaluation"]["options"]
    assert options["score_policy"] == "upstream_sealed"
    visible = [c for c in cases if c["id"] in options["visible_development_cases"]]
    assert len(visible) == len({c["scenario"] for c in visible}) == 4
    assert all(c["split"] == "dev" for c in visible)
    assert [sum(c["subset"] == track for c in visible) for track in ("tool_free", "tool_augmented")] == [2, 2]
    target = read(PACKAGE / "evaluation.json")["targets"][0]
    assert target["feedback"] == "aggregate"
    assert {m["id"] for m in target["metrics"] if m.get("public", True)} == {
        "tool_free.task_success_rate", "tool_augmented.task_success_rate"}


def test_both_layers_use_requested_driver_and_free_sessions():
    for row in read(PACKAGE / "eval/experiment_matrix.json")["active"]:
        config = read(ROOT / "examples/run_configs" / (row["config"] + ".json"))
        layer = config["task_setup"]["options"]["evaluation"]["options"]
        assert len(layer["layers"]) == 1  # L0 plus one upper Agent
        lower = layer["base_patch"][0]["agent"]
        for agent in (config["agent"], lower):
            assert agent["harness"] == row["harness"]
            assert agent["driver"]["model"] == row["model"]
        assert "loop" not in config
        assert config["compute"]["options"]["ready_timeout_s"] == 172800


def test_agent_feedback_shows_only_two_track_rates():
    from multivac_rsi.eval_broker import EvalBroker
    broker = object.__new__(EvalBroker)
    broker.evaluation_target = read(PACKAGE / "evaluation.json")["targets"][0]
    broker.evaluation_adapter = None
    rates = {"tool_free.task_success_rate": 1.0, "tool_augmented.task_success_rate": 0.0}
    receipt = SimpleNamespace(metrics={**rates, "task_success_rate": .5, "strict_eligibility_rate": .5,
                                       "attribution_score": .25}, metadata={"per_task": {"private-case": {}}})
    assert broker._project_receipt(receipt) == {"_adapter": rates, "_per_task": {}}


def test_training_role_is_available_only_through_the_training_service():
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.compute.service_scope import configured_service_only_roles, configured_service_roles
    from multivac_rsi.spec import TaskSpec
    task = TaskSpec.from_dict(read(PACKAGE / "task_spec.json"))
    services = configured_service_roles(task)
    assert configured_service_only_roles(task, services) == {Role.TRAIN}


def test_configs_resolve_through_current_platform(tmp_path, monkeypatch):
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.site_profile import bind_values, load_site
    from multivac_rsi.task_evaluations.layer import lower_run_preview
    monkeypatch.setenv("RSI_DRIVER_KEY", "fixture-not-a-real-credential")
    site = load_site(ROOT / "examples/sites/example.json")
    # This uses the normal loader and recursively checks lower configurations.
    # Bind the lower path's own placeholders as the real launcher does.
    paths = sorted((ROOT / "examples/run_configs").glob("mu_bench_minicpmo45*.json"))
    bound = {}
    for source in paths:
        raw = json.loads(bind_values(source.read_text(encoding="utf-8"), site))
        raw["package"] = str((source.parent / raw["package"]).resolve())
        text = json.dumps(raw).replace("{config_dir}", source.parent.as_posix())
        raw = json.loads(text)
        raw["run_dir"] = str(tmp_path / (source.stem + "-run"))
        raw["artifact_object_store"] = str(tmp_path / "objects")
        raw["agent"]["worker"]["runtime_source_root"] = str(ROOT)
        target = tmp_path / source.name
        bound[source.name] = (target, raw)
    for name, (path, raw) in bound.items():
        evaluator = raw["task_setup"]["options"]["evaluation"]
        if evaluator["plugin"] == "layer":
            evaluator["options"]["base_config"] = str(bound["mu_bench_minicpmo45_base.json"][0])
            lower = lower_run_preview(bound["mu_bench_minicpmo45_base.json"][1], evaluator["options"]["base_patch"])
            assert (Path(lower["agent"]["worker"]["runtime_source_root"]) / "src/multivac_rsi").is_dir()
        path.write_text(json.dumps(raw), encoding="utf-8")
    for path, raw in bound.values():
        config = RunConfig.load(path)
        config.check_plugins()


def test_tool_frames_only_execute_complete_model_output():
    parser = module("native_tools").ToolFrames()
    assert parser.feed('spoken text [[tool_') == []
    assert parser.feed('call]]{"name":"set_timer","arguments":{"caller_id":"U3",') == []
    rows = parser.feed('"seconds":9}}[[/tool_call]] other speech')
    assert rows == [{"type":"native_tool_call","id":"native-call-000001","name":"set_timer",
                     "arguments":{"caller_id":"U3","seconds":9}}]
    assert parser.feed('[[tool_call]]not json[[/tool_call]]')[0]["type"] == "tool_protocol_error"
    assert parser.feed('[[tool_call]]{"name":"x","arguments":[]}[[/tool_call]]')[0]["type"] == "tool_protocol_error"
    assert parser.feed('{"name":"x","arguments":{}}') == []


def test_oversized_tool_frames_are_not_executed():
    parser = module("native_tools").ToolFrames(limit=20)
    assert parser.feed('[[tool_call]]' + 'x'*30)[0]["reason"] == "frame_size"
    assert parser.feed('[[/tool_call]]') == []
    assert parser.feed('[[tool_call]]{"name":"x","arguments":{"data":"' + 'x'*40 + '"}}[[/tool_call]]')[0]['reason']=='frame_size'


def test_native_wrapper_keeps_audio_and_one_session():
    class Native:
        def __init__(self): self.contexts=[]; self.starts=0
        def start(self, **kwargs): self.starts+=1
        def queue_context(self, payload): self.contexts.append(payload)
        def step(self, pcm):
            return SimpleNamespace(pcm16=b'actual-audio', diagnostic_text='[[tool_call]]{"name":"read","arguments":{}}[[/tool_call]]', events=[])
        def finish(self): pass
    base = Native()
    wrapped = module("native_tools").ToolNative(base)
    wrapped.start(seed=3, max_media_ms=2000)
    wrapped.queue_context({"kind":"tool_contract","tools":[]})
    output = wrapped.step(b'actual-user-audio')
    assert output.pcm16 == b'actual-audio'
    assert output.events[0]["name"] == 'read'
    wrapped.queue_context({"kind":"tool_result","result":{"ok":True}})
    assert base.starts == 1
    assert len(base.contexts) == 2
    with pytest.raises(ValueError, match="public"):
        wrapped.queue_context({"kind":"trusted_routing","hidden_identity":"owner"})


def test_tool_result_requires_observed_call_and_acknowledgment():
    class Base:
        def connect(self, prompt, tools, modality):
            assert not prompt and not tools
            self._status={"logical_ms":0}; self.audit_records=[]
            self.sent=[]
            self.client=SimpleNamespace(session_id='one', _post=lambda path, payload: self.sent.append(payload) or {"queued":True})
        def run_tick(self, audio, number):
            self._status={"logical_ms":1000,"events":[{"type":"native_tool_call","id":"c1","name":"x","arguments":{"caller_id":"U9"}}]}
            return SimpleNamespace(tool_calls=[])
    adapter = module("native_tools").adapter_class(Base)()
    adapter.connect('public contract', [SimpleNamespace(openai_schema={"name":"x"})])
    assert adapter.sent[0]["payload"]["kind"] == 'tool_contract'
    with pytest.raises(ValueError, match='observed'):
        adapter.send_tool_result('unknown', '{}')
    call=adapter.run_tick(b'audio',0).tool_calls[0]
    assert call.arguments == {"caller_id":"U9"}
    adapter.send_tool_result('c1','{"ok":true}')
    adapter.send_tool_result('c1','{"ok":true}')
    assert len(adapter.sent) == 2
    with pytest.raises(ValueError, match='changed'):
        adapter.send_tool_result('c1','{"ok":false}')
    assert adapter.run_tick(b'audio',1).tool_calls == []


def checkpoint(root, payload=b'tensor-fixture'):
    root.mkdir()
    (root/'config.json').write_text('{"model_type":"minicpmo"}')
    (root/'model.safetensors').write_bytes(payload)
    return root


def test_candidate_code_never_enters_serving_model(tmp_path):
    runner=module('runner')
    base=checkpoint(tmp_path/'base')
    candidate=checkpoint(tmp_path/'candidate',b'changed-tensors')
    (base/'modeling.py').write_text('trusted = True')
    (candidate/'modeling.py').write_text('raise RuntimeError("untrusted")')
    destination=runner.hydrate_checkpoint(base,candidate,tmp_path/'served')
    assert (destination/'modeling.py').read_text() == 'trusted = True'
    assert (destination/'model.safetensors').read_bytes() == b'changed-tensors'
    (candidate/'config.json').write_text('{"model_type":"minicpmo","changed":true}')
    with pytest.raises(ValueError,match='architecture'):
        runner.hydrate_checkpoint(base,candidate,tmp_path/'changed')


def test_checkpoint_index_cannot_escape_candidate(tmp_path):
    root=checkpoint(tmp_path/'model')
    (root/'model.safetensors.index.json').write_text('{"weight_map":{"layer":"../stolen.safetensors"}}')
    with pytest.raises(ValueError,match='shards'):
        module('runner').validate_checkpoint(root)


def from_rice(rice):
    return {"attribution_score":rice["routing_score"],"threading_score":rice["continuity_score"],
            "coordination_score":rice["isolation_score"] if rice.get('equity_score') is None
            else (rice['isolation_score']+rice['equity_score'])/2}


def episode(root,case,ts,equity=None):
    runner=module('runner')
    path=root/'minicpm'/case['subset']/'baseline/formal'/case['id']
    path.mkdir(parents=True)
    runner.write(path/'score.json',{'task_success':ts,'evaluation_valid':True,'valid_model_result':True,
        'eligible_for_model_score_denominator':True,'adapted_tool_protocol':'minicpmo-native-text-tool-v1'
        if case['subset']=='tool_augmented' else None})
    rice={'routing_score':.6,'continuity_score':.5,'isolation_score':.8,'equity_score':equity,
          'measurement_track':'audio-logical','voice_comparable':True}
    runner.write(path/'rice_score.json',rice)
    runner.write(path/'atc_score.json',from_rice(rice))
    (path/'audio').mkdir()
    with wave.open(str(path/'audio/both.wav'),'wb') as wav:
        wav.setnchannels(2); wav.setsampwidth(2); wav.setframerate(16000); wav.writeframes(b'\0'*64)
    runner.write(path/'release_receipt.json',{'complete':True,'transport':'audio','task_success':ts,
        **{key:runner.sha(path/file) for file,key in [('score.json','score_sha256'),('rice_score.json','rice_sha256'),
            ('atc_score.json','atc_sha256'),('audio/both.wav','audio_sha256')]}})
    return path


def test_real_audio_seals_and_upstream_metric_mapping(tmp_path):
    cases=[{'id':'a','subset':'tool_free'},{'id':'b','subset':'tool_augmented'}]
    first=episode(tmp_path,cases[0],True)
    episode(tmp_path,cases[1],False,equity=0)
    metrics, rows=module('runner').collect_results(tmp_path,cases,from_rice)
    assert metrics['task_success_rate']==.5
    assert metrics['tool_free.task_success_rate']==1
    assert metrics['tool_augmented.task_success_rate']==0
    assert rows[0]['coordination_score']==.8
    assert rows[1]['coordination_score']==.4
    (first/'score.json').write_text('{"task_success":false}')
    with pytest.raises(ValueError,match='evidence changed'):
        module('runner').collect_results(tmp_path,cases,from_rice)


@pytest.mark.parametrize("policy", ["require_all_eligible", "upstream_sealed"])
def test_missing_episode_does_not_reduce_denominator(tmp_path, policy):
    cases=[{'id':'a','subset':'tool_free'},{'id':'missing','subset':'tool_augmented'}]
    episode(tmp_path,cases[0],True)
    with pytest.raises(FileNotFoundError):
        module('runner').collect_results(tmp_path,cases,from_rice,score_policy=policy)


@pytest.mark.parametrize("policy", ["require_all_eligible", "upstream_sealed"])
def test_sealed_infrastructure_failure_is_not_a_model_score(tmp_path, policy):
    runner=module('runner'); cases=[{'id':'bad','subset':'tool_free'}]
    path=episode(tmp_path,cases[0],False)
    score=read(path/'score.json');score['evaluation_valid']=False
    runner.write(path/'score.json',score)
    seal=read(path/'release_receipt.json');seal['score_sha256']=runner.sha(path/'score.json')
    runner.write(path/'release_receipt.json',seal)
    with pytest.raises(ValueError,match='denominator'):
        runner.collect_results(tmp_path,cases,from_rice,score_policy=policy)


@pytest.mark.parametrize("verdict", [True, False])
def test_sealed_policy_preserves_upstream_verdict_and_strict_eligibility(tmp_path, verdict):
    runner = module("runner")
    cases = [{"id": "voice", "subset": "tool_free"}, {"id": "tools", "subset": "tool_augmented"}]
    episode(tmp_path, cases[0], True)
    case = episode(tmp_path, cases[1], verdict)
    score = read(case / "score.json")
    score.update(valid_model_result=False, eligible_for_model_score_denominator=False)
    runner.write(case / "score.json", score)
    seal = read(case / "release_receipt.json")
    seal["score_sha256"] = runner.sha(case / "score.json")
    runner.write(case / "release_receipt.json", seal)
    diagnostic = tmp_path / "strict-eligibility.json"
    with pytest.raises(ValueError, match="1/2"):
        runner.collect_results(tmp_path, cases, from_rice, eligibility_path=diagnostic)
    assert read(diagnostic)["strictly_eligible"] == 1
    metrics, _ = runner.collect_results(tmp_path, cases, from_rice, score_policy="upstream_sealed")
    assert metrics["tool_free.task_success_rate"] == 1
    assert metrics["tool_augmented.task_success_rate"] == float(verdict)
    assert metrics["strict_eligibility_rate"] == .5


def test_prepare_freeze_and_training_provenance(tmp_path):
    from multivac_rsi.task_evaluation import load_task_evaluation, TaskContext
    from multivac_rsi.adapters import AdapterRegistry
    source=tmp_path/'source'; source.mkdir()
    base=checkpoint(tmp_path/'base')
    tts=tmp_path/'tts.json'; tts.write_text('{"ready":true,"base_url":"http://tts.example"}')
    evaluator=load_task_evaluation('mu = package:adapters:MuBenchWeightsEvaluation',{
        'image':'example@sha256:'+'0'*64,'tts_endpoint':str(tts),'asr_base_url':'http://asr.example',
        'visible_development_cases':['case_dev'],
        'text_driver':{'kind':'openai_compatible','base_url':'http://model.example/v1','model':'judge',
                       'api_key_env':'RSI_DRIVER_KEY'},
        'driver_transport':{'kind':'budgeted_proxy','bounds_plugin':'declared-api-limits',
                            'options':{'max_output_tokens':100}}},package_root=PACKAGE)
    cases=[]
    for split in ('dev','validation','test'):
        path=source/(split+'.json'); path.write_text(json.dumps({'case_id':'case_'+split}))
        cases.append({'id':'case_'+split,'scenario':'scenario_'+split,'split':split,'subset':'tool_free',
                      'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    evaluator.catalog={'cases':cases}
    cases.append({**cases[0], 'id':'other_dev','path':'other.json'})
    (source/'other.json').write_bytes((source/'dev.json').read_bytes())
    authorized=[]
    host=SimpleNamespace(run_dir=tmp_path/'run',training_action=lambda:SimpleNamespace(
        authorize_artifact=lambda provenance,path,**kw: authorized.append((provenance,path,kw))))
    private=tmp_path/'private';private.mkdir()
    context=TaskContext(package=None,sources={'upstream':source,'model':base},
        source_pins={'upstream':{'git_commit':module('runner').REVISION}},host=host,private_dir=private)
    fields=evaluator.prepare(context)
    assert fields['candidate_kind']=='weights'
    assert fields['evaluator_runtime']['execution']['lease']['gpu']==1
    assert set(fields['evaluator_runtime']['execution']['assets'])=={'base','runner','overlay','native_tools'}
    from multivac_rsi.evaluation_execution import _identity as execution_identity
    for asset in fields['evaluator_runtime']['execution']['assets'].values():
        assert asset['sha256']==execution_identity(asset['source'])
    evaluator.freeze(context)
    assert sorted(p.name for p in (private/'development/tool_free').iterdir())==['dev.json']
    (private/'development/old.json').write_text('{}')
    with pytest.raises(ValueError, match='outside the configured examples'):
        evaluator.freeze(context)
    evaluator.visible_development_cases=frozenset({'case_validation'})
    with pytest.raises(ValueError, match='configured development track'):
        evaluator.prepare(context)
    held=read(host.run_dir/'control/heldout_fingerprints.json')
    assert {row['split'] for row in held['instances']}=={'validation','test'}
    registry=AdapterRegistry()
    evaluator.bind(context,registry,tmp_path/'workspace')
    adapter=registry.create('evaluation','mu_bench_minicpmo45',target=fields,runtime_context=object())
    adapter.authorize(base,{'execution_context':{'artifact_source':{'job_id':'j'}}})
    assert authorized==[({'job_id':'j'},base,{'require_gpu':True})]
    with pytest.raises(ValueError,match='reference'):
        adapter.authorize(base,{'execution_context':{'purpose':'reference'}})
    evaluator.reference_bound('pristine_model',base)
    adapter.authorize(base,{'execution_context':{'purpose':'reference'}})
    with pytest.raises(ValueError,match='outside command'):
        evaluator.validate_backend(SimpleNamespace(capabilities=lambda:SimpleNamespace(env_out_of_band=False)))


def test_overlay_on_actual_pinned_release(tmp_path, monkeypatch):
    source=os.environ.get('MUBENCH_TEST_SOURCE')
    if not source:
        pytest.skip('set MUBENCH_TEST_SOURCE for pinned upstream transport compatibility test')
    native='adapters/native/minicpm/src/experiments/mu_bench/logical_time/openweight/'
    paths=['runtime/runners/tool_augmented_audio/run_mu_logical_voice.py','services/gateway.py',native+'native.py',native+'session.py']
    revision=module('runner').REVISION
    serving = tmp_path / 'serving'
    serving.mkdir()
    (serving / 'modeling_minicpmo.py').write_bytes(b'base implementation')
    modules = module('runner').apply_upstream_checkpoint_code(source, serving)
    expected = subprocess.check_output(['git','-C',source,'show',
        revision + ':adapters/native/minicpm/checkpoint_code/modeling_minicpmo.py'])
    assert (serving / 'modeling_minicpmo.py').read_bytes() == expected
    assert modules['modeling_minicpmo.py']['base_sha256'] != modules['modeling_minicpmo.py']['serving_sha256']
    for relative in paths:
        data=subprocess.check_output(['git','-C',source,'show',revision+':'+relative])
        path=tmp_path/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    changed=module('overlay').apply(tmp_path)
    assert set(changed)==set(paths)
    for relative in paths:
        text=(tmp_path/relative).read_text(encoding='utf-8')
        compile(text,relative,'exec')
        assert changed[relative]['upstream_sha256'] != changed[relative]['adapted_sha256']
    for key, value in {'MUBENCH_GATEWAY_KEY':'gateway-test', 'TEXT_API_KEY':'text-test',
                       'TEXT_BASE_URL':'http://text.test', 'ASR_BASE_URL':'http://asr.test',
                       'ASR_API_KEY':'asr-test', 'MULTIVAC_EVAL_TEXT_MODEL':'selected-judge'}.items():
        monkeypatch.setenv(key,value)
    gateway=runpy.run_path(str(tmp_path/'services/gateway.py'))
    forwarded=[]
    def receive(request, timeout):
        forwarded.append((request.full_url, request.get_header('Authorization'), json.loads(request.data)))
        response=io.BytesIO(b'{}');response.status=200
        return response
    monkeypatch.setattr(urllib.request,'urlopen',receive)
    text_body={'model':'gpt-6-luna','messages':[{'role':'user','content':'return json'}],
               'response_format':{'type':'json_object'}}
    audio_body={'model':'gpt-audio-1.5','messages':[{'role':'user','content':[{'type':'input_audio'}]}]}
    for payload in (text_body, audio_body):
        body=json.dumps(payload).encode();statuses=[]
        handle=SimpleNamespace(path='/v1/chat/completions', headers={'Content-Length':str(len(body))},
                               auth=lambda:True,rfile=io.BytesIO(body),reply=lambda status,data:statuses.append(status))
        gateway['Handler'].do_POST(handle)
        assert statuses == [200]
    assert forwarded == [('http://text.test/v1/chat/completions','Bearer text-test',{**text_body,'model':'selected-judge'}),
                         ('http://asr.test/v1/chat/completions','Bearer asr-test',audio_body)]
    with pytest.raises(ValueError,match='does not match'):
        module('overlay').apply(tmp_path)


def test_fixed_json_judge_request_is_forwardable_and_bounded():
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.declared_driver_bounds import create
    opts=read(ROOT/'examples/run_configs/mu_bench_minicpmo45_base.json')['task_setup']['options']['evaluation']['options']
    spec=AgentDriverSpec(**{**opts['text_driver'],'base_url':'https://judge.test/v1','model':'selected-judge'})
    bound=create(driver=spec,**opts['driver_transport']['options'])
    body={'model':spec.model,'temperature':0,'messages':[{'role':'user','content':'return json'}],
          'response_format':{'type':'json_object'}}
    prepared=bound.prepare_request('/chat/completions',json.dumps(body).encode())
    assert json.loads(prepared)['max_tokens'] == opts['driver_transport']['options']['max_output_tokens']
    assert bound.bound_request('/chat/completions',prepared) >= json.loads(prepared)['max_tokens']


def test_all_800_hashes_match_git_blobs_not_checkout_conversion():
    source=os.environ.get('MUBENCH_TEST_SOURCE')
    if not source:
        pytest.skip('set MUBENCH_TEST_SOURCE for canonical source fingerprint verification')
    catalog=read(PACKAGE/'eval/catalog.json')
    requests=''.join(catalog['upstream_commit']+':'+row['path']+'\n' for row in catalog['cases']).encode()
    result=subprocess.run(['git','-C',source,'cat-file','--batch'],input=requests,capture_output=True,check=True)
    stream=io.BytesIO(result.stdout)
    for case in catalog['cases']:
        _oid,kind,size=stream.readline().split()
        assert kind==b'blob'
        raw=stream.read(int(size))
        assert stream.read(1)==b'\n'
        assert hashlib.sha256(raw).hexdigest()==case['sha256'],case['id']
    assert stream.read()==b''
