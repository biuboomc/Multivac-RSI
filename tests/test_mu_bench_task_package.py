"""Protocol/contract tests only; no speech/model/API or training results claimed."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/mu_bench_minicpmo45"
PLUGIN_DIR = ROOT / "plugins/multivac-rsi-evals-mubench/src/multivac_rsi_evals_mubench"


def module(name):
    key = "mu_task_test_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, PLUGIN_DIR / (name + ".py"))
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
    # Revised 2026-11-25 on the user's instruction; the per-track sizes are
    # multiples of eight because a scenario's eight variants are one track's.
    for split, expected in (("dev", 96), ("validation", 208), ("unseen", 496)):
        assert sum(c["split"] == split for c in cases) == expected
        assert {c["subset"] for c in cases if c["split"] == split} == {"tool_free", "tool_augmented"}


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


def test_configs_resolve_through_current_platform(tmp_path, monkeypatch):
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.site_profile import bind_values, load_site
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
            evaluator["options"]["base_patch"][0]["agent"]["worker"]["runtime_source_root"] = str(ROOT)
        path.write_text(json.dumps(raw), encoding="utf-8")
    for path, raw in bound.values():
        config = RunConfig.load(path)
        config.check_plugins()


def seeded_workspace(root):
    """The workspace this package's configurations actually build.

    Its three seeds -- ``self/base``, ``methods/starter``, ``development`` --
    and the directory the Agent's own harness profile is staged into, which is
    why ``harness/`` exists in a real run and why a part declared at
    ``harness/tool_protocol.py`` can look plausible and still not be there.
    """
    for rel in ("self/base", "methods/starter", "development/tool_free",
                "development/tool_augmented", "harness/dsh"):
        (root / rel).mkdir(parents=True, exist_ok=True)
        (root / rel / "seeded.txt").write_text("fixture", encoding="utf-8")
    return root


def test_the_round_zero_object_baseline_can_be_taken_from_a_seeded_workspace(tmp_path):
    """The step between "the configuration loads" and "the Agent works".

    Before the first round the Broker versions every declared object, which
    scans each declared part under its bound root with ``missing_ok`` false.
    A part declared at a path the workspace seeds never create therefore does
    not lie dormant: it ends the run at setup. This package declared one at
    ``harness/tool_protocol.py`` -- where a submitted protocol sits inside the
    *artifact*, beside the weights -- and the first launch anyone attempted
    died there 148 seconds in with ``stop_reason=task_setup_error``, before an
    episode ran. Nothing here caught it because every other test either
    resolves the configuration statically or exercises one adapter alone.
    """
    from multivac_rsi.improvement_object import ImprovementObjectError, load_declarations
    raw = read(PACKAGE / "improvement_objects.json")
    declarations = {d.object_id: d for d in load_declarations(raw, declared_by="task")}
    workspace = seeded_workspace(tmp_path / "workspace")
    manifest = declarations["mu-bench-training-method"].scan(workspace)
    assert [p.name for p in manifest.parts] == ["method"]
    # The witness: the same declaration with one part at a path nothing seeds.
    hacked = copy.deepcopy(raw)
    for obj in hacked["objects"]:
        if obj["object_id"] == "mu-bench-training-method":
            obj["parts"].append({"name": "tool_protocol", "role": "harness",
                                 "location": "harness/tool_protocol.py", "mutable": True})
    with pytest.raises(ImprovementObjectError, match="harness/tool_protocol.py"):
        load_declarations(hacked, declared_by="task")[0].scan(workspace)
    # The Host-owned object is rooted at the package, where its parts do exist.
    fixed = declarations["mu-bench-fixed-protocol"].scan(PACKAGE)
    assert sorted(p.name for p in fixed.parts) == [
        "candidate_bridge", "candidate_sidecar", "catalog", "scorer"]


# The frame syntax moved behind the candidate interface on 2026-11-25: the
# package's default implementation of it is what these two tests now read, and
# they read it as the pure function it became. The properties are the author's
# and unchanged -- an incomplete frame waits, a malformed one is an error, a
# bare JSON object is not a call, and nothing oversized is ever executed.
def test_tool_frames_only_execute_complete_model_output():
    parse = module("tool_protocol_default").parse
    rows, state = parse('spoken text [[tool_', None)
    assert rows == []
    rows, state = parse('call]]{"name":"set_timer","arguments":{"caller_id":"U3",', state)
    assert rows == []
    rows, state = parse('"seconds":9}}[[/tool_call]] other speech', state)
    assert rows == [{"type":"tool_call","name":"set_timer",
                     "arguments":{"caller_id":"U3","seconds":9}}]
    assert parse('[[tool_call]]not json[[/tool_call]]', None)[0][0]["type"] == "tool_protocol_error"
    assert parse('[[tool_call]]{"name":"x","arguments":[]}[[/tool_call]]', None)[0][0]["type"] == "tool_protocol_error"
    assert parse('{"name":"x","arguments":{}}', None)[0] == []


def test_oversized_tool_frames_are_not_executed(monkeypatch):
    default = module("tool_protocol_default")
    monkeypatch.setattr(default, "LIMIT", 20)
    rows, state = default.parse('[[tool_call]]' + 'x'*30, None)
    assert rows[0]["reason"] == "frame_size"
    rows, state = default.parse('[[/tool_call]]', state)
    assert rows == []
    rows, _ = default.parse('[[tool_call]]{"name":"x","arguments":{"data":"' + 'x'*40 + '"}}[[/tool_call]]', None)
    assert rows[0]['reason'] == 'frame_size'


def test_native_wrapper_keeps_audio_and_one_session():
    """The transport carries the model's text now; it no longer reads it."""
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
    assert output.events == [{"type": "native_text_delta", "seq": 1,
                              "text": '[[tool_call]]{"name":"read","arguments":{}}[[/tool_call]]'}]
    wrapped.queue_context({"kind":"tool_result","result":{"ok":True}})
    assert base.starts == 1
    assert len(base.contexts) == 2
    with pytest.raises(ValueError, match="public"):
        wrapped.queue_context({"kind":"trusted_routing","hidden_identity":"owner"})


def tool_protocol_environment(monkeypatch, tmp_path, module_path=None):
    """Point the adapter at a staged tool protocol, the way the runner does."""
    adapters = PLUGIN_DIR
    monkeypatch.setenv("MULTIVAC_TOOL_PROTOCOL_MODULE",
                       str(module_path or adapters / "tool_protocol_default.py"))
    monkeypatch.setenv("MULTIVAC_TOOL_PROTOCOL_SIDECAR", str(adapters / "candidate_sidecar.py"))
    monkeypatch.setenv("MULTIVAC_TOOL_PROTOCOL_SANDBOX", str(tmp_path / "sandbox"))
    # A unit test of the transport, not of the isolation: nothing to deny, so
    # the cover is declared not required. tests/test_mu_bench_candidate_harness
    # is where the isolation itself is measured.
    monkeypatch.setenv("MULTIVAC_TOOL_PROTOCOL_DENIED_ROOTS", "[]")
    monkeypatch.setenv("MULTIVAC_TOOL_PROTOCOL_COVER_PROBES", "[]")
    monkeypatch.setenv("MULTIVAC_TOOL_PROTOCOL_REQUIRE_COVER", "0")
    monkeypatch.setenv("MULTIVAC_CANDIDATE_HARNESS_ERRORS", str(tmp_path / "failures.jsonl"))


def test_tool_result_requires_observed_call_and_acknowledgment(monkeypatch, tmp_path):
    """Identity and acknowledgment stayed fixed when the protocol became a candidate.

    The call id is now the fixed side's -- ``native-call-000001``, not one the
    protocol chose -- and everything the author pinned about it still holds: a
    result for an unobserved call is refused, a repeat is idempotent, and a
    result that changes after acknowledgment is refused.
    """
    tool_protocol_environment(monkeypatch, tmp_path)
    frame = '[[tool_call]]{"name":"x","arguments":{"caller_id":"U9"}}[[/tool_call]]'

    class Base:
        def connect(self, prompt, tools, modality):
            assert not prompt and not tools
            self._status={"logical_ms":0}; self.audit_records=[]
            self.sent=[]
            self.client=SimpleNamespace(session_id='one', _post=lambda path, payload: self.sent.append(payload) or {"queued":True})
        def run_tick(self, audio, number):
            # The same snapshot on both ticks: one delta, numbered once.
            self._status={"logical_ms":1000,"events":[{"type":"native_text_delta","seq":1,"text":frame}]}
            return SimpleNamespace(tool_calls=[])
    adapter = module("native_tools").adapter_class(Base)()
    adapter.connect('public contract', [SimpleNamespace(openai_schema={"name":"x"})])
    try:
        contract = adapter.sent[0]["payload"]
        assert contract["kind"] == 'tool_contract'
        assert contract["instructions"].startswith('public contract\n')
        with pytest.raises(ValueError, match='observed'):
            adapter.send_tool_result('unknown', '{}')
        call=adapter.run_tick(b'audio',0).tool_calls[0]
        assert call.id == 'native-call-000001'
        assert call.arguments == {"caller_id":"U9"}
        adapter.send_tool_result(call.id,'{"ok":true}')
        adapter.send_tool_result(call.id,'{"ok":true}')
        assert len(adapter.sent) == 2
        assert adapter.sent[1]["payload"]["result"] == '{"ok":true}'
        with pytest.raises(ValueError, match='changed'):
            adapter.send_tool_result(call.id,'{"ok":false}')
        assert adapter.run_tick(b'audio',1).tool_calls == []
    finally:
        adapter.protocol.close()


def test_a_broken_candidate_protocol_is_written_where_the_scorer_reads(monkeypatch, tmp_path):
    """A candidate failure must cost its case a score, so it is recorded by case."""
    source = tmp_path / "raises.py"
    source.write_text('def instructions(system_prompt, tools):\n    raise ValueError("no")\n'
                      'def parse(delta_text, state):\n    return [], None\n'
                      'def format_result(call_id, result, is_error):\n    return {"result": result}\n',
                      encoding="utf-8")
    tool_protocol_environment(monkeypatch, tmp_path, source)
    native = module("native_tools")
    native.bind_case("airline_01__g-large")

    class Base:
        def connect(self, prompt, tools, modality):
            self._status={"logical_ms":0}; self.audit_records=[]; self.sent=[]
            self.client=SimpleNamespace(session_id='two', _post=lambda path, payload: {"queued":True})
    adapter = native.adapter_class(Base)()
    with pytest.raises(native.CandidateProtocolError):
        adapter.connect('public contract', [])
    rows = [json.loads(line) for line in
            (tmp_path / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["case_id"] for row in rows] == ["airline_01__g-large"]
    assert "ValueError" in rows[0]["reason"]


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


def test_missing_episode_does_not_reduce_denominator(tmp_path):
    cases=[{'id':'a','subset':'tool_free'},{'id':'missing','subset':'tool_augmented'}]
    episode(tmp_path,cases[0],True)
    with pytest.raises(FileNotFoundError):
        module('runner').collect_results(tmp_path,cases,from_rice)


def test_sealed_infrastructure_failure_is_not_a_model_score(tmp_path):
    runner=module('runner'); cases=[{'id':'bad','subset':'tool_free'}]
    path=episode(tmp_path,cases[0],False)
    score=read(path/'score.json');score['eligible_for_model_score_denominator']=False
    runner.write(path/'score.json',score)
    seal=read(path/'release_receipt.json');seal['score_sha256']=runner.sha(path/'score.json')
    runner.write(path/'release_receipt.json',seal)
    with pytest.raises(ValueError,match='denominator'):
        runner.collect_results(tmp_path,cases,from_rice)


def _prepared(tmp_path):
    """The package's own ``prepare()``, with the directory base it really has.

    Shared so that a test about the asset pins runs the same call the run
    makes, rather than a miniature of it.
    """
    from multivac_rsi.task_evaluation import load_task_evaluation, TaskContext
    source=tmp_path/'source'; source.mkdir()
    base=checkpoint(tmp_path/'base')
    tts=tmp_path/'tts.json'; tts.write_text('{"ready":true,"base_url":"http://tts.example"}')
    evaluator=load_task_evaluation('mubench-duplex',{
        'image':'example@sha256:'+'0'*64,'tts_endpoint':str(tts),'asr_base_url':'http://asr.example',
        'text_driver':{'kind':'openai_compatible','base_url':'http://model.example/v1','model':'judge',
                       'api_key_env':'RSI_DRIVER_KEY'},
        'driver_transport':{'kind':'budgeted_proxy','bounds_plugin':'declared-api-limits',
                            'options':{'max_output_tokens':100}}})
    cases=[]
    for split in ('dev','validation','unseen'):
        path=source/(split+'.json'); path.write_text(json.dumps({'case_id':'case_'+split}))
        cases.append({'id':'case_'+split,'scenario':'scenario_'+split,'split':split,'subset':'tool_free',
                      'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    evaluator.catalog={'cases':cases}
    authorized=[]
    host=SimpleNamespace(run_dir=tmp_path/'run',training_action=lambda:SimpleNamespace(
        authorize_artifact=lambda provenance,path,**kw: authorized.append((provenance,path,kw))))
    private=tmp_path/'private';private.mkdir()
    # Built the way ``prepare_package`` builds it: the host is on the package
    # and not yet on the context, because the controller assigns
    # ``self.context.host`` only after this call. The test used to pass the host
    # on the context and the package as None, which is a shape no run has, and
    # that is how a crash in ``prepare`` reached a real launch.
    context=TaskContext(package=SimpleNamespace(host=host),sources={'upstream':source,'model':base},
        source_pins={'upstream':{'git_commit':module('runner').REVISION}},private_dir=private)
    fields=evaluator.prepare(context)
    # And now the host, as the controller sets it before everything that follows.
    context.host=host
    return SimpleNamespace(evaluator=evaluator,context=context,fields=fields,base=base,
                           private=private,host=host,authorized=authorized)


def test_prepare_freeze_and_training_provenance(tmp_path):
    from multivac_rsi.adapters import AdapterRegistry
    p=_prepared(tmp_path)
    evaluator,context,fields,base,private,host,authorized=(
        p.evaluator,p.context,p.fields,p.base,p.private,p.host,p.authorized)
    assert fields['candidate_kind']=='weights'
    assert fields['evaluator_runtime']['execution']['lease']['gpu']==1
    assert set(fields['evaluator_runtime']['execution']['assets'])=={
        'base','runner','overlay','native_tools','sage_duplex',
        'candidate_bridge','candidate_sidecar','tool_protocol_default'}
    evaluator.freeze(context)
    assert sorted(p.name for p in (private/'development/tool_free').iterdir())==['dev.json']
    held=read(host.run_dir/'control/heldout_fingerprints.json')
    assert {row['split'] for row in held['instances']}=={'validation','unseen'}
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




def test_every_fixed_asset_pin_is_the_digest_the_platform_reverifies(tmp_path):
    """The pin and the check have to be one digest. They were two.

    ``EvaluationExecution.score`` recomputes every fixed asset with its own
    ``_identity`` and refuses the evaluation, non-retryably, when a pin
    differs. That digest is not ``artifacts.path_identity``: the two agree on
    a single file and disagree on a directory, so ``base`` -- a model
    directory -- was pinned with one and read with the other. All three
    reference evaluations of the timing pilot mupilot-20261126b failed with
    "fixed execution asset identity differs", and nothing in this package
    could see it, because the package pinned and compared with the same
    function. This test compares against the verifier instead.
    """
    from multivac_rsi.evaluation_execution import _identity
    assets=_prepared(tmp_path).fields['evaluator_runtime']['execution']['assets']
    assert {name for name,asset in assets.items() if Path(asset['source']).is_dir()}=={'base'}
    differs={name:asset['source'] for name,asset in assets.items()
             if _identity(asset['source'])!=asset['sha256']}
    assert differs=={}, differs


def test_the_two_tree_digests_agree_on_a_file_and_differ_on_a_directory(tmp_path):
    """Why the pin above has to come from the verifier, recorded as a fact.

    If this ever goes red because the platform unified the two digests, the
    indirection this package keeps for asset pins is no longer needed and
    should go with it.
    """
    from multivac_rsi.artifacts import path_identity
    from multivac_rsi.evaluation_execution import _identity
    tree=tmp_path/'tree'; (tree/'sub').mkdir(parents=True)
    (tree/'a.txt').write_text('alpha',encoding='utf-8')
    (tree/'sub'/'b.bin').write_bytes(b'\x00beta')
    assert path_identity(tree/'a.txt')['sha256']==_identity(tree/'a.txt')
    assert path_identity(tree)['sha256']!=_identity(tree)


def test_overlay_on_actual_pinned_release(tmp_path):
    source=os.environ.get('MUBENCH_TEST_SOURCE')
    if not source:
        pytest.skip('set MUBENCH_TEST_SOURCE for pinned upstream transport compatibility test')
    native='adapters/native/minicpm/src/experiments/mu_bench/logical_time/openweight/'
    paths=['runtime/runners/tool_augmented_audio/run_mu_logical_voice.py','services/gateway.py',native+'native.py',native+'session.py']
    revision=module('runner').REVISION
    for relative in paths:
        data=subprocess.check_output(['git','-C',source,'show',revision+':'+relative])
        path=tmp_path/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    changed=module('overlay').apply(tmp_path)
    assert set(changed)==set(paths) | {'multivac_sage_duplex.py'}
    for relative in paths:
        text=(tmp_path/relative).read_text(encoding='utf-8')
        compile(text,relative,'exec')
        assert changed[relative]['upstream_sha256'] != changed[relative]['adapted_sha256']
    with pytest.raises(ValueError,match='does not match'):
        module('overlay').apply(tmp_path)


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


def test_every_mu_bench_eval_driver_transport_admits_response_format():
    from multivac_rsi.declared_driver_bounds import create as create_bound
    from multivac_rsi.agent_driver import AgentDriverSpec

    configs = sorted((ROOT / "examples/run_configs").glob("*mu*bench*.json"))
    assert configs
    checked = []
    for path in configs:
        data = read(path)
        ev = data.get("task_setup", {}).get("options", {}).get("evaluation", {})
        ev_opts = ev.get("options", {})
        if "driver_transport" not in ev_opts:
            # Layer configs must inherit from a base_config that defines it.
            assert ev.get("plugin") == "layer" and "base_config" in ev_opts, path.name
            continue
        transport = ev_opts["driver_transport"]
        options = transport["options"]
        assert options.get("max_output_tokens") == 65536, path.name
        assert options.get("fill_output_tokens") == 65536, path.name
        assert options.get("accept_output_alias") is True, path.name
        assert options.get("admit_response_format") is True, path.name
        td = ev_opts["text_driver"]
        driver = AgentDriverSpec(
            kind=td["kind"],
            base_url="http://127.0.0.1:9999/v1",
            model=td["model"],
            api_key_env=td["api_key_env"],
            api_protocol=td["api_protocol"],
            output_limit_parameter=td["output_limit_parameter"],
        )
        bound = create_bound(driver=driver, **options)
        payload = json.dumps({
            "model": td["model"],
            "messages": [{"role": "user", "content": "grade this"}],
            "max_tokens": 128,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        assert bound.bound_request("/chat/completions", payload) > len(payload), path.name

        # Upstream mu-Bench grader payload omitting max_tokens gets fill_output_tokens=65536.
        no_limit_payload = json.dumps({
            "model": td["model"],
            "messages": [{"role": "user", "content": "grade this"}],
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        prepared_no_limit = bound.prepare_request("/chat/completions", no_limit_payload)
        assert json.loads(prepared_no_limit)["max_tokens"] == 65536, path.name
        assert bound.bound_request("/chat/completions", prepared_no_limit) >= 65536, path.name

        # Alias payload using max_completion_tokens is accepted and renamed to max_tokens.
        alias_payload = json.dumps({
            "model": td["model"],
            "messages": [{"role": "user", "content": "grade this"}],
            "max_completion_tokens": 256,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        prepared_alias = bound.prepare_request("/chat/completions", alias_payload)
        assert json.loads(prepared_alias).get("max_tokens") == 256, path.name
        assert bound.bound_request("/chat/completions", prepared_alias) > len(alias_payload), path.name
        checked.append(path.name)
    assert set(checked) == {
        "mu_bench_minicpmo45_base.json",
        "mu_bench_minicpmo45_weights_accept.json",
        "smoke_mu_bench_minicpmo45_timing_pilot.json",
    }


def _setup_baseline_run_fixture(tmp_path, monkeypatch, *, base_config, save_pretrained_hook=None):
    """Create a sealed base checkpoint and mocked torch/transformers/peft modules for baseline/run.py."""
    import types

    model_dir = tmp_path / "sealed_base"
    (model_dir / "assets").mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps(base_config), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"base-weights")
    (model_dir / "configuration_minicpmo.py").write_text("# base config code\n", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"tok": True}), encoding="utf-8")
    (model_dir / "assets" / "ref.wav").write_bytes(b"RIFFdata")
    readonly_files = [
        model_dir / "configuration_minicpmo.py",
        model_dir / "tokenizer_config.json",
        model_dir / "assets" / "ref.wav",
    ]
    for p in readonly_files:
        p.chmod(0o444)

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "data.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}) + "\n",
        encoding="utf-8",
    )
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"steps": 1, "rank": 4, "learning_rate": 1e-4, "max_length": 64, "seed": 7}), encoding="utf-8")
    output_dir = tmp_path / "trained_out"

    class FakeTensor:
        def __init__(self, data):
            self.data = data
        def clone(self):
            return FakeTensor(list(self.data))
        def __setitem__(self, idx, val):
            pass
        def item(self):
            return 0.25

    class FakeLoss:
        def detach(self):
            return FakeTensor([0.25])
        def backward(self):
            pass

    class FakeLLM:
        def parameters(self):
            return [SimpleNamespace(requires_grad=True)]
        def cuda(self):
            return self
        def train(self):
            return self
        def __call__(self, input_ids=None, labels=None):
            return SimpleNamespace(loss=FakeLoss())
        def merge_and_unload(self):
            return self
        def cpu(self):
            return self

    class FakeModel:
        def __init__(self):
            self.llm = FakeLLM()
        def parameters(self):
            return [SimpleNamespace(requires_grad_=lambda v: None)]
        def save_pretrained(self, out, safe_serialization=True):
            target = Path(out) / "configuration_minicpmo.py"
            target.write_text("# saved by save_pretrained\n", encoding="utf-8")
            target.chmod(0o444)
            (Path(out) / "model.safetensors").write_bytes(b"merged-weights")
            if save_pretrained_hook is not None:
                save_pretrained_hook(Path(out))

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, enable_thinking=False):
            return [1, 2, 3, 4] if len(messages) == 1 else [1, 2, 3, 4, 5, 6]

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True)
    fake_torch.manual_seed = lambda seed: None
    fake_torch.tensor = lambda data, device=None: FakeTensor(data)
    fake_torch.isfinite = lambda loss: True
    fake_torch.optim = SimpleNamespace(AdamW=lambda params, lr=1e-4: SimpleNamespace(
        step=lambda: None, zero_grad=lambda set_to_none=True: None
    ))

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModel = SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())
    fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTokenizer())

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kw: kw
    fake_peft.get_peft_model = lambda llm, cfg: llm

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setenv("RSI_TRAINING_BUNDLE", str(bundle))
    monkeypatch.setattr(sys, "argv", [
        str(PACKAGE / "baseline/run.py"),
        "--model", str(model_dir),
        "--recipe", str(recipe),
        "--output", str(output_dir),
    ])

    spec = importlib.util.spec_from_file_location("mu_bench_baseline_run_test", PACKAGE / "baseline/run.py")
    mod = importlib.util.module_from_spec(spec)
    return mod, spec, model_dir, output_dir, readonly_files


def test_baseline_run_skips_readonly_files_already_written_by_save_pretrained(tmp_path, monkeypatch):
    mod, spec, _model_dir, output_dir, readonly_files = _setup_baseline_run_fixture(
        tmp_path, monkeypatch, base_config={"arch": "minicpmo"}
    )
    try:
        spec.loader.exec_module(mod)
        mod.main()
        assert (output_dir / "configuration_minicpmo.py").read_text(encoding="utf-8") == "# saved by save_pretrained\n"
        assert (output_dir / "tokenizer_config.json").read_text(encoding="utf-8") == json.dumps({"tok": True})
        assert (output_dir / "assets" / "ref.wav").read_bytes() == b"RIFFdata"
        assert (output_dir / "model.safetensors").read_bytes() == b"merged-weights"
        assert (output_dir / "training_receipt.json").is_file()
    finally:
        for p in list(readonly_files) + [output_dir / "configuration_minicpmo.py"]:
            if p.exists():
                p.chmod(0o644)


def test_baseline_run_preserves_base_config_json_for_hydrate_checkpoint(tmp_path, monkeypatch):
    runner = module("runner")
    base_config = {
        "model_type": "minicpmo",
        "tts_config": {"attn_implementation": "flash_attention_2"},
    }

    def write_mutated_readonly_config(out):
        cfg_out = out / "config.json"
        cfg_out.write_text(
            json.dumps({
                "model_type": "minicpmo",
                "tts_config": {"attn_implementation": "eager"},
            }),
            encoding="utf-8",
        )
        cfg_out.chmod(0o444)

    mod, spec, model_dir, output_dir, readonly_files = _setup_baseline_run_fixture(
        tmp_path,
        monkeypatch,
        base_config=base_config,
        save_pretrained_hook=write_mutated_readonly_config,
    )
    hydrated_dir = tmp_path / "hydrated"
    try:
        spec.loader.exec_module(mod)
        mod.main()
        assert (output_dir / "config.json").read_bytes() == (model_dir / "config.json").read_bytes()
        assert runner.hydrate_checkpoint(model_dir, output_dir, hydrated_dir) == hydrated_dir
        assert (output_dir / "configuration_minicpmo.py").read_text(encoding="utf-8") == "# saved by save_pretrained\n"
        assert (hydrated_dir / "model.safetensors").read_bytes() == b"merged-weights"
        assert (hydrated_dir / "config.json").read_bytes() == (model_dir / "config.json").read_bytes()
    finally:
        for p in list(readonly_files) + [
            output_dir / "configuration_minicpmo.py",
            output_dir / "config.json",
        ]:
            if p.exists():
                p.chmod(0o644)


# -------------------------------------- Sage-Interaction native duplex baseline
def _make_sage_harness_fixture(
    *,
    has_delegate=True,
    action="speak",
    delegate_tokens=None,
    current_turn_ended=True,
    force_listen_count=0,
    audio_waveform=None,
):
    import numpy as np

    vocab = {
        "<unk>": 0,
        "<unit>": 10,
        "</unit>": 11,
        "<|audio_start|>": 12,
        "<|audio_end|>": 13,
        "<|listen|>": 14,
        "<|speak|>": 15,
        "<|chunk_eos|>": 16,
        "<|turn_eos|>": 17,
        "<|tts_bos|>": 18,
        "<|im_end|>": 19,
    }
    if has_delegate:
        vocab["<|delegate|>"] = 151748

    class FakeTensor:
        def __init__(self, data):
            self._arr = np.array(data, dtype=np.float32)

        @property
        def shape(self):
            return self._arr.shape

        def clone(self):
            return FakeTensor(self._arr.copy())

        def reshape(self, *shape):
            return FakeTensor(self._arr.reshape(*shape))

        def __getitem__(self, idx):
            val = self._arr[idx]
            if isinstance(val, np.ndarray):
                return FakeTensor(val)
            return SimpleNamespace(item=lambda v=val: float(v))

        def __setitem__(self, idx, value):
            self._arr[idx] = value

        def item(self):
            return float(self._arr.reshape(-1)[0])

        def max(self):
            return float(np.max(self._arr))

    class FakeTokenId:
        def __init__(self, value):
            self._value = int(value)

        def item(self):
            return self._value

    id_to_piece = {}
    extra_id = 100
    for tok in (delegate_tokens or []):
        if tok not in vocab:
            vocab[tok] = extra_id
            id_to_piece[extra_id] = tok
            extra_id += 1
    for k, v in vocab.items():
        id_to_piece[v] = k

    class FakeTokenizer:
        unk_token_id = 0

        def get_vocab(self):
            return dict(vocab)

        def convert_tokens_to_ids(self, tok):
            return vocab.get(tok, self.unk_token_id)

        def encode(self, text, add_special_tokens=False):
            return [200 + (ord(c) % 50) for c in text]

        def decode(self, ids, skip_special_tokens=False):
            specials = {0, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 151748}
            out = []
            for tid in ids:
                if skip_special_tokens and tid in specials:
                    continue
                out.append(id_to_piece.get(tid, f"<{tid}>"))
            return "".join(out)

    class FakeDecoder:
        def __init__(self):
            self.feeds = []
            self.unit_ends = []
            self._idx = 0

        def embed_token(self, token_id):
            return ("tok", int(token_id))

        def embed_tokens(self, ids):
            return ("toks", [int(i) for i in ids])

        def feed(self, embeddings, return_logits=False):
            self.feeds.append((embeddings, return_logits))
            if return_logits:
                return FakeTensor([[0.0] * 300]), FakeTensor([[[0.0]]])
            return None

        def decode(self, **kwargs):
            if self._idx == 0:
                self._idx += 1
                return FakeTokenId(vocab[f"<|{action}|>"])
            if action == "delegate" and delegate_tokens:
                tok_pos = self._idx - 1
                if tok_pos < len(delegate_tokens):
                    self._idx += 1
                    return FakeTokenId(vocab[delegate_tokens[tok_pos]])
            return FakeTokenId(vocab["<|chunk_eos|>"])

        def register_unit_end(self, **kwargs):
            self.unit_ends.append(kwargs)

    class FakeTTS:
        def __init__(self):
            self.calls = 0
            self.audio_tokenizer = SimpleNamespace(cache="c", stream_cache="s", hift_cache_dict={"k": 1})

        def generate_chunk(self, *args, **kwargs):
            self.calls += 1
            return "tts_tokens", kwargs

    class FakeModel:
        def __init__(self):
            self.audio_past_key_values = "stale_kv"
            self.tts = FakeTTS()

    class FakeDuplex:
        def __init__(self):
            self.tokenizer = FakeTokenizer()
            self.decoder = FakeDecoder()
            self.model = FakeModel()
            self.unit_token_id = vocab["<unit>"]
            self.speak_token_id = vocab["<|speak|>"]
            self.listen_token_id = vocab["<|listen|>"]
            self.chunk_eos_token_id = vocab["<|chunk_eos|>"]
            self.turn_eos_token_id = vocab["<|turn_eos|>"]
            self.tts_bos_token_id = vocab["<|tts_bos|>"]
            self.current_turn_ended = current_turn_ended
            self.current_mode = "AUDIO"
            self.force_listen_count = force_listen_count
            self._streaming_generate_count = 0
            self.total_ids = []
            self.total_hidden = []
            self.prefill_calls = []
            self.prepare_calls = []
            self.generate_calls = []
            self.stopped = 0
            self.token2wav_resets = 0
            self.pending_logits = None
            self._current_unit_prefill_tokens = []

        def is_session_stop_set(self):
            return False

        def is_break_set(self):
            return False

        def _reset_token2wav_for_new_turn(self):
            self.token2wav_resets += 1

        def prepare(self, **kwargs):
            self.prepare_calls.append(kwargs)
            self.model.audio_past_key_values = "prepare_dirty"

        def streaming_prefill(self, audio_waveform=None, text_list=None, **kwargs):
            self.prefill_calls.append({"audio_waveform": audio_waveform, "text_list": text_list, **kwargs})
            if audio_waveform is not None:
                self.decoder.feed(("unit_tok", self.unit_token_id))
                self.decoder.feed(("audio_emb", len(audio_waveform)), return_logits=True)
                self._current_unit_prefill_tokens = [self.unit_token_id, "audio_emb"]
                row = [0.0] * (151750 if has_delegate else 30)
                row[vocab["<|listen|>"]] = 1.0
                row[vocab["<|speak|>"]] = 2.0
                if has_delegate:
                    row[vocab["<|delegate|>"]] = 5.0 if action == "delegate" else 0.5
                self.pending_logits = FakeTensor([row])
            return {"success": True}

        def streaming_generate(self, **kwargs):
            self.generate_calls.append({"pending_logits": self.pending_logits, **kwargs})
            self.model.tts.generate_chunk(max_new_token=20)
            wf = np.array([0.25, -0.25], dtype=np.float32) if audio_waveform is None else audio_waveform
            return {"is_listen": action == "listen", "text": "hello", "audio_waveform": wf, "end_of_turn": True}

        def set_session_stop(self):
            self.stopped += 1

    class FakeTorch:
        class _Ctx:
            def __enter__(self): return None
            def __exit__(self, *a): return False
        def inference_mode(self): return self._Ctx()
        def manual_seed(self, seed): pass
        class cuda:
            @staticmethod
            def is_available(): return False
            @staticmethod
            def manual_seed_all(seed): pass

    duplex = FakeDuplex()
    owner = SimpleNamespace(duplex=duplex, model=duplex.model, torch=FakeTorch(),
                            ref_audio=np.array([0.1, 0.2], dtype=np.float32),
                            prompt_wav_path="/tmp/ref.wav")
    backend = SimpleNamespace(owner=owner, input_sample_rate=16000, output_sample_rate=24000,
                              native_quantum_ms=1000, start=lambda **kw: None,
                              queue_context=lambda p: None, step=lambda pcm: None, finish=lambda: None)
    return backend, owner, duplex


def test_sage_duplex_autodetect_vs_vanilla():
    sage = module("sage_duplex")
    sage_backend, _, sage_duplex = _make_sage_harness_fixture(has_delegate=True)
    vanilla_backend, _, vanilla_duplex = _make_sage_harness_fixture(has_delegate=False)
    assert sage.is_sage_duplex(sage_duplex) is True
    assert sage.is_sage_duplex(vanilla_duplex) is False
    assert sage.maybe_wrap_sage_backend(vanilla_backend, allow_delegate=True) is vanilla_backend
    wrapped = sage.maybe_wrap_sage_backend(sage_backend, allow_delegate=True)
    assert isinstance(wrapped, sage.SageDuplexBackend)
    assert wrapped.input_sample_rate == 16000


def test_sage_align_voice_prefill_and_idempotent_speech_completion():
    import numpy as np

    sage = module("sage_duplex")
    _, _, duplex = _make_sage_harness_fixture(has_delegate=True)
    sage.configure_speech_completion(duplex, 128)
    first_fn = duplex.model.tts.generate_chunk
    sage.configure_speech_completion(duplex, 128)
    assert duplex.model.tts.generate_chunk is first_fn

    orig_prefill, orig_feed = sage.align_voice_prefill(duplex, duplex.tokenizer, add_timestamps=False)
    assert callable(orig_prefill) and callable(orig_feed)
    res = duplex.streaming_prefill(audio_waveform=np.zeros(160, dtype=np.float32))
    assert res["success"] is True
    assert duplex._current_unit_prefill_tokens == [10, 12, "audio_emb", 13]
    fed_tokens = [f[0] for f in duplex.decoder.feeds]
    assert fed_tokens == [("unit_tok", 10), ("tok", 12), ("audio_emb", 160), ("tok", 13)]
    assert duplex.decoder.feeds[-1][1] is True

    duplex.current_turn_ended = False
    sage.reset_speech_turn(duplex, close_language_turn=True)
    assert duplex.current_turn_ended is True
    assert duplex.token2wav_resets == 1
    assert len(duplex.decoder.unit_ends) == 1


def test_sage_tool_free_uses_frontend_prompt_and_masks_delegate():
    import numpy as np

    sage = module("sage_duplex")
    backend, _, duplex = _make_sage_harness_fixture(has_delegate=True, action="speak")
    wrapped = sage.maybe_wrap_sage_backend(backend, allow_delegate=False)
    wrapped.start(seed=7, max_media_ms=5000)
    assert duplex.prepare_calls[0]["prefix_system_prompt"] == sage.FRONTEND_PROMPT
    assert duplex.model.audio_past_key_values is None
    assert duplex.model.tts.audio_tokenizer.cache is None

    pcm = np.zeros(160, dtype=np.int16).tobytes()
    out = wrapped.step(pcm)
    assert len(duplex.generate_calls) == 1
    masked_logits = duplex.generate_calls[0]["pending_logits"]
    assert masked_logits[0, 151748].item() == float("-inf")
    assert out.pcm16 != b""
    assert any(ev.get("sage_native_harness") is True and ev.get("action") == "speak" for ev in out.events)
    wrapped.finish()
    assert duplex.stopped == 1


def test_sage_tool_augmented_contract_silent_delegate_and_tool_result():
    import numpy as np

    sage = module("sage_duplex")
    tokens = ["{", '"name":', '"set_timer",', '"arguments":', '{"note":"hi } there",', '"seconds":5}', "}"]
    backend, owner, duplex = _make_sage_harness_fixture(has_delegate=True, action="delegate", delegate_tokens=tokens)
    wrapped = sage.maybe_wrap_sage_backend(backend, allow_delegate=True)
    tools_wrapped = module("native_tools").ToolNative(wrapped)
    tools_wrapped.start(seed=11, max_media_ms=5000)
    assert len(duplex.prepare_calls) == 1

    tools_wrapped.queue_context({"kind": "tool_contract", "protocol": "minicpmo-native-text-tool-v1",
                                 "instructions": "CUSTOM_CONTRACT", "tools": []})
    pcm = np.zeros(160, dtype=np.int16).tobytes()
    out0 = tools_wrapped.step(pcm)
    assert len(duplex.prepare_calls) == 2
    assert duplex.prepare_calls[1]["prefix_system_prompt"] == "CUSTOM_CONTRACT"
    assert duplex.prepare_calls[1]["ref_audio"] is owner.ref_audio
    assert duplex.model.tts.calls == 0
    assert out0.pcm16 == b""
    assert out0.diagnostic_text == '<|delegate|>{"name":"set_timer","arguments":{"note":"hi } there","seconds":5}}'
    assert any(ev.get("type") == "native_text_delta" for ev in out0.events)
    assert any(ev.get("action") == "delegate" and ev.get("sage_native_harness") is True for ev in out0.events)
    assert duplex.current_turn_ended is True

    tools_wrapped.queue_context({"kind": "tool_contract", "instructions": "MID_CONTRACT"})
    tools_wrapped.queue_context({"kind": "tool_result", "call_id": "native-call-000001", "type": "delegate_result", "status": "ok", "result": {"ok": True}})
    tools_wrapped.step(pcm)
    assert len(duplex.prepare_calls) == 2
    assert any(c.get("text_list") == ["MID_CONTRACT"] for c in duplex.prefill_calls)
    batch_feeds = [f[0] for f in duplex.decoder.feeds if isinstance(f[0], tuple) and f[0][0] == "toks"]
    assert len(batch_feeds) == 1


def test_sage_tool_protocol_default_delegate_and_sidecar(monkeypatch, tmp_path):
    default = module("tool_protocol_default")
    assert default.DELEGATE == "<|delegate|>"
    instr = default.instructions("public prompt", [{"type": "function", "function": {"name": "set_timer", "parameters": {"properties": {"seconds": {"type": "integer"}}}}}])
    assert instr.startswith("public prompt\n")
    assert "set_timer" in instr and "<|delegate|>" in instr

    ev, st = default.parse('prefix <|delegate|>{"name":"send",', None)
    assert ev == []
    ev, st = default.parse(r'"arguments":{"msg":"a } \"b\"", "meta":{"k":1}}}', st)
    assert ev == [{"type": "tool_call", "name": "send", "arguments": {"msg": 'a } "b"', "meta": {"k": 1}}}]

    mixed = '<|delegate|>{"name":"a","arguments":{}} mid [[tool_call]]{"name":"b","arguments":{"x":1}}[[/tool_call]]'
    ev, _ = default.parse(mixed, None)
    assert [e["name"] for e in ev] == ["a", "b"]

    assert default.parse('<|delegate|>{"query":"weather"}', None)[0][0]["reason"] == "invalid_json_call"
    assert default.parse("<|delegate|>not json", None)[0][0]["reason"] == "invalid_json_call"

    orig_limit = default.LIMIT
    monkeypatch.setattr(default, "LIMIT", 20)
    ev, _ = default.parse('<|delegate|>{"name":"x","arguments":{"data":"' + "x" * 30, None)
    assert ev[0]["reason"] == "frame_size"
    monkeypatch.setattr(default, "LIMIT", orig_limit)

    assert default.format_result("c1", {"ok": True}, False) == {"type": "delegate_result", "status": "ok", "result": {"ok": True}}
    assert default.format_result("c2", {"err": "x"}, True) == {"type": "delegate_result", "status": "error", "result": {"err": "x"}}

    bridge = module("candidate_bridge")
    adapters = PLUGIN_DIR
    denied = tmp_path / "denied"
    denied.mkdir()
    handle = bridge.load(adapters / "tool_protocol_default.py", sandbox=tmp_path / "sb",
                         sidecar=adapters / "candidate_sidecar.py", denied_roots=[denied],
                         cover=False, require_cover=False)
    try:
        parsed, _ = handle.parse('<|delegate|>{"name":"book","arguments":{"n":2}}', None)
        assert parsed == [{"type": "native_tool_call", "id": "native-call-000001", "name": "book", "arguments": {"n": 2}}]
        assert handle.format_result("native-call-000001", {"ok": True}, False) == {
            "type": "delegate_result", "status": "ok", "result": {"ok": True}}
    finally:
        handle.close()


def test_overlay_records_sage_duplex_and_baseline_data_validates(tmp_path):
    native = "adapters/native/minicpm/src/experiments/mu_bench/logical_time/openweight/"
    for rel, content in [
        ("runtime/runners/tool_augmented_audio/run_mu_logical_voice.py",
         'openweight = getattr(args, "openweight_endpoint", None) is not None\n'
         'verify_transport(case, openweight=openweight)\n'
         'if not openweight:\n        from experiments.tau_multiuser_voice.spoken_protocol import with_spoken_session_rules\n'
         'separate_session_protocol=not openweight,\n'
         'if not openweight:\n        from experiments.tau_multiuser_voice.spoken_protocol import receipt\n'
         'if openweight and tool_names:\n'
         'if tool_names and not openweight:\n'
         'tools = create_tools(environment, tool_names) if not openweight else []\n'
         'build_system_prompt(case, environment, enrollment, tool_names) if not openweight else ""\n'
         '"policy": "native_official_defaults_only" if openweight else "closed_source_attribution_alias_revision_v4_20261114",\n'
         '"custom_system_prompt_sent": not openweight,\n'
         'from experiments.mu_bench.logical_time.openweight_bridge import OpenweightLogicalAdapter\n        adapter =\n'
         'if not openweight:\n        enforce_hybrid_rule_assertions(case, trace)\n'
         'if openweight:\n        # Keep the previous openweight eligibility policy\n'
         '"task_contract_supported": True, "attribution_supported": not openweight,\n'
         'if openweight:\n        for key in ("speaker_attribution_accuracy",\n'),
        ("services/gateway.py", "x = KEY if kind=='asr' else TEXT_KEY\n"),
        (native + "session.py", "kinds = ['trusted_routing','structured_user_input','ablation_protocol']\n"),
        (native + "native.py", "def build_native_backend(config):\n    return object()\n"),
    ]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    changes = module("overlay").apply(tmp_path)
    assert "multivac_sage_duplex.py" in changes
    staged = tmp_path / "multivac_sage_duplex.py"
    assert staged.is_file()
    assert changes["multivac_sage_duplex.py"]["adapted_sha256"] == hashlib.sha256(staged.read_bytes()).hexdigest()
    manifest = json.loads((tmp_path / "multivac_transport_overlay.json").read_text(encoding="utf-8"))
    assert "multivac_sage_duplex.py" in manifest
    assert "maybe_wrap_sage_backend" in (tmp_path / (native + "native.py")).read_text(encoding="utf-8")

    spec = importlib.util.spec_from_file_location("mu_baseline_run_load", PACKAGE / "baseline/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.load_data(PACKAGE / "baseline/data.jsonl")
    assert len(rows) == 2
    assert any("<|delegate|>" in row["messages"][-1]["content"] for row in rows)


def test_overlay_bind_case_uses_case_id_on_non_subscriptable_case(tmp_path, monkeypatch):
    native = "adapters/native/minicpm/src/experiments/mu_bench/logical_time/openweight/"
    episode_src = (
        'def run_case(args, case_id, bridge, values):\n'
        '    openweight = getattr(args, "openweight_endpoint", None) is not None\n'
        '    verify_transport(case, openweight=openweight)\n'
        '    if not openweight:\n'
        '        from experiments.tau_multiuser_voice.spoken_protocol import with_spoken_session_rules\n'
        '    separate_session_protocol=not openweight,\n'
        '    if not openweight:\n'
        '        from experiments.tau_multiuser_voice.spoken_protocol import receipt\n'
        '    if openweight and tool_names:\n'
        '        pass\n'
        '    if tool_names and not openweight:\n'
        '        pass\n'
        '    tools = create_tools(environment, tool_names) if not openweight else []\n'
        '    _prompt = build_system_prompt(case, environment, enrollment, tool_names) if not openweight else ""\n'
        '    _cfg = {"policy": "native_official_defaults_only" if openweight else "closed_source_attribution_alias_revision_v4_20261114",\n'
        '            "custom_system_prompt_sent": not openweight,}\n'
        '    if openweight:\n'
        '        from experiments.mu_bench.logical_time.openweight_bridge import OpenweightLogicalAdapter\n'
        '        adapter = OpenweightLogicalAdapter(seed=case.seed)\n'
        '    if not openweight:\n'
        '        enforce_hybrid_rule_assertions(case, trace)\n'
        '    if openweight:\n'
        '        # Keep the previous openweight eligibility policy\n'
        '        pass\n'
        '    _summary = {"task_contract_supported": True, "attribution_supported": not openweight,}\n'
        '    if openweight:\n'
        '        for key in ("speaker_attribution_accuracy",):\n'
        '            pass\n'
        '    return adapter\n'
    )
    for rel, content in [
        ("runtime/runners/tool_augmented_audio/run_mu_logical_voice.py", episode_src),
        ("services/gateway.py", "x = KEY if kind=='asr' else TEXT_KEY\n"),
        (native + "session.py", "kinds = ['trusted_routing','structured_user_input','ablation_protocol']\n"),
        (native + "native.py", "def build_native_backend(config):\n    return object()\n"),
    ]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    module("overlay").apply(tmp_path)
    overlaid = (tmp_path / "runtime/runners/tool_augmented_audio/run_mu_logical_voice.py").read_text(encoding="utf-8")
    assert "bind_case(case_id)" in overlaid
    assert 'case["case_id"]' not in overlaid

    # Execute the overlaid OpenweightLogicalAdapter selection block against a
    # non-subscriptable Pydantic-like CaseSpec to prove bind_case(case_id) works.
    marker = "    if openweight:\n        from experiments.mu_bench.logical_time.openweight_bridge"
    block_start = overlaid.index(marker)
    block_end = overlaid.index("    if not openweight or native_tools:", block_start)
    snippet = "\n".join(line[4:] for line in overlaid[block_start:block_end].splitlines())

    bound = []

    class FakeBaseAdapter:
        def __init__(self, *, seed):
            self.seed = seed

    fake_bridge_pkg = SimpleNamespace(OpenweightLogicalAdapter=FakeBaseAdapter)
    fake_native_tools = SimpleNamespace(
        bind_case=lambda cid: bound.append(cid),
        adapter_class=lambda cls: cls,
    )
    monkeypatch.setitem(sys.modules, "experiments", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "experiments.mu_bench", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "experiments.mu_bench.logical_time", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "experiments.mu_bench.logical_time.openweight_bridge", fake_bridge_pkg)
    monkeypatch.setitem(sys.modules, "multivac_native_tools", fake_native_tools)

    ns = {
        "openweight": True,
        "native_tools": True,
        "case": SimpleNamespace(case_id="c1", seed=7),
        "case_id": "c1",
    }
    exec(compile(snippet, "overlaid_snippet.py", "exec"), ns)
    assert bound == ["c1"]
    assert ns["adapter"].seed == 7


def test_native_tool_adapter_connect_records_load_failure_and_disconnect_closes_protocol(monkeypatch, tmp_path):
    bad_source = tmp_path / "missing_symbols.py"
    bad_source.write_text("def only_one():\n    return 1\n", encoding="utf-8")
    tool_protocol_environment(monkeypatch, tmp_path, bad_source)
    native = module("native_tools")
    native.bind_case("load_fail_case")

    disconnect_calls = []

    class Base:
        def connect(self, prompt, tools, modality):
            self._status = {"logical_ms": 0}
            self.audit_records = []
            self.client = SimpleNamespace(session_id="load-fail-session", _post=lambda path, payload: {"queued": True})

        def disconnect(self):
            disconnect_calls.append("super")
            raise RuntimeError("base disconnect failed")

    adapter = native.adapter_class(Base)()
    with pytest.raises(native.CandidateProtocolError):
        adapter.connect("public contract", [])
    assert adapter.protocol is None
    rows = [json.loads(line) for line in
            (tmp_path / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["case_id"] for row in rows] == ["load_fail_case"]

    closed = []
    adapter.protocol = SimpleNamespace(close=lambda: closed.append(True))
    with pytest.raises(RuntimeError, match="base disconnect failed"):
        adapter.disconnect()
    assert disconnect_calls == ["super"]
    assert closed == [True]
    assert adapter.protocol is None


def test_lease_failure_causes_surfaces_scrubbed_case_log_errors(tmp_path):
    runner = module("runner")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    secret = "tok-" + "s" * 20
    (run_dir / "tool_augmented.episodes.log").write_text(
        '{"case_id": "c1", "status": "technical_error", "error_type": "RuntimeError"}\n',
        encoding="utf-8",
    )
    case_dir = run_dir / "episodes" / "c1"
    case_dir.mkdir(parents=True)
    (case_dir / "case.log").write_text(
        "starting episode\n"
        "Traceback (most recent call last):\n"
        f"TypeError: 'CaseSpec' object is not subscriptable ({secret})\n",
        encoding="utf-8",
    )
    # Unreadable case.log entries (e.g. directories) are skipped deterministically.
    (run_dir / "episodes" / "c2" / "case.log").mkdir(parents=True)

    text = runner.lease_failure_causes(run_dir, {"API_KEY": secret})
    assert "1 technical_error/RuntimeError" in text
    assert "causes:" in text
    assert "TypeError: 'CaseSpec' object is not subscriptable ([scrubbed])" in text
    assert secret not in text


def test_lease_log_tails_places_priority_prefix_last(tmp_path):
    runner = module("runner")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "tool_free.native.log").write_text("tool-free-ok\n", encoding="utf-8")
    (run_dir / "tool_augmented.episodes.log").write_text("tool-aug-ep\n", encoding="utf-8")
    (run_dir / "tool_augmented.native.log").write_text("tool-aug-native\n", encoding="utf-8")

    default_report = runner.lease_log_tails(run_dir, {})
    assert default_report.index("tool_augmented.episodes.log") < default_report.index("tool_free.native.log")

    prioritized = runner.lease_log_tails(run_dir, {}, priority_prefix="tool_augmented")
    assert prioritized.index("tool_free.native.log") < prioritized.index("tool_augmented.episodes.log")
    assert prioritized.index("tool_free.native.log") < prioritized.index("tool_augmented.native.log")
