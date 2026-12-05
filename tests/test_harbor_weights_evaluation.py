"""Harbor weights receipts, baseline gain and the staged Harbor runtime."""
import json,os,subprocess,sys,threading,time
from pathlib import Path
import pytest
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi_evals_harbor.harbor_evaluation import register_harbor_evaluation
from multivac_rsi_evals_harbor.harbor_weights import bypass_proxy_for,read_credentials,stage_runtime

PROTOCOL={"dataset":{"path":"/d","sha256":"0"*64},"n_attempts":4}


class Scorer:
    def __init__(self,results):self.results,self.calls=list(results),[]
    def __call__(self,path,*,baseline=False,provenance=None,split=None):
        self.calls.append((path,baseline,provenance));return self.results.pop(0)


def target(fingerprint,purpose=None):
    context={"purpose":purpose,"reference_id":"pristine_model"} if purpose else {"artifact_source":{"job":"j"}}
    return {"split":"full_30_2026","metrics":[{"id":"accuracy"}],"evaluator_runtime":{"fingerprint":fingerprint},
            "execution_context":context}


def test_reference_then_candidate_reports_gain_and_error_rate(tmp_path):
    registry=AdapterRegistry()
    scorer=Scorer([{"harbor_score":0.25,"n_total":120,"n_errored_trials":0},
                   {"harbor_score":0.40,"n_total":120,"n_errored_trials":6,"errors_by_type":{"Timeout":6}}])
    fingerprint=register_harbor_evaluation(registry,scorer=scorer,protocol=PROTOCOL,split="full_30_2026",
                                           baseline_receipt_path=tmp_path/"baseline.json")
    reference=registry.create("evaluation","harbor_weights",target=target(fingerprint,"reference"))
    receipt=reference.score(tmp_path/"base",target(fingerprint,"reference"),run_dir=tmp_path/"r")
    assert receipt.metrics=={"accuracy":0.25,"errored_trial_rate":0.0,"accuracy_gain":0.0}
    candidate=registry.create("evaluation","harbor_weights",target=target(fingerprint))
    receipt=candidate.score(tmp_path/"c",target(fingerprint),run_dir=tmp_path/"c1")
    assert receipt.metrics["accuracy_gain"]==pytest.approx(0.15) and receipt.metrics["errored_trial_rate"]==0.05
    assert scorer.calls[0][1] is True and scorer.calls[1][2]=={"job":"j"}
    assert candidate.project_feedback(receipt,policy={"metrics":["accuracy"]})=={"metrics":{"accuracy":0.40}}


SPLIT_PROTOCOL={"datasets":{"practice":{"path":"/p","sha256":"1"*64},
                             "held_out":{"path":"/h","sha256":"2"*64}},
                "dataset":{"path":"/p","sha256":"1"*64},"n_attempts":4}


class SplitScorer:
    """Records the split each scoring was asked for."""
    def __init__(self,results):self.results,self.calls=list(results),[]
    def __call__(self,path,*,baseline=False,provenance=None,split=None):
        self.calls.append((str(path),baseline,split));return self.results.pop(0)


def split_target(fingerprint,split,purpose=None):
    context={"purpose":purpose,"reference_id":"pristine_model"} if purpose else {"artifact_source":{"job":"j"}}
    return {"split":split,"metrics":[{"id":"accuracy"}],"evaluator_runtime":{"fingerprint":fingerprint},
            "execution_context":context}


def test_each_declared_split_is_scored_on_its_own_dataset_and_against_its_own_baseline(tmp_path):
    """A gate on last year's problems and a held-out final on this year's are one
    evaluation with two datasets: the split says which, and a gain never crosses them."""
    registry=AdapterRegistry()
    scorer=SplitScorer([{"harbor_score":0.25,"n_total":120,"n_errored_trials":0},
                        {"harbor_score":0.40,"n_total":120,"n_errored_trials":0},
                        {"harbor_score":0.10,"n_total":120,"n_errored_trials":0}])
    fingerprint=register_harbor_evaluation(registry,scorer=scorer,protocol=SPLIT_PROTOCOL,split="practice",
                                           splits=("practice","held_out"),
                                           baseline_receipt_path=tmp_path/"baseline.json")
    # The practice reference becomes the practice baseline.
    reference=registry.create("evaluation","harbor_weights",target=split_target(fingerprint,"practice","reference"))
    reference.score(tmp_path/"base",split_target(fingerprint,"practice","reference"),run_dir=tmp_path/"r")
    candidate=registry.create("evaluation","harbor_weights",target=split_target(fingerprint,"practice"))
    receipt=candidate.score(tmp_path/"c",split_target(fingerprint,"practice"),run_dir=tmp_path/"c1")
    assert receipt.metrics["accuracy_gain"]==pytest.approx(0.15) and receipt.metadata["split"]=="practice"
    # The held-out split has no baseline of its own, so it reports no gain -- it
    # is not compared with a number measured on other problems.
    held=registry.create("evaluation","harbor_weights",target=split_target(fingerprint,"held_out"))
    receipt=held.score(tmp_path/"c",split_target(fingerprint,"held_out"),run_dir=tmp_path/"c2")
    assert "accuracy_gain" not in receipt.metrics and receipt.metadata["split"]=="held_out"
    assert [call[2] for call in scorer.calls]==["practice","practice","held_out"]
    # A split the evaluation does not declare is refused, as an unknown split always was.
    with pytest.raises(ValueError,match="split"):
        registry.create("evaluation","harbor_weights",target=split_target(fingerprint,"full_30_2024"))


def test_the_job_for_a_split_names_that_splits_dataset(tmp_path):
    import multivac_rsi_evals_harbor.harbor_weights as hw
    scorer=hw.HarborWeightsScorer(None,tmp_path,protocol={**SPLIT_PROTOCOL,"served_model":"candidate",
                                                          "proxy":{},"environment":{"type":"brainbox","kwargs":{}},
                                                          "agent":{"name":"terminus-2"}},
                                  harbor_python=sys.executable,serve={"image":"img@sha256:"+"0"*64},
                                  credential_files={})
    assert scorer.job_protocol(tmp_path/"rec",split="held_out")["dataset"]["path"]=="/h"
    assert scorer.job_protocol(tmp_path/"rec",split="practice")["dataset"]["path"]=="/p"
    # Without declared datasets the one configured dataset is used, as before.
    plain=hw.HarborWeightsScorer(None,tmp_path,protocol={"dataset":{"path":"/only"},"served_model":"candidate",
                                                         "proxy":{},"environment":{"type":"brainbox","kwargs":{}},
                                                         "agent":{"name":"terminus-2"}},
                                 harbor_python=sys.executable,serve={"image":"img@sha256:"+"0"*64},
                                 credential_files={})
    assert plain.job_protocol(tmp_path/"rec",split="anything")["dataset"]["path"]=="/only"


def test_two_datasets_are_declared_by_split_and_checked_each(tmp_path):
    """The options take one dataset or a map of them, never both, and the package's
    own split must be among them -- that is the one the gate scores."""
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    options=dict(agent={"name":"terminus-2","model_name":"openai/candidate"},environment={"type":"brainbox"},
                 proxy={"codec":"/c.py","codec_sha256":"0"*64},serve={"image":"img@sha256:"+"0"*64},
                 harbor_python=sys.executable)
    both=dict(dataset={"path":"/p","sha256":"1"*64},datasets={"practice":{"path":"/p","sha256":"1"*64}})
    with pytest.raises(ValueError,match="dataset"):
        HarborWeightsEvaluation(**options,**both)
    with pytest.raises(ValueError,match="dataset"):
        HarborWeightsEvaluation(**options)
    paired=HarborWeightsEvaluation(**options,datasets={"practice":{"path":"/p","sha256":"1"*64},
                                                       "held_out":{"path":"/h","sha256":"2"*64}})
    assert paired.datasets is not None and set(paired.datasets)=={"practice","held_out"}
    # A measured baseline belongs to one split, so a node's cannot be adopted.
    assert paired.supports_reference_adoption is False
    assert HarborWeightsEvaluation(**options,dataset={"path":"/p","sha256":"1"*64}).supports_reference_adoption is True


def test_a_job_whose_every_trial_errored_is_an_infrastructure_failure_not_a_zero(tmp_path):
    from multivac_rsi.evaluation_backend import EvaluationExecutionError
    registry=AdapterRegistry()
    scorer=Scorer([{"harbor_score":0.0,"n_total":120,"n_errored_trials":120,
                    "errors_by_type":{"ModuleNotFoundError":120}}])
    fingerprint=register_harbor_evaluation(registry,scorer=scorer,protocol=PROTOCOL,split="full_30_2026",
                                           baseline_receipt_path=tmp_path/"baseline.json")
    reference=registry.create("evaluation","harbor_weights",target=target(fingerprint,"reference"))
    with pytest.raises(EvaluationExecutionError,match="ModuleNotFoundError") as error:
        reference.score(tmp_path/"base",target(fingerprint,"reference"),run_dir=tmp_path/"r")
    assert error.value.failure.kind=="infrastructure"
    assert not (tmp_path/"baseline.json").exists() and not (tmp_path/"r"/"receipt.json").exists()


def test_protocol_and_metric_mismatch_are_refused(tmp_path):
    registry=AdapterRegistry()
    fingerprint=register_harbor_evaluation(registry,scorer=Scorer([]),protocol=PROTOCOL,split="full_30_2026")
    other=AdapterRegistry()
    assert register_harbor_evaluation(other,scorer=Scorer([]),protocol={**PROTOCOL,"n_attempts":1},split="full_30_2026")!=fingerprint
    with pytest.raises(ValueError,match="fingerprint"):
        registry.create("evaluation","harbor_weights",target=target("harbor@sha256:other"))
    with pytest.raises(ValueError,match="metric"):
        registry.create("evaluation","harbor_weights",target={**target(fingerprint),"metrics":[{"id":"pass_at_1"}]})


def test_credentials_come_from_file_or_controller_environment(tmp_path):
    (tmp_path/"key").write_text("ak:sk\r\n")
    assert read_credentials({"A":str(tmp_path/"key"),"B":None},{"B":"value"})=={"A":"ak:sk","B":"value"}
    with pytest.raises(ValueError,match="B") as error:
        read_credentials({"B":None},{})
    assert "value" not in str(error.value)


def test_the_job_runner_reaches_a_lease_placed_proxy_directly():
    env={"NO_PROXY":"127.0.0.1,198.51.100.0/24","no_proxy":"","HTTP_PROXY":"http://proxy:3128"}
    assert bypass_proxy_for(env,"http://198.51.100.7:8100/v1") is env
    assert env["NO_PROXY"]=="127.0.0.1,198.51.100.0/24,198.51.100.7" and env["no_proxy"]=="198.51.100.7"
    bypass_proxy_for(env,"http://198.51.100.7:8100/v1")
    assert env["NO_PROXY"].count("198.51.100.7")==1 and env["HTTP_PROXY"]=="http://proxy:3128"


def test_staged_runtime_imports_without_the_platform_package(tmp_path):
    root=stage_runtime(tmp_path/"rt")
    assert (root/"multivac_rsi/__init__.py").read_text()==""
    assert (root/"multivac_rsi_evals_harbor/__init__.py").read_text()==""
    code="import multivac_rsi_evals_harbor.harbor_runtime.token_sampling_proxy,multivac_rsi_evals_harbor.sandboxes.brainbox,multivac_rsi_evals_harbor.harbor_environments as e;print(e.available())"
    result=subprocess.run([sys.executable,"-c",code],env={**os.environ,"PYTHONPATH":str(root)},cwd=tmp_path,
                          capture_output=True,text=True)
    assert result.returncode==0 and "brainbox" in result.stdout
    # v02gpu-c2-aime26-20261115a: every trial died on the keep-alive import that a template
    # without an entrypoint makes lazily, so build one the way the Harbor environment does.
    code=("from multivac_rsi_evals_harbor.sandboxes.brainbox import environment_spec\n"
          "spec=environment_spec('img@sha256:'+'0'*64,cpu='1',memory='2Gi',lifecycle_minutes=120)\n"
          "print(spec['entrypoint'])")
    result=subprocess.run([sys.executable,"-c",code],env={**os.environ,"PYTHONPATH":str(root)},cwd=tmp_path,
                          capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_same_directory_triton_cache_is_staged_beside_the_server(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    calls={}
    class Compute:
        def put(self,lease,src,dst):calls["put"]=(src.name,dst)
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="10.0.0.2\n")
    class Host:
        def launch_model_service(self,lease,*,weight_dir,public_host,argv,port):calls["argv"]=argv;return "http://10.0.0.2:8000"
    monkeypatch.setattr(hw,"wait_serve_healthy",lambda *a,**k:None)
    serve={"image":"img@sha256:"+"0"*64,"environment":{"XDG_CACHE_HOME":"/tmp/c"},"triton_cache_manager":"same_directory"}
    scorer=hw.HarborWeightsScorer(Host(),tmp_path,protocol={"served_model":"m","proxy":{"max_context":8}},
                                  harbor_python=sys.executable,serve=serve,credential_files={})
    model=tmp_path/"model";model.mkdir()
    scorer._serve(Compute(),"lease",model,tmp_path)
    assert calls["put"]==("triton_cache.py","/job/compat/triton_same_directory.py")
    env=calls["argv"][:calls["argv"].index("python3")]
    assert env==["env","XDG_CACHE_HOME=/tmp/c","PYTHONPATH=/job/compat",
                 "TRITON_CACHE_MANAGER=triton_same_directory:SameDirectoryFileCacheManager"]


def test_configured_placement_runs_the_proxy_on_the_serving_worker(tmp_path):
    """The proxy's own code, codec and parameters travel to the lease unchanged."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    puts,execs={},[]
    class Compute:
        def put(self,lease,src,dst):puts[dst]=Path(src)
        def exec(self,lease,argv,timeout_s,env=None):
            execs.append((argv,dict(env or {})))
            return SimpleNamespace(exit_code=0,stdout="")
        def connect_exec(self,lease,argv,timeout_s):
            raise AssertionError("the worker proxy carries a key, so it is started with exec and its env")
        def env_out_of_band(self):return True
    codec=tmp_path/"codec.py";codec.write_text("# codec\n")
    protocol={"served_model":"candidate","proxy":{"codec":str(codec),"codec_sha256":"0"*64,"max_context":65536,
                                                  "max_prompt":61439,"fixed":{"max_tokens":4096}}}
    scorer=hw.HarborWeightsScorer(None,tmp_path,protocol=protocol,harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64,"python":"/opt/vllm/bin/python"},
                                  credential_files={},proxy_placement="serving_lease",
                                  proxy_lease={"port":8123})
    healthy=[]
    import multivac_rsi_evals_harbor.harbor_weights as module
    original=module.wait_serve_healthy
    module.wait_serve_healthy=lambda url,**k:healthy.append(url)
    try:
        api_base,access_key=scorer._lease_proxy(Compute(),"lease",worker_model="/job/frozen_model",
                                                 upstream="http://127.0.0.1:8000/v1",public_host="10.0.0.2",
                                                 evidence=tmp_path)
    finally:
        module.wait_serve_healthy=original
    assert api_base=="http://10.0.0.2:8123/v1" and healthy==["http://10.0.0.2:8123"]
    # The proxy runs the staged platform runtime and the pinned codec, from the lease.
    assert puts["/job/proxy/multivac_rsi"].name=="multivac_rsi"
    assert puts["/job/proxy/multivac_rsi_evals_harbor"].name=="multivac_rsi_evals_harbor"
    assert puts["/job/proxy/codec.py"].read_text()=="# codec\n"
    config=json.loads((tmp_path/"proxy.json").read_text())
    # The proxy's own address is the worker's, reachable from the Host; its
    # upstream is the worker's loopback, which only it can reach.
    assert config["upstream"]=="http://127.0.0.1:8000/v1"
    assert config["tokenizer"]=="/job/frozen_model" and config["codec"]=="/job/proxy/codec.py"
    assert config["bind"]=="0.0.0.0" and config["port"]==8123
    assert config["max_prompt"]==61439 and config["fixed"]=={"max_tokens":4096}
    shell=execs[-1][0][-1]
    assert "/opt/vllm/bin/python" in shell and "PYTHONPATH=/job/proxy" in shell and "multivac_rsi_evals_harbor.harbor_runtime.token_sampling_proxy" in shell and shell.endswith("proxy.pid")
    # The worker's proxy listens to the cluster, so it asks every completion for
    # a key. The key reaches it on stdin: never in the argv, never in the
    # configuration that is written to the lease and kept as evidence.
    assert len(access_key)>=32 and "--access-key-stdin" in shell
    assert execs[-1][1]=={hw.ACCESS_KEY_ENV:access_key}
    assert access_key not in shell and ("$"+hw.ACCESS_KEY_ENV) in shell
    assert access_key not in (tmp_path/"proxy.json").read_text() and "access" not in config
    # The exec environment is the transport and the shell drops it before the
    # proxy starts, so the running proxy has it in neither argv nor environ.
    assert shell.index("unset "+hw.ACCESS_KEY_ENV) < shell.index("nohup")
    assert all(access_key not in part for part in execs[-1][0])


def _adapter(root, rank=8):
    """A PEFT LoRA adapter directory, the shape multivac_rsi.self_iteration accepts."""
    root.mkdir(parents=True)
    (root/"adapter_config.json").write_text(json.dumps({"r":rank,"peft_type":"LORA","lora_alpha":16}))
    (root/"adapter_model.safetensors").write_bytes(b"\0")
    return root


def _checkpoint(root):
    root.mkdir(parents=True)
    (root/"config.json").write_text("{}")
    (root/"tokenizer_config.json").write_text("{}")
    (root/"model-00001-of-00001.safetensors").write_bytes(b"\0")
    return root


def test_an_adapter_candidate_is_scoreable_only_over_a_configured_base(tmp_path):
    """Its number belongs to the pair, so without the base the submission is refused."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    # rsi_root is the Agent's workspace mount: candidates live there, the base does not.
    workspace=tmp_path/"workspace";workspace.mkdir()
    adapter=_adapter(workspace/"cand")
    base=_checkpoint(tmp_path/"assets/base")
    common=dict(protocol={"served_model":"candidate","proxy":{"max_context":65536}},harbor_python=sys.executable,
                serve={"image":"img@sha256:"+"0"*64},credential_files={},candidate_authorizer=lambda prov,path:None)
    host=SimpleNamespace(run_dir=tmp_path/"run")
    without=hw.HarborWeightsScorer(host,workspace,**common)
    with pytest.raises(ValueError,match="adapter_base"):
        without._candidate(adapter,baseline=False,provenance=None)
    # A whole checkpoint is taken exactly as before, with or without the option.
    assert without._candidate(_checkpoint(workspace/"ckpt"),baseline=False,provenance=None)==workspace/"ckpt"
    paired=hw.HarborWeightsScorer(host,workspace,adapter_base=base,**common)
    assert paired._candidate(adapter,baseline=False,provenance=None)==adapter
    # Full or merged weights under an adapter_config.json are still refused by name.
    merged=_adapter(workspace/"merged")
    (merged/"model-00001-of-00001.safetensors").write_bytes(b"\0")
    with pytest.raises(ValueError,match="full or merged weights"):
        paired._candidate(merged,baseline=False,provenance=None)
    # And the configured base must itself be a model directory.
    with pytest.raises(ValueError,match="adapter_base"):
        hw.HarborWeightsScorer(host,workspace,adapter_base=workspace/"cand",**common)
    # A base inside the Agent's workspace would let the Agent decide half of its
    # own measurement -- and only the candidate arm's half, since the reference
    # is Host-frozen. rsi_root is that workspace.
    inside=_checkpoint(workspace/"self/base")
    with pytest.raises(ValueError,match="Agent's workspace"):
        hw.HarborWeightsScorer(host,workspace,adapter_base=inside,**common)
    # A rank the serving library cannot allocate is refused here, before an
    # evaluation slot and a GPU lease, not after the base reached the card.
    huge=_adapter(workspace/"huge",rank=1024)
    with pytest.raises(ValueError,match="rank exceeds"):
        paired._candidate(huge,baseline=False,provenance=None)


def test_an_adapter_is_served_as_the_base_with_the_adapter_applied(tmp_path,monkeypatch):
    """The argv proved in docs/evidence/2026-11-16-vllm-0-32-0-image.json: no merge, no copy."""
    from pathlib import PurePosixPath
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    calls={"puts":[]}
    class Compute:
        def put(self,lease,src,dst):calls["puts"].append((Path(src).name,dst))
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="10.0.0.2\n")
    class Host:
        def launch_model_service(self,lease,*,weight_dir,public_host,argv,port):
            calls["weight_dir"],calls["argv"]=weight_dir,argv
            return "http://10.0.0.2:8000"
    monkeypatch.setattr(hw,"wait_serve_healthy",lambda *a,**k:None)
    # The Agent's workspace mount is the scorer's root; the base lives in the
    # shared asset store outside it, as a base the Agent cannot write must.
    workspace=tmp_path/"workspace";workspace.mkdir()
    adapter,base=_adapter(workspace/"cand"),_checkpoint(tmp_path/"assets/base")
    common=dict(protocol={"served_model":"candidate","proxy":{"max_context":65536}},harbor_python=sys.executable,
                serve={"image":"img@sha256:"+"0"*64},credential_files={})
    scorer=hw.HarborWeightsScorer(Host(),workspace,adapter_base=base,**common)
    api_base,worker_model,tokenizer,_=scorer._serve(Compute(),"lease",adapter,tmp_path)
    argv=calls["argv"]
    assert api_base=="http://10.0.0.2:8000/v1"
    assert argv[argv.index("--model")+1]=="/job/base_model"
    # The candidate answers under the protocol's served name; the base takes "-base".
    assert argv[argv.index("--served-model-name")+1]=="candidate-base"
    assert argv[-5:]==["--enable-lora","--lora-modules","candidate=/workspace/mount_space/cand",
                       "--max-lora-rank","8"]
    # The adapter is read from the Agent's mount; the base is transferred once,
    # and nothing is merged.
    assert calls["puts"]==[("base","/job/base_model")] and calls["weight_dir"]=="/job/base_model"
    # An adapter carries no tokenizer, so the pair's tokenizer is the base's.
    assert tokenizer==base and worker_model==PurePosixPath("/job/base_model")
    served=json.loads((tmp_path/"serve.json").read_text())
    assert served["adapter"]=="/workspace/mount_space/cand" and served["adapter_base"]=="/job/base_model"
    # A whole checkpoint is served as itself, with no LoRA flags and its own tokenizer.
    plain=hw.HarborWeightsScorer(Host(),workspace,**common)
    _,worker_model,tokenizer,_=plain._serve(Compute(),"lease",_checkpoint(workspace/"ckpt"),tmp_path)
    assert "--enable-lora" not in calls["argv"] and tokenizer==workspace/"ckpt"
    assert calls["argv"][calls["argv"].index("--served-model-name")+1]=="candidate"
    assert calls["argv"][calls["argv"].index("--model")+1]=="/workspace/mount_space/ckpt"


def test_the_configured_base_is_part_of_the_evaluation_identity(tmp_path):
    """Scoring an adapter over a base is not the same measurement as scoring a checkpoint."""
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    base=_checkpoint(tmp_path/"base")
    options=dict(dataset={"path":"/d","sha256":"0"*64},agent={"name":"terminus-2","model_name":"openai/candidate"},
                 environment={"type":"brainbox"},proxy={"codec":"/c.py","codec_sha256":"0"*64},
                 serve={"image":"img@sha256:"+"0"*64},harbor_python=sys.executable)
    assert HarborWeightsEvaluation(**options).adapter_base is None
    paired=HarborWeightsEvaluation(**options,adapter_base=str(base))
    assert paired.adapter_base==str(base)
    for bad in ("relative/base",str(tmp_path/"missing")):
        with pytest.raises(ValueError,match="adapter_base"):
            HarborWeightsEvaluation(**options,adapter_base=bad)


def test_placement_and_its_lease_options_are_validated(tmp_path):
    import multivac_rsi_evals_harbor.harbor_weights as hw
    common=dict(protocol={"served_model":"m","proxy":{}},harbor_python=sys.executable,
                serve={"image":"img@sha256:"+"0"*64},credential_files={})
    for bad in ({"proxy_placement":"anywhere"},{"proxy_lease":{"cpu":2}},{"proxy_lease":{"port":0}},
                {"proxy_lease":{"port":"8100"}}):
        with pytest.raises(ValueError):
            hw.HarborWeightsScorer(None,tmp_path,**common,**bad)
    # The default keeps the proxy on the control host.
    assert hw.HarborWeightsScorer(None,tmp_path,**common).proxy_placement=="control_host"


def test_placement_stays_out_of_the_evaluation_identity(tmp_path):
    """Where the proxy runs cannot change a candidate's score, so it is not pinned."""
    from multivac_rsi_evals_harbor.harbor_evaluation import evaluator_fingerprint
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    options=dict(dataset={"path":"/d","sha256":"0"*64},agent={"name":"terminus-2","model_name":"openai/candidate"},
                 environment={"type":"brainbox"},proxy={"codec":"/c.py","codec_sha256":"0"*64},
                 serve={"image":"img@sha256:"+"0"*64},harbor_python=sys.executable,n_concurrent=32)
    here=HarborWeightsEvaluation(**options)
    there=HarborWeightsEvaluation(**options,proxy_placement="serving_lease",proxy_lease={"port":8123})
    assert there.proxy_placement=="serving_lease" and here.proxy_placement=="control_host"
    assert evaluator_fingerprint(dict(here.proxy))==evaluator_fingerprint(dict(there.proxy))


def test_retry_policy_is_explicit_and_never_retries_the_candidates_own_failures():
    from multivac_rsi_evals_harbor.harbor import retry_policy
    policy=retry_policy({"max_retries":4,"include_exceptions":["SandboxInternalException","EnvironmentStartTimeoutError"]})
    assert policy["include_exceptions"]==["EnvironmentStartTimeoutError","SandboxInternalException"]
    for bad in ({"max_retries":4},{"max_retries":0,"include_exceptions":["X"]},
                {"max_retries":2,"include_exceptions":[]},{"max_retries":2,"include_exceptions":["X"],"on":1},
                {"max_retries":2,"include_exceptions":["X"],"min_wait_sec":-1}):
        with pytest.raises(ValueError,match="retry"):
            retry_policy(bad)
    with pytest.raises(ValueError,match="AgentTimeoutError"):
        retry_policy({"max_retries":2,"include_exceptions":["SandboxInternalException","AgentTimeoutError"]})


class Blocking:
    """Counts scorings in flight until released."""
    def __init__(self):self.running=self.peak=0;self.lock=threading.Lock();self.gate=threading.Event()
    def __call__(self,*args,**kwargs):
        with self.lock:self.running+=1;self.peak=max(self.peak,self.running)
        self.gate.wait(10)
        with self.lock:self.running-=1
        return {"harbor_score":0.5,"n_total":4,"n_errored_trials":0}
    def wait_running(self,count):
        deadline=time.time()+5
        while self.running<count and time.time()<deadline:time.sleep(0.01)
        return self.running


@pytest.mark.parametrize("parallel",[1,2])
def test_configured_parallel_evaluations_run_at_once_and_the_rest_queue(tmp_path,parallel):
    registry=AdapterRegistry();scorer=Blocking()
    fingerprint=register_harbor_evaluation(registry,scorer=scorer,protocol=PROTOCOL,split="full_30_2026",max_parallel=parallel)
    backend=registry.create("evaluation_backend","harbor_weights",target=target(fingerprint))
    handles=[backend.evaluate(tmp_path/f"c{i}",target(fingerprint),run_dir=tmp_path/str(i)) for i in range(3)]
    assert scorer.wait_running(parallel)==parallel
    assert [backend.status(h).state for h in handles].count("queued")==3-parallel
    scorer.gate.set()
    assert all(backend.wait(h,timeout_s=10).state in ("completed","failed") for h in handles) and scorer.peak==parallel


@pytest.mark.parametrize("parallel",[1,2])
def test_harbor_scorer_admits_the_configured_evaluations_at_once(tmp_path,parallel):
    import multivac_rsi_evals_harbor.harbor_weights as hw
    scorer=hw.HarborWeightsScorer(None,tmp_path,protocol={},harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64},credential_files={},max_parallel=parallel)
    blocking=Blocking();scorer._candidate=lambda path,**kwargs:path;scorer._score=blocking
    threads=[threading.Thread(target=scorer,args=(tmp_path/str(i),)) for i in range(3)]
    for thread in threads:thread.start()
    assert blocking.wait_running(parallel)==parallel
    blocking.gate.set()
    for thread in threads:thread.join(10)
    assert blocking.peak==parallel


def test_parallel_evaluations_must_be_a_positive_integer(tmp_path):
    import multivac_rsi_evals_harbor.harbor_weights as hw
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    options=dict(dataset={},agent={},environment={},proxy={},serve={},harbor_python=sys.executable)
    assert HarborWeightsEvaluation(**options).max_parallel_evaluations==1
    assert HarborWeightsEvaluation(**options,n_concurrent=32).runtime_threads==64
    assert HarborWeightsEvaluation(**options,runtime_threads=80).runtime_threads==80
    for bad in (0,True,"2"):
        with pytest.raises(ValueError,match="runtime_threads"):
            HarborWeightsEvaluation(**options,runtime_threads=bad)
        with pytest.raises(ValueError,match="runtime_threads"):
            hw.HarborWeightsScorer(None,tmp_path,protocol={},harbor_python=sys.executable,
                                   serve={"image":"img@sha256:"+"0"*64},credential_files={},runtime_threads=bad)
        with pytest.raises(ValueError,match="max_parallel_evaluations"):
            HarborWeightsEvaluation(**options,max_parallel_evaluations=bad)
        with pytest.raises(ValueError,match="max_parallel"):
            hw.HarborWeightsScorer(None,tmp_path,protocol={},harbor_python=sys.executable,
                                   serve={"image":"img@sha256:"+"0"*64},credential_files={},max_parallel=bad)


def test_the_job_runner_protocol_carries_the_configured_runtime_threads(tmp_path):
    import multivac_rsi_evals_harbor.harbor_weights as hw
    protocol={"dataset":{"path":"d"},"agent":{"name":"terminus-2"},"environment":{"kwargs":{"network":"none"}},
              "n_attempts":4,"n_concurrent":32,"proxy":{},"served_model":"m"}
    scorer=hw.HarborWeightsScorer(None,tmp_path,protocol=protocol,harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64},credential_files={},runtime_threads=64)
    job=scorer.job_protocol(tmp_path/"records.jsonl")
    assert job["runtime_threads"]==64 and job["n_concurrent"]==32 and "proxy" not in job
    assert job["environment"]["kwargs"]=={"network":"none","record_path":str(tmp_path/"records.jsonl")}


def test_harbor_weights_fingerprints_the_candidate_with_the_payload_digest(tmp_path):
    """v02gpu-c2-aime26-20261115d: the final protocol recorded the ArtifactStore digest of the
    selected checkpoint and the run result recomputed payload_digest, so digest_verified was false."""
    from multivac_rsi.artifacts import path_identity
    from multivac_rsi.monitor import payload_digest
    from multivac_rsi.run_result import derive_result
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    run=tmp_path/"run"
    checkpoint=run/"heval/frozen_candidates/eval-r3/output";checkpoint.mkdir(parents=True)
    (checkpoint/"config.json").write_text("{}");(checkpoint/"model.safetensors").write_bytes(b"\0w")
    digest=HarborWeightsEvaluation(dataset={"path":"/d","sha256":"0"*64},agent={"name":"terminus-2","model_name":"m"},
                                     environment={"type":"brainbox"},proxy={},serve={"image":"img@sha256:"+"0"*64},
                                     harbor_python=sys.executable).candidate_digest(checkpoint)
    assert digest==payload_digest(kind="",answers=None,path=checkpoint)!=path_identity(checkpoint)["sha256"]
    (run/"control").mkdir()
    (run/"control/monitor_result.json").write_text(json.dumps({"ok":True,"stop":"selected","task_finalization":{
        "ok":True,"selected_attempt_id":"eval-r3","metrics":{"selected":{"accuracy":0.38}}}}))
    (run/"heval/candidate_selection.json").write_text(json.dumps({"attempt_id":"eval-r3","kind":"weights","selected":True}))
    (run/"monitor_trajectory.jsonl").write_text(json.dumps({"event":"task_fixed_final_protocol","attempt_id":"eval-r3",
                                                             "candidate_sha256":digest})+"\n")
    candidate=derive_result(run)["candidate"]
    assert candidate["digest_verified"] is True and candidate["path"]=="heval/frozen_candidates/eval-r3/output"


def test_the_receipt_says_how_many_prompts_the_proxy_cut(tmp_path):
    registry=AdapterRegistry()
    prompts={"requests":40,"truncated":13,"system_kept":13,"system_refused":0,"failed":0}
    scorer=Scorer([{"harbor_score":0.25,"n_total":120,"n_errored_trials":0,"proxy_prompts":prompts},
                   {"harbor_score":0.30,"n_total":120,"n_errored_trials":0}])
    fingerprint=register_harbor_evaluation(registry,scorer=scorer,protocol=PROTOCOL,split="full_30_2026")
    adapter=registry.create("evaluation","harbor_weights",target=target(fingerprint,"reference"))
    receipt=adapter.score(tmp_path/"base",target(fingerprint,"reference"),run_dir=tmp_path/"r")
    assert receipt.metadata["proxy_prompts"]==prompts
    assert json.loads((tmp_path/"r/receipt.json").read_text())["metadata"]["proxy_prompts"]==prompts
    # A scorer that counted nothing says nothing; it does not claim zero cuts.
    receipt=adapter.score(tmp_path/"base",target(fingerprint,"reference"),run_dir=tmp_path/"r2")
    assert "proxy_prompts" not in receipt.metadata


def test_a_lease_placed_proxys_prompt_counts_are_read_before_its_lease_is_released(tmp_path,monkeypatch):
    """The serving-lease proxy's records reach the scores; they used to be fetched only at release."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    # The rows the proxy really writes: an answered call carries how it ended
    # and how long it ran, which is how a cap that stopped it is visible later.
    rows=[{"truncated":True,"system_tokens":90,"prompt_tokens":61439,"completion_tokens":4096,
           "finish_reason":"length"},
          {"truncated":False,"system_tokens":0,"prompt_tokens":1200,"completion_tokens":100,
           "finish_reason":"stop"},
          {"truncated":True,"system_tokens":0,"error":"PromptHeadError"}]
    released=[]
    class Compute:
        def put(self,lease,src,dst):pass
        def exec(self,lease,argv,timeout_s,env=None):return SimpleNamespace(exit_code=0,stdout='')
        def connect_exec(self,lease,argv,timeout_s):
            assert not released, "the proxy's records are read from the live lease"
            text="".join(json.dumps(row)+"\n" for row in rows) if argv[-1].endswith("proxy_requests.jsonl") else ""
            return SimpleNamespace(exit_code=0,stdout=text,stderr="")
        def release(self,lease):released.append(lease)
    class Host:
        run_dir=tmp_path/"run"
        def host_compute(self):return Compute()
        def request_deploy(self,generation,**options):return "lease-1"
    protocol={"served_model":"candidate","environment":{"type":"brainbox","kwargs":{}},
              "proxy":{"codec":str(tmp_path/"codec.py"),"codec_sha256":"0"*64,"max_context":65536,"max_prompt":61439,
                       "fixed":{"max_tokens":4096}}}
    scorer=hw.HarborWeightsScorer(Host(),tmp_path,protocol=protocol,harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64},credential_files={},
                                  proxy_placement="serving_lease",proxy_lease={"port":8123})
    monkeypatch.setattr(scorer,"_serve",
                        lambda compute,lease,candidate,evidence:("http://127.0.0.1:8000/v1","/job/m",candidate,
                                                                 "http://10.0.0.2:8000"))
    key="Tk9UX0FfUkVBTF9LRVlfanVzdF9hX3Rlc3Rfc3RyaW5n"
    monkeypatch.setattr(scorer,"_lease_proxy",lambda *args,**kwargs:("http://10.0.0.2:8123/v1",key))
    def job(argv,**kwargs):
        out=Path(argv[argv.index("--output")+1])
        out.write_text(json.dumps({"harbor_score":0.5,"n_total":4,"n_errored_trials":0}))
        # Harbor writes the job and trial configurations it was given, agent
        # kwargs and all, so this is where the key turns up.
        jobs=Path(argv[argv.index("--jobs-dir")+1])/"j"/"t1";jobs.mkdir(parents=True)
        (jobs/"config.json").write_text(json.dumps({"agent":{"kwargs":{"llm_kwargs":{"api_key":key}}}}))
        (jobs/"result.json").write_bytes(b"\xff binary with "+key.encode()+b" in it")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(hw,"run_as_group",job)
    scores=scorer._score(tmp_path/"candidate",purpose="candidate")
    assert scores["proxy_prompts"]=={"requests":3,"truncated":2,"system_kept":1,"system_refused":1,"failed":1,
                                     "finish_reasons":{"length":1,"stop":1},"completion_tokens_total":4196,
                                     "completion_tokens_max":4096,"prompt_tokens_max":61439}
    evidence=Host.run_dir/"heval"/scores["generation"]
    assert json.loads((evidence/"candidate.json").read_text())["proxy_prompts"]==scores["proxy_prompts"]
    assert released==["lease-1"]
    # The key the worker's proxy asked for is in nothing the job left behind.
    leaked=[path for path in evidence.rglob("*") if path.is_file() and key.encode() in path.read_bytes()]
    assert leaked==[] and json.loads((evidence/"redacted_files.json").read_text())==["jobs/j/t1/config.json",
                                                                                     "jobs/j/t1/result.json"]
    with pytest.raises(ValueError,match="shorter than"):
        hw.redact_in_tree(evidence,"short")


def test_the_scrub_reports_a_directory_it_cannot_enter_instead_of_skipping_it(tmp_path):
    """rglob swallowed an unlistable directory; a searchless one ended the whole pass."""
    import os
    import multivac_rsi_evals_harbor.harbor_weights as hw
    if os.geteuid()==0:
        pytest.skip("root enters a mode-000 directory")
    key="Tk9UX0FfUkVBTF9LRVlfanVzdF9hX3Rlc3Rfc3RyaW5n"
    tree=tmp_path/"evidence"
    for name in ("closed","searchless"):
        (tree/name).mkdir(parents=True)
        (tree/name/"inside.json").write_text("before "+key+" after")
    (tree/"after.json").write_text("before "+key+" after")
    (tree/"closed").chmod(0o000)      # cannot be listed
    (tree/"searchless").chmod(0o400)  # can be listed, cannot be entered
    try:
        with pytest.raises(RuntimeError,match="could not be scrubbed") as refused:
            hw.redact_in_tree(tree,key)
        assert "closed" in str(refused.value) and "searchless" in str(refused.value)
        # And the file outside them is done, rather than left behind the first failure.
        assert key not in (tree/"after.json").read_text()
    finally:
        for name in ("closed","searchless"):
            (tree/name).chmod(0o700)


def test_the_runner_is_told_which_process_is_its_controller(tmp_path,monkeypatch):
    """Its own session leaves it nothing to recognise the controller by."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    seen={}
    class Compute:
        def put(self,lease,src,dst):pass
        def exec(self,lease,argv,timeout_s,env=None):return SimpleNamespace(exit_code=0,stdout='')
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="",stderr="")
        def release(self,lease):pass
        def env_out_of_band(self):return True
    class Host:
        run_dir=tmp_path/"run"
        def host_compute(self):return Compute()
        def request_deploy(self,generation,**options):return "lease-1"
    protocol={"served_model":"candidate","environment":{"type":"brainbox","kwargs":{}},
              "proxy":{"codec":str(tmp_path/"codec.py"),"codec_sha256":"0"*64,"max_context":65536,
                       "max_prompt":61439,"fixed":{"max_tokens":4096}}}
    scorer=hw.HarborWeightsScorer(Host(),tmp_path,protocol=protocol,harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64},credential_files={})
    monkeypatch.setattr(scorer,"_serve",
                        lambda compute,lease,candidate,evidence:("http://10.0.0.2:8000/v1","/job/m",candidate,
                                                                 "http://10.0.0.2:8000"))
    monkeypatch.setattr(scorer,"_host_proxy",
                        lambda *args,**kwargs:(None,"http://127.0.0.1:9/v1"))
    def job(argv,**kwargs):
        seen["argv"],seen["timeout"]=list(argv),kwargs.get("timeout_s")
        Path(argv[argv.index("--output")+1]).write_text(json.dumps({"harbor_score":0.5,"n_total":4,
                                                                    "n_errored_trials":0}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(hw,"run_as_group",job)
    scorer._score(tmp_path/"candidate",purpose="candidate")
    import os as _os
    assert seen["argv"][seen["argv"].index("--parent-pid")+1]==str(_os.getpid())
    # Started through run_as_group, which owns the session and the group kill;
    # that it really takes grandchildren down is a real-process test above.
    assert seen["timeout"]==scorer.execution_timeout_s


def test_the_summary_says_how_many_calls_ended_at_the_output_cap(tmp_path):
    """The question a larger per-call limit exists to answer, readable from the run directory."""
    import multivac_rsi_evals_harbor.harbor_weights as hw
    log=tmp_path/"proxy_requests.jsonl"
    log.write_text("".join(json.dumps(row)+"\n" for row in [
        {"finish_reason":"length","completion_tokens":32768,"prompt_tokens":900},
        {"finish_reason":"stop","completion_tokens":3564,"prompt_tokens":900},
        {"finish_reason":"tool_calls","completion_tokens":120,"prompt_tokens":4000},
        {"error":"upstream HTTP 500"}]))
    counts=hw.proxy_prompts(log)
    # One call was cut by the cap, and the longest sits exactly on it.
    assert counts["finish_reasons"]=={"length":1,"stop":1,"tool_calls":1}
    assert counts["completion_tokens_max"]==32768 and counts["completion_tokens_total"]==36452
    assert counts["prompt_tokens_max"]==4000 and counts["requests"]==4 and counts["failed"]==1
    # And no log at all is still "not counted" rather than a row of zeros.
    assert hw.proxy_prompts(tmp_path/"absent.jsonl") is None


def test_the_card_comes_back_even_when_the_scrub_cannot_finish(tmp_path,monkeypatch):
    """A scrub that raises used to skip the release and hold a GPU until the execution wall."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    released=[]
    class Compute:
        def put(self,lease,src,dst):pass
        def exec(self,lease,argv,timeout_s,env=None):return SimpleNamespace(exit_code=0,stdout='')
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="",stderr="")
        def release(self,lease):released.append(lease)
        def env_out_of_band(self):return True
    class Host:
        run_dir=tmp_path/"run"
        def host_compute(self):return Compute()
        def request_deploy(self,generation,**options):return "lease-1"
    protocol={"served_model":"candidate","environment":{"type":"brainbox","kwargs":{}},
              "proxy":{"codec":str(tmp_path/"codec.py"),"codec_sha256":"0"*64,"max_context":65536,
                       "max_prompt":61439,"fixed":{"max_tokens":4096}}}
    scorer=hw.HarborWeightsScorer(Host(),tmp_path,protocol=protocol,harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64},credential_files={},
                                  proxy_placement="serving_lease",proxy_lease={"port":8123})
    monkeypatch.setattr(scorer,"_serve",
                        lambda compute,lease,candidate,evidence:("http://127.0.0.1:8000/v1","/job/m",candidate,
                                                                 "http://10.0.0.2:8000"))
    monkeypatch.setattr(scorer,"_lease_proxy",
                        lambda *args,**kwargs:("http://10.0.0.2:8123/v1","Tk9UX0FfUkVBTF9LRVlfMDAwMDAwMDA"))
    def job(argv,**kwargs):
        Path(argv[argv.index("--output")+1]).write_text(json.dumps({"harbor_score":0.5,"n_total":4,
                                                                    "n_errored_trials":0}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(hw.subprocess,"run",job)
    def refuse(root,secret,**kwargs):raise RuntimeError("1 file(s) could not be scrubbed")
    monkeypatch.setattr(hw,"redact_in_tree",refuse)
    with pytest.raises(RuntimeError,match="could not be scrubbed"):
        scorer._score(tmp_path/"candidate",purpose="candidate")
    assert released==["lease-1"]


def _placement_serve(tmp_path,monkeypatch,placement):
    """``_serve``'s argv and the upstream it returns, for one proxy placement."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    calls={}
    class Compute:
        def put(self,lease,src,dst):pass
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="10.0.0.2\n")
        def env_out_of_band(self):return True
    class Host:
        def launch_model_service(self,lease,*,weight_dir,public_host,argv,port):
            calls["argv"]=argv;return "http://"+public_host+":8000"
    monkeypatch.setattr(hw,"wait_serve_healthy",
                        lambda url,**k:calls.update(healthy=url,opener=k.get("opener")))
    scorer=hw.HarborWeightsScorer(Host(),tmp_path,protocol={"served_model":"m","proxy":{"max_context":8}},
                                  harbor_python=sys.executable,serve={"image":"img@sha256:"+"0"*64},
                                  credential_files={},proxy_placement=placement,
                                  **({"proxy_lease":{"port":8123}} if placement=="serving_lease" else {}))
    model=tmp_path/"model";model.mkdir(exist_ok=True)
    upstream,_,_,public=scorer._serve(Compute(),"lease",model,tmp_path)
    return calls,upstream,public


def test_a_worker_placed_proxy_keeps_the_candidate_on_the_workers_loopback(tmp_path,monkeypatch):
    """vLLM takes no credential, so the proxy's key is only worth something if nothing else can reach it."""
    import multivac_rsi_evals_harbor.harbor_weights as hw
    calls,upstream,public=_placement_serve(tmp_path,monkeypatch,"serving_lease")
    argv=calls["argv"]
    assert argv[argv.index("--host")+1]=="127.0.0.1"
    assert upstream=="http://127.0.0.1:8000/v1" and public=="http://10.0.0.2:8000"
    # Readiness cannot be polled from here any more, so it is polled on the worker.
    assert calls["healthy"]=="http://127.0.0.1:8000"
    assert isinstance(calls["opener"],hw.LeaseLoopbackProbe)
    assert json.loads((tmp_path/"serve.json").read_text())["bind"]=="127.0.0.1"


def test_a_host_placed_proxy_still_needs_the_candidate_on_a_reachable_address(tmp_path,monkeypatch):
    """The control host's proxy is not on the worker; a loopback binding would strand it."""
    calls,upstream,public=_placement_serve(tmp_path,monkeypatch,"control_host")
    argv=calls["argv"]
    assert argv[argv.index("--host")+1]=="0.0.0.0"
    assert upstream=="http://10.0.0.2:8000/v1" and calls["healthy"]=="http://10.0.0.2:8000"


def test_the_in_lease_probe_reports_what_the_worker_saw(tmp_path):
    """And an unanswered or unrunnable probe is 'not yet', not a verdict."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    class Compute:
        def __init__(self,exit_code,stdout):self.exit_code,self.stdout=exit_code,stdout
        def connect_exec(self,lease,argv,timeout_s):
            assert argv[0]=="/opt/py" and argv[2].startswith("import sys,urllib.request")
            return SimpleNamespace(exit_code=self.exit_code,stdout=self.stdout)
    with hw.LeaseLoopbackProbe(Compute(0,"200\n"),"lease","/opt/py")("http://127.0.0.1:8000/v1/models") as answer:
        assert answer.status==200
    for compute in (Compute(1,""),Compute(0,"0\n"),Compute(0,"")):
        with pytest.raises(OSError):
            hw.LeaseLoopbackProbe(compute,"lease","/opt/py")("http://127.0.0.1:8000/v1/models")


def test_a_backend_that_publishes_its_exec_environment_cannot_hold_the_key(tmp_path):
    """A docker backend writes -e NAME=value into the argv it runs; the key would be public."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    class Compute:
        def put(self,lease,src,dst):raise AssertionError("refused before anything is staged")
        def env_out_of_band(self):return False
    codec=tmp_path/"codec.py";codec.write_text("# codec\n")
    protocol={"served_model":"candidate","proxy":{"codec":str(codec),"codec_sha256":"0"*64,"max_context":8,
                                                  "max_prompt":4,"fixed":{"max_tokens":4}}}
    scorer=hw.HarborWeightsScorer(None,tmp_path,protocol=protocol,harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64},credential_files={},
                                  proxy_placement="serving_lease",proxy_lease={"port":8123})
    with pytest.raises(RuntimeError,match="env_out_of_band"):
        scorer._lease_proxy(Compute(),"lease",worker_model="/job/m",upstream="http://127.0.0.1:8000/v1",
                            public_host="10.0.0.2",evidence=tmp_path)


def test_the_scrub_does_every_file_it_can_and_then_reports_the_rest(tmp_path):
    """One unreadable file used to end the pass and leave the rest holding the key."""
    import os
    import multivac_rsi_evals_harbor.harbor_weights as hw
    if os.geteuid()==0:
        pytest.skip("root reads a mode-000 file")
    key="Tk9UX0FfUkVBTF9LRVlfanVzdF9hX3Rlc3Rfc3RyaW5n"
    tree=tmp_path/"evidence";(tree/"d").mkdir(parents=True)
    for name in ("a.json","b.json","z.json"):
        (tree/"d"/name).write_text("before "+key+" after")
    (tree/"d"/"b.json").chmod(0o000)
    try:
        with pytest.raises(RuntimeError,match="could not be scrubbed"):
            hw.redact_in_tree(tree,key)
        # The file it could not open is named; the ones after it are still done.
        assert key not in (tree/"d"/"a.json").read_text()
        assert key not in (tree/"d"/"z.json").read_text()
    finally:
        (tree/"d"/"b.json").chmod(0o600)


def _serve_argv(tmp_path,monkeypatch,serve):
    """The argv ``_serve`` hands the Host for this ``serve`` configuration."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    calls={}
    class Compute:
        def put(self,lease,src,dst):pass
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="10.0.0.2\n")
    class Host:
        def launch_model_service(self,lease,*,weight_dir,public_host,argv,port):calls["argv"]=argv;return "http://10.0.0.2:8000"
    monkeypatch.setattr(hw,"wait_serve_healthy",lambda *a,**k:None)
    scorer=hw.HarborWeightsScorer(Host(),tmp_path,protocol={"served_model":"m","proxy":{"max_context":8}},
                                  harbor_python=sys.executable,serve={"image":"img@sha256:"+"0"*64,**serve},
                                  credential_files={})
    model=tmp_path/"model";model.mkdir(exist_ok=True)
    scorer._serve(Compute(),"lease",model,tmp_path)
    return calls["argv"]


def test_a_text_only_declaration_starts_vllm_without_image_or_video_input(tmp_path,monkeypatch):
    """A text-only evaluation skips vLLM's multi-modal warmup (1150 s of an idle card in AIME26 run d)."""
    argv=_serve_argv(tmp_path,monkeypatch,{"server_args":["--gpu-memory-utilization","0.9"],"input_modalities":["text"]})
    assert argv[-3:]==["--gpu-memory-utilization","0.9","--language-model-only"]


@pytest.mark.parametrize("serve",[{},{"input_modalities":["text","image"]},{"input_modalities":["image","text","video"]}])
def test_without_a_text_only_declaration_the_server_starts_as_before(tmp_path,monkeypatch,serve):
    argv=_serve_argv(tmp_path,monkeypatch,{"server_args":["--x"],**serve})
    assert argv[argv.index("--max-model-len"):]==["--max-model-len","8","--x"]
    assert not set(argv)&{"--language-model-only","--limit-mm-per-prompt"}


@pytest.mark.parametrize("declared",[[],["image"],["text","text"],["text","speech"],"text",{"text":1}])
def test_input_modalities_are_distinct_known_names_with_text_among_them(declared):
    from multivac_rsi_evals_harbor.harbor_weights import input_modality_args
    with pytest.raises(ValueError,match="input_modalities"):
        input_modality_args({"input_modalities":declared})


@pytest.mark.parametrize("arg",["--language-model-only","--no-language-model-only","--limit-mm-per-prompt",
                                "--limit-mm-per-prompt={\"image\":0}",
                                # vLLM reads underscores in an option name as dashes.
                                "--language_model_only","--no_language_model_only","--limit_mm_per_prompt",
                                "--limit_mm_per_prompt={\"image\":0}","--limit-mm_per-prompt"])
def test_a_declaration_and_a_modality_flag_in_server_args_are_not_combined(arg):
    from multivac_rsi_evals_harbor.harbor_weights import input_modality_args
    with pytest.raises(ValueError,match="declare one of them"):
        input_modality_args({"input_modalities":["text"],"server_args":[arg]})
    # Undeclared, server_args reach vLLM untouched, as they always have.
    assert input_modality_args({"server_args":[arg]})==[]


def test_an_underscore_in_an_unrelated_flag_or_a_value_is_not_a_modality_flag():
    from multivac_rsi_evals_harbor.harbor_weights import input_modality_args
    serve={"input_modalities":["text"],"server_args":["--gpu_memory_utilization","0.9","--served-model-name",
                                                     "language_model_only"]}
    assert input_modality_args(serve)==["--language-model-only"]


@pytest.mark.parametrize("name",["rsibench_aime26_configured.json","rsibench_aime26_harness_configured.json"])
def test_the_aime26_evaluations_serve_text_only(name):
    from multivac_rsi_evals_harbor.harbor_weights import input_modality_args
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/"examples"/"run_configs"/name).read_text())
    serve=config["task_setup"]["options"]["evaluation"]["options"]["serve"]
    assert serve["input_modalities"]==["text"] and input_modality_args(serve)==["--language-model-only"]



@pytest.mark.parametrize("arg",["--host","--host=0.0.0.0","--port","--port=9000","--host_","--port",
                               "--hos","--po","--uds","--ud","--uds=/tmp/s.sock","--hos=0.0.0.0"])
def test_serve_args_may_not_move_where_the_server_listens(tmp_path,arg):
    """vLLM takes the last value, and server_args comes after: a configured --host would undo the binding."""
    import multivac_rsi_evals_harbor.harbor_weights as hw
    if arg=="--host_":
        # Not a listener flag, and vLLM reads an underscore as a dash only in an
        # option's own name -- this one is not that option.
        hw.check_server_args({"server_args":[arg,"x"]})
        return
    with pytest.raises(ValueError,match="where the server"):
        hw.check_server_args({"server_args":[arg,"x"]})


def test_an_unrelated_serve_arg_is_left_alone(tmp_path):
    import multivac_rsi_evals_harbor.harbor_weights as hw
    hw.check_server_args({"server_args":["--gpu-memory-utilization","0.9","--max-num-seqs","8"]})
    hw.check_server_args({})


def test_the_configuration_refuses_a_listener_argument_before_anything_runs():
    """Checked where the evaluation is built, so --check-only catches it."""
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    options=dict(agent={"name":"terminus-2","model_name":"openai/candidate"},environment={"type":"brainbox"},
                 proxy={"codec":"/c.py","codec_sha256":"0"*64},harbor_python=sys.executable,
                 dataset={"path":"/p","sha256":"1"*64})
    with pytest.raises(ValueError,match="where the server"):
        HarborWeightsEvaluation(**options,serve={"image":"img@sha256:"+"0"*64,
                                                 "server_args":["--host","0.0.0.0"]})
    # And an unrelated one is still accepted.
    HarborWeightsEvaluation(**options,serve={"image":"img@sha256:"+"0"*64,
                                             "server_args":["--gpu-memory-utilization","0.9"]})


def _leader_with_a_child(tmp_path, name):
    """A process in its own session that starts one child and records its pid."""
    import subprocess
    import sys
    import time
    script,pids=tmp_path/(name+".py"),tmp_path/(name+".pid")
    script.write_text("import subprocess,sys,time\n"
                      "child=subprocess.Popen(['sleep','120'])\n"
                      "open(sys.argv[1],'w').write('%d %d' % (__import__('os').getpid(), child.pid))\n"
                      "time.sleep(120)\n")
    process=subprocess.Popen([sys.executable,str(script),str(pids)],start_new_session=True)
    for _ in range(200):
        if pids.is_file() and len(pids.read_text().split())==2:
            break
        time.sleep(0.05)
    leader,child=(int(part) for part in pids.read_text().split())
    return process,leader,child


def _gone(pid,within_s=15):
    import os
    import time
    deadline=time.monotonic()+within_s
    while time.monotonic()<deadline:
        try:
            os.kill(pid,0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_ending_a_group_takes_the_grandchildren(tmp_path):
    """The runner's own session puts its trials outside any kill aimed at the runner."""
    import os
    import signal
    import multivac_rsi_evals_harbor.harbor_weights as hw
    process,leader,child=_leader_with_a_child(tmp_path,"leader")
    try:
        sent=hw.end_process_group(os.getpgid(process.pid),grace_s=0.5)
        assert sent and sent[0]==signal.SIGTERM
        assert _gone(child),"the trial outlived the kill"
        assert _gone(leader) or process.poll() is not None
    finally:
        process.wait(timeout=15)


def test_a_runner_that_times_out_does_not_leave_its_trials_running(tmp_path):
    """subprocess.run's own timeout kills the leader and returns; this must not."""
    import os
    import subprocess
    import sys
    import multivac_rsi_evals_harbor.harbor_weights as hw
    script,pids=tmp_path/"slow.py",tmp_path/"slow.pid"
    script.write_text("import os,subprocess,sys,time\n"
                      "child=subprocess.Popen(['sleep','120'])\n"
                      "open(sys.argv[1],'w').write('%d %d' % (os.getpid(), child.pid))\n"
                      "time.sleep(120)\n")
    with (tmp_path/"job.log").open("w") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            hw.run_as_group([sys.executable,str(script),str(pids)],stdout=log,env=dict(os.environ),
                            timeout_s=3,grace_s=0.5)
    leader,child=(int(part) for part in pids.read_text().split())
    assert _gone(child),"the trial outlived its timed-out runner"
    assert _gone(leader)


def test_a_probe_that_cannot_run_fails_rather_than_holding_the_card(tmp_path):
    """Waited out, an unrunnable probe costs the whole readiness deadline to learn nothing."""
    from types import SimpleNamespace
    import multivac_rsi_evals_harbor.harbor_weights as hw
    class Compute:
        answer=SimpleNamespace(exit_code=1,stdout="")
        def connect_exec(self,lease,argv,timeout_s):return self.answer
    compute=Compute()
    probe=hw.LeaseLoopbackProbe(compute,"lease","/opt/py",tolerate=2)
    for _ in range(2):
        with pytest.raises(OSError):
            probe("http://127.0.0.1:8000/v1/models")
    with pytest.raises(hw.ProbeUnavailable):
        probe("http://127.0.0.1:8000/v1/models")
    # Connecting to nothing is the loading state and is never a hard failure,
    # however long it goes on; and one answer clears the count.
    waiting=hw.LeaseLoopbackProbe(compute,"lease","/opt/py",tolerate=0)
    compute.answer=SimpleNamespace(exit_code=0,stdout="0\n")
    for _ in range(5):
        with pytest.raises(OSError):
            waiting("http://127.0.0.1:8000/v1/models")
    counted=hw.LeaseLoopbackProbe(compute,"lease","/opt/py",tolerate=1)
    compute.answer=SimpleNamespace(exit_code=1,stdout="")
    with pytest.raises(OSError):
        counted("http://127.0.0.1:8000/v1/models")
    compute.answer=SimpleNamespace(exit_code=0,stdout="200\n")
    assert counted("http://127.0.0.1:8000/v1/models").status==200
    compute.answer=SimpleNamespace(exit_code=1,stdout="")
    with pytest.raises(OSError):
        counted("http://127.0.0.1:8000/v1/models")


def test_the_serving_command_owns_the_variables_its_cache_manager_needs(tmp_path):
    """A serving image carries no platform package, so the manager it is told to
    import has to be the file the launch stages beside it. A configuration that
    names either variable is refused here rather than overridden at launch."""
    import multivac_rsi_evals_harbor.harbor_weights as hw
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    assert hw.SERVE_ENVIRONMENT_RESERVED==("PYTHONPATH","TRITON_CACHE_MANAGER")
    options=dict(dataset={"path":"/p","sha256":"1"*64},agent={"name":"terminus-2","model_name":"openai/candidate"},
                 environment={"type":"brainbox"},proxy={"codec":"/c.py","codec_sha256":"0"*64},
                 harbor_python=sys.executable)
    serve={"image":"img@sha256:"+"0"*64,"triton_cache_manager":"same_directory",
           "environment":{"TRITON_CACHE_DIR":"/tmp/t"}}
    assert HarborWeightsEvaluation(**options,serve=serve).serve["environment"]=={"TRITON_CACHE_DIR":"/tmp/t"}
    for name in hw.SERVE_ENVIRONMENT_RESERVED:
        with pytest.raises(ValueError,match="serve.environment may not set "+name):
            HarborWeightsEvaluation(**options,serve={**serve,"environment":{**serve["environment"],name:"x"}})
