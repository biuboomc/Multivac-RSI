"""Harbor weights receipts, baseline gain and the staged Harbor runtime."""
import json,os,subprocess,sys
import pytest
from rsiplat.adapters import AdapterRegistry
from rsiplat.score_backends.harbor_evaluation import register_harbor_evaluation
from rsiplat.score_backends.harbor_weights import read_credentials,stage_runtime

PROTOCOL={"dataset":{"path":"/d","sha256":"0"*64},"n_attempts":4}


class Scorer:
    def __init__(self,results):self.results,self.calls=list(results),[]
    def __call__(self,path,*,baseline=False,provenance=None):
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


def test_staged_runtime_imports_without_the_platform_package(tmp_path):
    root=stage_runtime(tmp_path/"rt")
    assert (root/"rsiplat/__init__.py").read_text()==""
    code="import rsiplat.harbor_runtime.token_sampling_proxy,rsiplat.sandboxes.brainbox,rsiplat.harbor_environments as e;print(e.available())"
    result=subprocess.run([sys.executable,"-c",code],env={**os.environ,"PYTHONPATH":str(root)},cwd=tmp_path,
                          capture_output=True,text=True)
    assert result.returncode==0 and "brainbox" in result.stdout


def test_same_directory_triton_cache_is_staged_beside_the_server(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import rsiplat.score_backends.harbor_weights as hw
    calls={}
    class Compute:
        def put(self,lease,src,dst):calls["put"]=(src.name,dst)
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="10.0.0.2\n")
    class Host:
        def launch_vllm_serve(self,lease,*,weight_dir,public_host,argv,port):calls["argv"]=argv;return "http://10.0.0.2:8000"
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


def test_retry_policy_is_explicit_and_never_retries_the_candidates_own_failures():
    from rsiplat.task_evaluations.harbor import retry_policy
    policy=retry_policy({"max_retries":4,"include_exceptions":["SandboxInternalException","EnvironmentStartTimeoutError"]})
    assert policy["include_exceptions"]==["EnvironmentStartTimeoutError","SandboxInternalException"]
    for bad in ({"max_retries":4},{"max_retries":0,"include_exceptions":["X"]},
                {"max_retries":2,"include_exceptions":[]},{"max_retries":2,"include_exceptions":["X"],"on":1},
                {"max_retries":2,"include_exceptions":["X"],"min_wait_sec":-1}):
        with pytest.raises(ValueError,match="retry"):
            retry_policy(bad)
    with pytest.raises(ValueError,match="AgentTimeoutError"):
        retry_policy({"max_retries":2,"include_exceptions":["SandboxInternalException","AgentTimeoutError"]})
