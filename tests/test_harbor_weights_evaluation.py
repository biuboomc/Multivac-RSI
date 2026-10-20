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
