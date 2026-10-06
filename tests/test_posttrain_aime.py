from pathlib import Path
import json, pytest
from rsiplat.eval_backends import resolve_score_backend
from rsiplat.score_backends.posttrain_aime import PostTrainAimeBackend
from rsiplat.score_backends.posttrain_aime import GodelProtocolError
from rsiplat.task_package import load_task_package
PACKAGE=Path(__file__).parents[1]/"examples/task_packages/posttrainbench_aime2025"
def model_dir(tmp_path):
 d=tmp_path/"final_model";d.mkdir();(d/"config.json").write_text(json.dumps({"architectures":["MiniCPMForCausalLM"]}));(d/"adapter_model.safetensors").write_bytes(b"weights");return d
def test_package_and_final_model_backend_fail_closed(tmp_path):
 package=load_task_package(PACKAGE);backend=resolve_score_backend(package.primary_profile,name="posttrain_aime2025");assert isinstance(backend,PostTrainAimeBackend)
 assert package.host.evaluation_config.ownership == "agent_owned"
 assert package.agent.run_intent["ownership"] == "agent_owned"
 with pytest.raises(GodelProtocolError,match="explicit Host"): backend.score(Path("/tmp/no-answer"),package.primary_profile)
 assert len(backend.validate_final_model(model_dir(tmp_path)))==64

def test_posttrain_backend_uses_exact_final_model_path(tmp_path):
 package=load_task_package(PACKAGE)
 seen={}
 def runner(path, profile):
  seen["path"]=Path(path).resolve()
  return {"host_aime2025_eval": {"_agg": 0.25}}
 backend=PostTrainAimeBackend(runner=runner)
 final=model_dir(tmp_path)
 result=backend.score_final_model(final, package.primary_profile)
 assert seen["path"] == final.resolve()
 assert result["host_aime2025_eval"]["_agg"] == 0.25
 assert backend.last_meta["weight_fingerprint"]

def test_posttrain_factory_accepts_host_runner(tmp_path):
 package=load_task_package(PACKAGE)
 backend=resolve_score_backend(package.primary_profile, name="posttrain_aime2025", runner=lambda p, prof: {})
 assert isinstance(backend,PostTrainAimeBackend)
 assert backend.runner is not None
