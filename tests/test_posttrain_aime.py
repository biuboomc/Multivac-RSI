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
 with pytest.raises(GodelProtocolError,match="explicit Host"): backend.score(Path("/tmp/no-answer"),package.primary_profile)
 assert len(backend.validate_final_model(model_dir(tmp_path)))==64
