"""AI4AI DPO source submission and Host receipt boundary."""

from __future__ import annotations

import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.eval_broker import EvalBroker, EvalBrokerError
from rsiplat.score_backends.ai4ai_dpo import DpoProtocolError, validate_source_patch
from rsiplat.task_package import load_task_package
from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner, _SOURCE_FILES


PACKAGE = Path(__file__).resolve().parents[1] / "examples/task_packages/ai4ai_dpo_preference_alignment"


def _patch(path: Path, target: str = "train.py") -> Path:
    path.write_text(
        f"diff --git a/{target} b/{target}\n"
        f"--- a/{target}\n+++ b/{target}\n"
        "@@ -1 +1 @@\n-old = 1\n+new = 2\n",
        encoding="utf-8",
    )
    return path


def _receipt(metric: str, n: int, score: float = .4) -> dict:
    receipt = {
        "task_id": "dpo_preference_alignment",
        "status": "passed", "metric": metric, "n": n,
        "score": score, "offline": True, "artifact": {"kind": "peft_adapter", "weight_sha256": "abc"},
    }
    if n == 128:
        receipt.update({"partial": False, "proxy_rows": 128})
    else:
        receipt["split"] = {"rows_proxy": 128, "rows_held_out": 285}
    return receipt


def test_package_loads_without_formal_rows_in_agent_view():
    package = load_task_package(PACKAGE)
    assert len(package.host.eval_profiles) == 2
    assert package.primary_profile.raw["ai4ai_phase"] == "proxy"
    visible = json.dumps(package.agent.to_dict())
    assert "ifeval_final" not in visible
    assert "vault://" not in visible
    assert "train" in {role.value for role in package.task_spec.agent_requestable}
    assert package.task_spec.roles[next(role for role in package.task_spec.roles if role.value == "worker")].max_gpu == 0




def test_agent_cli_can_select_final_patch(monkeypatch, capsys):
    from rsiplat import agent_cli
    calls = []
    def call(op, body=None, **kwargs):
        calls.append((op, body))
        return {"ok": True, "result": {"selected": True}}
    monkeypatch.setattr(agent_cli, "_call", call)
    assert agent_cli.main(["eval", "request-final", "--attempt-id", "chosen-patch"]) == 0
    assert calls == [("eval.request_final", {"attempt_id": "chosen-patch"})]








@pytest.mark.parametrize("target", ["data/ultrafeedback.jsonl", "harness/grade.py", "model.safetensors", "../train.py"])
def test_non_source_patch_rejected(tmp_path: Path, target: str):
    with pytest.raises(DpoProtocolError):
        validate_source_patch(_patch(tmp_path / "candidate.patch", target))


def test_source_module_addition_allowed_but_embedded_rows_rejected(tmp_path: Path):
    patch = _patch(tmp_path / "candidate.patch", "new_objective.py")
    patch.write_text(patch.read_text() + "new file mode 100644\n", encoding="utf-8")
    assert len(validate_source_patch(patch)) == 64
    patch.write_text(patch.read_text() + "\n".join('+{"prompt": "x"}' for _ in range(17)))
    with pytest.raises(DpoProtocolError, match="dataset rows"):
        validate_source_patch(patch)




@pytest.mark.parametrize("bad_context", [False, True])
def test_patch_preflight_uses_frozen_source_without_running_it(tmp_path: Path, bad_context):
    import io
    import tarfile
    source = tmp_path / "source.tar.gz"
    blob = b"old = 1\n"
    with tarfile.open(source, "w:gz") as archive:
        info = tarfile.TarInfo("workspace/train.py")
        info.size = len(blob)
        archive.addfile(info, io.BytesIO(blob))
    patch = _patch(tmp_path / "candidate.patch")
    if bad_context:
        patch.write_text(patch.read_text().replace("-old = 1", "-missing = 99"))
        with pytest.raises(DpoProtocolError, match="cannot apply to frozen baseline"):
            Ai4aiDpoLeaseRunner._preflight_patch(patch, source)
    else:
        Ai4aiDpoLeaseRunner._preflight_patch(patch, source)
    with tarfile.open(source) as archive:
        assert archive.extractfile("workspace/train.py").read() == blob


def test_fresh_formal_worker_alone_receives_hidden_ifeval(tmp_path: Path, monkeypatch):
    from host_operation_compute_fixture import ObservedHostComputeFixture
    from rsiplat.compute.lease import Role
    from rsiplat.artifacts import ArtifactStore
    from rsiplat.score_backends.ai4ai_dpo_runtime import build_dpo_runtime
    store=ArtifactStore(tmp_path/'artifacts')
    agent=tmp_path/'agent';agent.mkdir()
    class Compute:
        def __init__(self):
            self.puts = []
            self.releases = []
            self.presents={};self.roles={}
        def put(self, lease, src, dst):
            self.puts.append((lease, str(src), dst))
            from rsiplat.candidate import ArtifactRef
            self.presents[(lease,dst)]=store.resolve(src) if isinstance(src,ArtifactRef) else Path(src)
        def wait(self,*args):return 'READY'
        def request(self,spec):
            lease='lease-111111111111' if spec.role is Role.TRAIN else 'lease-222222222222'
            self.roles[lease]=spec.role;return lease
        def host_mount_path(self,lease):
            mount=tmp_path/'sealed-workers'/lease;mount.mkdir(parents=True,exist_ok=True);return mount
        def install_platform_runtime(self,*args):return SimpleNamespace(exit_code=0)
        def exec(self, lease, argv, timeout_s,env=None):
            script = argv[-1]
            from rsiplat.training import TRAINING_BOOTSTRAP
            if len(argv)>2 and argv[2]==TRAINING_BOOTSTRAP:
                plan=json.loads(self.presents[(lease,argv[-1])].read_text())
                script=plan['command'][-1]
                assert plan['output_type']=='file' and plan['input_paths']['model']=='/job/assets/models/policy_start'
            if "cat /job/out/train_summary.json" in script:
                payload = {"offline": True, "steps_completed": 1}
            elif "cat /job/out/score/summary.json" in script:
                payload = _receipt("ifeval_strict_accuracy_hidden413", 413)
            else:
                from rsiplat.compute.lease import ExecResult
                return ExecResult(0,'','',0)
            from rsiplat.compute.lease import ExecResult
            return ExecResult(0,"RSI_DPO_RECEIPT_BEGIN\n" + json.dumps(payload),'',0)
        def get(self, lease, src):
            return store.add_bytes(b'controlled archive fixture',Path(src).name)
        def release(self, lease):
            self.releases.append(lease)
            from rsiplat.compute.lease import LeaseReceipt,LeaseState,Usage
            return LeaseReceipt(lease,self.roles[lease],LeaseState.RELEASED,0,0,1,1,Usage(wall_s=1),False)
        def logs(self,*args):return []

    compute = Compute()
    from rsiplat.spec import ComputeMode
    class Host:
        run_dir = tmp_path / "host"
        workspace = tmp_path / "agent"
        artifacts=store
        resumed=False
        task=SimpleNamespace(compute_mode=ComputeMode.INTERACTIVE_WORKER,extra={})
        authority=SimpleNamespace(fingerprint='a'*64)
        def trajectory_journal(self):return SimpleNamespace(append=lambda *args,**kwargs:None)
        def host_compute(self):
            return ObservedHostComputeFixture(compute,lambda spec:'lease-111111111111' if spec.role is Role.TRAIN else 'lease-222222222222')

    upstream = tmp_path / "upstream"
    for relative in _SOURCE_FILES:
        file = upstream / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        source = "source\n"
        if relative.endswith("solution/train.py") or relative.endswith("harness/final_eval.py"):
            source += 'POLICY_START_REVISION = (\n    "old"\n)\n'
        if relative.endswith("harness/final_eval.py"):
            source += 'POLICY_START_SOURCE = "old"\n'
        file.write_text(source, encoding="utf-8")
    assets = tmp_path / "shared-rsi" / "assets"
    (assets / "policy_start").mkdir(parents=True)
    (assets / "policy_start/config.json").write_text("{}")
    weight = assets / "policy_start/model.safetensors"
    weight.write_bytes(b"fixed-model")
    (assets / "ultrafeedback/data").mkdir(parents=True)
    train_shard = assets / "ultrafeedback/data/train_prefs-00000-of-00001.parquet"
    train_shard.write_bytes(b"fixed-pairs")
    proxy = tmp_path / "proxy.jsonl"
    proxy.write_text("public\n")
    final = tmp_path / "private" / "ifeval_input_data.jsonl"
    final.parent.mkdir()
    final.write_text("hidden\n")
    from rsiplat.score_backends import ai4ai_dpo_lease
    import hashlib
    monkeypatch.setattr(ai4ai_dpo_lease, "IFEVAL_SOURCE_SHA256", hashlib.sha256(final.read_bytes()).hexdigest())
    monkeypatch.setattr(ai4ai_dpo_lease, "ULTRAFEEDBACK_TRAIN_SHA256", hashlib.sha256(train_shard.read_bytes()).hexdigest())
    monkeypatch.setattr(ai4ai_dpo_lease, "IFEVAL_PROXY_SHA256", hashlib.sha256(proxy.read_bytes()).hexdigest())
    runtime=build_dpo_runtime(upstream,_SOURCE_FILES,hashlib.sha256(weight.read_bytes()).hexdigest())
    frozen_upstream=tmp_path/'frozen-upstream'
    for name,blob in runtime.source_bytes.items():
        path=frozen_upstream/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(blob)
    runner = Ai4aiDpoLeaseRunner(
        Host(), upstream=frozen_upstream, asset_dir=assets, proxy_file=proxy,
        final_file=final, image="registry.example/ai4ai@sha256:"+'a'*64,
        expected_model_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
        execution={'mode':'sync','ready_timeout_s':172800},
        runtime=runtime,forbidden_agent_root=agent,
        leases=ai4ai_dpo_lease.replay_lease_specs({kind:{'role':role,
            'image':'registry.example/ai4ai@sha256:'+'a'*64,'gpu':1,'cpu':8,'mem_gb':128}
            for kind,role in (('train','train'),('score','heval'))}),
    )
    runner.run_baseline(profile=load_task_package(PACKAGE).host.eval_profiles[1])
    assert len(compute.releases) == 2
    hidden_puts = [(lease, dst) for lease, src, dst in compute.puts if dst == '/job/ifeval_input_data.jsonl']
    assert hidden_puts == [(compute.releases[1], "/job/ifeval_input_data.jsonl")]
    assert all(lease != compute.releases[0] for lease, _ in hidden_puts)
    train_shard.write_bytes(b"changed-pairs")
    with pytest.raises(DpoProtocolError, match="train shard hash mismatch"):
        runner.run_baseline(profile=load_task_package(PACKAGE).host.eval_profiles[1])
    assert len(compute.releases) == 2  # Failed input check must not allocate a new lease.


def test_formal_selects_best_of_latest_three_loadable_checkpoints(tmp_path: Path, monkeypatch):
    import sys
    from rsiplat.score_backends import ai4ai_dpo_score_checkpoints as worker
    root = tmp_path / "checkpoints"
    root.mkdir()
    for step in (1, 2, 10, 20):
        (root / f"checkpoint-{step}").mkdir()
    (root / "checkpoint-unfinished").mkdir()
    calls = []
    def describe(path, reference):
        if path.name == "checkpoint-10":
            raise ValueError("invalid checkpoint")
        return {'weight_sha256': path.name}
    def evaluate(path, assets, out, reward, gpus):
        calls.append(path.name)
        return {"status": "passed", "n": 413, "score": .6 if path.name == "checkpoint-2" else .5,
                'artifact': {'weight_sha256': path.name}}
    monkeypatch.setitem(sys.modules, "checkpoint", SimpleNamespace(describe=describe))
    monkeypatch.setitem(sys.modules, "final_eval", SimpleNamespace(evaluate=evaluate))
    monkeypatch.setitem(sys.modules, 'validate_checkpoint', SimpleNamespace(
        validate=lambda *args: {'loader': 'DPO checkpoint.load_model', 'parameters': 100},
        infrastructure_error=lambda error: False))
    output = tmp_path / "score"
    monkeypatch.setattr(sys, "argv", ["score", "--checkpoints", str(root), "--assets", str(tmp_path / "assets"), "--output", str(output)])
    worker.main()
    receipt = json.loads((output / "summary.json").read_text())
    assert calls == ["checkpoint-1", "checkpoint-2", "checkpoint-20"]
    assert receipt["score"] == .6
    assert len(receipt["formal_checkpoints"]) == 3
    assert receipt['checkpoint_validation'][2]['status'] == 'invalid'
    assert all(row['status'] == 'passed' for row in receipt['formal_checkpoints'])


@pytest.mark.parametrize("example", ["ai4ai_dpo_worker.json", "ai4ai_dpo_configured.json"])
def test_package_roles_admit_the_fixed_replay_leases(example):
    """Formal scoring needs its GPU lease; the package policy must not reject it."""
    from rsiplat.score_backends.ai4ai_dpo_lease import replay_lease_specs, replay_task_spec

    def find(value):
        if isinstance(value, dict):
            if set(value) == {"train", "score"} and all(isinstance(v, dict) and "role" in v for v in value.values()):
                return value
            for child in value.values():
                found = find(child)
                if found is not None:
                    return found
        return None

    config = json.loads((PACKAGE.parents[1] / "run_configs" / example).read_text(encoding="utf-8"))
    leases = replay_lease_specs(find(config))
    task = load_task_package(PACKAGE).task_spec
    for spec in leases.values():
        for policy in (task, replay_task_spec(task, task.budget)):
            assert policy.roles[spec.role].max_gpu >= spec.gpu
