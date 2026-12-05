"""A GPQA weight submission must evaluate the candidate model, never answers.json."""

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.compute.lease import MachineEntry
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi_evals_rsibench.rsibench_gpqa_weights import GpqaWeightsScorer
from multivac_rsi_evals_rsibench import rsibench_gpqa_weights as scorer_module
from multivac_rsi_evals_rsibench.rsibench_gpqa_projection import diagnostics_from_host_meta
from multivac_rsi.task_package import load_task_package


PKG = Path(__file__).resolve().parents[1] / "examples/task_packages/rsibench_gpqa_diamond"


@pytest.mark.parametrize("frozen", [False, True])
def test_gpqa_scorer_uses_replica_tunnel_and_128g_deploy(tmp_path: Path, monkeypatch, frozen):
    root = tmp_path / "rsi"
    candidate = tmp_path / "heval/frozen_candidates/attempt/candidate" if frozen else root / "self" / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "config.json").write_text("{}", encoding="utf-8")
    (candidate / "model.safetensors").write_bytes(b"weights")
    identity = tmp_path / "id_ed25519"
    identity.write_text("test", encoding="utf-8")
    seen = {}

    class Compute:
        def connect_exec(self, lease, argv, timeout_s):
            from multivac_rsi.compute.lease import ExecResult
            assert "torch.cuda.is_available()" in argv[-1]
            return ExecResult(0,"test GPU, 0 MiB, 80000 MiB","",0)
        def put(self, lease, source, destination):
            seen["copy"] = (lease, source, destination)
        def machine_entry(self, lease):
            assert lease == "deploy-1"
            return MachineEntry("cluster.example", 22, "replica-user", "ssh", lease)

        def release(self, lease):
            seen["released"] = lease

    compute = Compute()

    class Host:
        backend = SimpleNamespace(_identity_file=identity)
        run_dir = tmp_path

        def host_compute(self):
            return compute

        def request_deploy(self, generation, **kwargs):
            seen["resources"] = kwargs
            return "deploy-1"

        def launch_model_service(self, lease, **kwargs):
            seen["serve_model"] = str(kwargs["weight_dir"])
            return "http://cluster.example:8000"  # cluster gateway is not the replica

    @contextmanager
    def fake_forward(entry, key, port):
        seen["forward"] = (entry.user, key, port)
        yield "http://127.0.0.1:18765"

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return b'{"choices":[{"message":{"content":"FINAL: B"}}]}'

    class Opener:
        def open(self, request, timeout=0):
            seen["request_url"] = request.full_url
            return Response()

    monkeypatch.setattr(scorer_module, "_local_forward", fake_forward)
    monkeypatch.setattr(scorer_module, "wait_serve_healthy", lambda url, **_: seen.setdefault("health_url", url))
    monkeypatch.setattr(scorer_module.urllib.request, "build_opener", lambda *_: Opener())

    def authorize(provenance,path):
        assert provenance=={'source':'training','job_id':'owned-job'}
        assert path==candidate.resolve()
        seen['authorized']=True
    scorer = GpqaWeightsScorer(Host(), root, image="registry.test/deploy@sha256:" + "a" * 64,
                              candidate_authorizer=authorize,queue_timeout_s=172800,execution_timeout_s=7200)
    result = scorer(candidate, SimpleNamespace(items=[SimpleNamespace(id="q1", question="Q?")]),
                    provenance={'source':'training','job_id':'owned-job'})
    assert result == {"q1": "B"}
    assert seen["resources"]["gpu"] == 1
    assert seen["resources"]["cpu"] == 8
    assert seen["resources"]["mem_gb"] == 128
    assert seen['authorized'] and seen['resources']['wait_timeout_s']==172800
    assert seen['resources']['timeout_s']==7200
    assert seen["forward"] == ("replica-user", identity, 8000)
    assert seen["health_url"] == "http://127.0.0.1:18765"
    assert seen["request_url"] == "http://127.0.0.1:18765/v1/chat/completions"
    assert seen["released"] == "deploy-1"
    if frozen:
        assert seen["copy"] == ("deploy-1", candidate.resolve(), "/job/frozen_model")
        assert seen["serve_model"] == "/job/frozen_model"
    else:
        assert "copy" not in seen
    assert diagnostics_from_host_meta(scorer.last_meta)["invalid_answer"] == {"count": 0, "n_tasks": 1}




def test_gpqa_local_forward_targets_replica(tmp_path: Path, monkeypatch):
    identity = tmp_path / "id_ed25519"
    identity.write_text("test", encoding="utf-8")
    seen = {}

    class Process:
        ended = False

        def poll(self):
            return 0 if self.ended else None

        def terminate(self):
            self.ended = True

        def wait(self, timeout):
            return 0

    def fake_popen(argv, **_):
        seen["argv"] = argv
        return Process()

    monkeypatch.setattr(scorer_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(scorer_module.time, "sleep", lambda _: None)
    entry = MachineEntry("cluster.example", 22, "replica-user", "ssh", "lease-1")
    with scorer_module._local_forward(entry, identity, 8000) as url:
        assert url.startswith("http://127.0.0.1:")
    argv = seen["argv"]
    assert argv[-1] == "replica-user@cluster.example"
    assert argv[argv.index("-L") + 1].endswith(":127.0.0.1:8000")






def test_checkpoint_validator_rejects_adapter_and_dry_run(tmp_path: Path):
    root = tmp_path / "rsi"
    candidate = root / "self" / "candidate"
    candidate.mkdir(parents=True)
    scorer = GpqaWeightsScorer(
        None, root, image="registry.example.test/gpu@sha256:" + "a" * 64
    )
    with pytest.raises(ValueError, match="config.json"):
        scorer._candidate(candidate)
    (candidate / "config.json").write_text("{}", encoding="utf-8")
    (candidate / "model.safetensors").write_bytes(b"placeholder")
    (candidate / "trainer_meta.json").write_text(
        json.dumps({"mode": "sft_smoke", "device": "cuda"}), encoding="utf-8"
    )
    (candidate / "DRY_RUN_NOT_WEIGHTS").write_text("no", encoding="utf-8")
    with pytest.raises(ValueError, match="dry-run"):
        scorer._candidate(candidate)


def test_old_trainer_marker_cannot_authorize_unowned_weights(tmp_path):
    root=tmp_path/'rsi';candidate=root/'candidate';candidate.mkdir(parents=True)
    (candidate/'config.json').write_text('{}')
    (candidate/'model.safetensors').write_bytes(b'fake')
    (candidate/'trainer_meta.json').write_text(json.dumps({'mode':'sft','device':'cuda'}))
    scorer=GpqaWeightsScorer(None,root,image='registry.test/gpu@sha256:'+'a'*64)
    with pytest.raises(ValueError,match='completed owned training provenance'):
        scorer._candidate(candidate)
