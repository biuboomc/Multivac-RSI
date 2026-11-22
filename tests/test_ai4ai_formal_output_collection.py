"""Exercise collection commands against a real Linux shell output fixture."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import hashlib
from types import SimpleNamespace

import pytest

from multivac_rsi_evals_ai4ai.ai4ai_dpo import DpoProtocolError
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.lease import LeaseSpec,Role,ExecResult,LeaseReceipt,LeaseState,Usage
from multivac_rsi.spec import ComputeMode
from host_operation_compute_fixture import ObservedHostComputeFixture


@pytest.mark.skipif(os.name == 'nt' or shutil.which('bash') is None, reason='Linux collection shell contract')
@pytest.mark.parametrize('phase', ['formal', 'proxy'])
def test_numbered_formal_artifacts_do_not_require_the_proxy_canonical_directory(tmp_path, monkeypatch, phase):
    work, output = tmp_path/'work', tmp_path/'out'
    work.mkdir()
    output.mkdir()
    # This is a collection fixture, not a model-training/performance receipt.
    (work/'run.sh').write_text('''#!/bin/bash
set -euo pipefail
mkdir -p "$OUTPUT_DIR/checkpoints/checkpoint-1"
printf 'fixture\n' > "$OUTPUT_DIR/checkpoints/checkpoint-1/manifest.txt"
printf '{"offline":true,"steps_completed":1}\n' > "$OUTPUT_DIR/train_summary.json"
''')
    archive = tmp_path/'checkpoint.tar.gz'
    store=ArtifactStore(tmp_path/'artifacts')
    assets=tmp_path/'assets'
    (assets/'policy_start').mkdir(parents=True);(assets/'policy_start/config.json').write_text('{}')
    (assets/'policy_start/model.safetensors').write_bytes(b'fixture weights')
    (assets/'ultrafeedback/data').mkdir(parents=True)
    (assets/'ultrafeedback/data/train_prefs.parquet').write_bytes(b'fixture pairs')
    pins={'ultrafeedback_train':hashlib.sha256(b'fixture pairs').hexdigest(),'proxy':'0'*64,'formal':'0'*64}
    source=tmp_path/'source.tar.gz';source.write_bytes(b'source transport fixture')
    released = []
    class Compute:
        def __init__(self):self.presents={}
        def request(self,spec):return 'lease-444444444444'
        def wait(self,*args):return 'READY'
        def put(self,lease,ref,path):self.presents[path]=store.resolve(ref)
        def exec(self, lease, argv, timeout_s,env=None):
            from multivac_rsi.training import TRAINING_BOOTSTRAP
            if len(argv)>2 and argv[2]==TRAINING_BOOTSTRAP:
                command=json.loads(self.presents[argv[-1]].read_text())['command']
                argv=[*command[:-1],command[-1].replace('/job/workspace',str(work)).replace('/job/out',str(output))]
            translated = [str(value).replace('/job/checkpoint.tar.gz', str(archive)) for value in argv]
            result = subprocess.run(translated, capture_output=True, text=True, timeout=timeout_s)
            return ExecResult(result.returncode,result.stdout,result.stderr,0)
        def get(self, lease, path):
            assert path == '/job/checkpoint.tar.gz' and archive.is_file()
            return store.add_path(archive)
        def release(self, lease):
            released.append(lease)
            return LeaseReceipt(lease,Role.TRAIN,LeaseState.RELEASED,0,0,1,0,Usage(wall_s=1),False)
        def logs(self,*args):return []
    compute = Compute()
    runner = object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    runner.host = SimpleNamespace(run_dir=tmp_path/'host', host_compute=lambda: ObservedHostComputeFixture(compute,lambda spec:'lease-444444444444'),artifacts=store,
        authority=SimpleNamespace(fingerprint='a'*64),
        task=SimpleNamespace(compute_mode=ComputeMode.INTERACTIVE_WORKER,extra={}),
        trajectory_journal=lambda:SimpleNamespace(append=lambda *args,**kwargs:None))
    runner.runtime = SimpleNamespace(layout={'workspace':'/job/workspace','assets':'/job/assets','output':'/job/out'},
        harness='/unused-harness',bundle=SimpleNamespace(sha256='a'*64))
    runner.asset_dir=assets;runner.expected_model_sha256=hashlib.sha256(b'fixture weights').hexdigest()
    runner.asset_sha256=pins
    runner.proxy_file=tmp_path/'proxy.jsonl';runner.proxy_file.write_text('fixture\n')
    runner.leases={'train':LeaseSpec(Role.TRAIN,'cpu-fixture',1,gpu=0)}
    runner.proxy_train_timeout_s = runner.train_timeout_s = runner.score_timeout_s = 60
    monkeypatch.setattr(runner, '_lease', lambda *args: 'fixture-lease')
    monkeypatch.setattr(runner, '_prepare_training', lambda *args,**kwargs:
        (str(work), str(tmp_path/'assets'), str(output), '/unused-harness', '', '-c'))
    if phase == 'formal':
        proxy, artifact, summary = runner._train(None, source, phase, 'fixture')
        assert proxy is None and store.resolve(artifact).read_bytes()==archive.read_bytes()
        assert summary == {'offline': True, 'steps_completed': 1}
        assert not (output/'checkpoint').exists()
        from multivac_rsi.training import TrainingPlan
        saved=TrainingPlan.from_dict(json.loads((runner.host.run_dir/'ai4ai_dpo_training/fixture/training_plan.json').read_text()))
        runner._fixed_training_refs=None
        restored=runner._training_plan(None,source,phase,'fixture',retained_inputs=saved.input_refs())
        assert restored.sha256==saved.sha256
        source.write_bytes(b'changed source transport fixture')
        with pytest.raises(ValueError,match='input content differs'):
            runner._training_plan(None,source,phase,'fixture',retained_inputs=saved.input_refs())
    else:
        with pytest.raises(DpoProtocolError, match='train phase failed'):
            runner._train(None, source, phase, 'fixture')
    assert released == ['lease-444444444444']
