"""Exercise collection commands against a real Linux shell output fixture."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from rsiplat.score_backends.ai4ai_dpo import DpoProtocolError
from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from rsiplat.service_execution import ServiceExecutionPolicy
from rsiplat.artifacts import ArtifactStore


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
    released = []
    class Compute:
        def exec(self, lease, argv, timeout_s,env=None):
            translated = [str(value).replace('/job/checkpoint.tar.gz', str(archive)) for value in argv]
            result = subprocess.run(translated, capture_output=True, text=True, timeout=timeout_s)
            return SimpleNamespace(ok=result.returncode == 0, exit_code=result.returncode,
                stdout=result.stdout, stderr=result.stderr, timed_out=False)
        def get(self, lease, path):
            assert path == '/job/checkpoint.tar.gz' and archive.is_file()
            return store.add_path(archive)
        def release(self, lease): released.append(lease)
    compute = Compute()
    runner = object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    runner.host = SimpleNamespace(run_dir=tmp_path/'host', host_compute=lambda: compute)
    runner.runtime = object()
    runner.proxy_train_timeout_s = runner.train_timeout_s = runner.score_timeout_s = 60
    monkeypatch.setattr(runner, '_lease', lambda *args: 'fixture-lease')
    monkeypatch.setattr(runner, '_prepare_training', lambda *args:
        (str(work), str(tmp_path/'assets'), str(output), '/unused-harness', '', '-c'))
    if phase == 'formal':
        proxy, artifact, summary = runner._train(None, tmp_path/'source.tar.gz', phase, 'fixture')
        assert proxy is None and store.resolve(artifact).read_bytes()==archive.read_bytes()
        assert summary == {'offline': True, 'steps_completed': 1}
        assert not (output/'checkpoint').exists()
    else:
        with pytest.raises(DpoProtocolError, match='train phase failed'):
            runner._train(None, tmp_path/'source.tar.gz', phase, 'fixture')
    assert released == ['fixture-lease']
