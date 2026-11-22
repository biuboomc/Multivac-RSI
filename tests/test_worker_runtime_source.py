import hashlib
import tarfile
from types import SimpleNamespace

import pytest
from multivac_rsi.agent_cpu import stage_platform_runtime


def test_worker_source_archive_is_verified_before_old_image_wheel_can_run(tmp_path):
    source = tmp_path / "platform/src/multivac_rsi"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("__version__='configured-source'\n")
    (source / "restore.mjs").write_text("export const name='restore';\n")
    (source / "__pycache__").mkdir()
    (source / "__pycache__/old.pyc").write_bytes(b"stale")
    seen = {}
    class Compute:
        def put(self, lease, path, destination):
            seen['blob'] = path.read_bytes()
            seen['destination'] = destination
            with tarfile.open(path) as archive:
                assert archive.getnames() == ["src/multivac_rsi/__init__.py", "src/multivac_rsi/restore.mjs"]
        def exec(self, lease, argv, timeout_s):
            seen['code'] = argv[-1]
            return SimpleNamespace(exit_code=0)
    env = stage_platform_runtime(Compute(), "worker", tmp_path / "platform")
    digest = hashlib.sha256(seen['blob']).hexdigest()
    assert env['PYTHONPATH'] == '/opt/multivac-rsi-runtime-' + digest[:16] + '/src'
    assert env['RSI_PLATFORM_SOURCE_SHA256'] == digest
    assert digest in seen['code']
    assert "m.isfile() or m.isdir()" in seen['code']


def test_failed_worker_extraction_is_not_successful_runtime_selection(tmp_path):
    source = tmp_path / "platform/src/multivac_rsi"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    class Compute:
        def put(self, *args): pass
        def exec(self, *args, **kwargs): return SimpleNamespace(exit_code=1)
    with pytest.raises(RuntimeError, match="verify and extract"):
        stage_platform_runtime(Compute(), "worker", tmp_path / "platform")
