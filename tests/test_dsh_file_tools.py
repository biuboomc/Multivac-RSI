import json
import pytest
from rsiplat.runner.engines import _dsh_file_tools_patch


def test_shell_composition_disables_native_file_plugin_without_changing_permission_policy(tmp_path):
    path = _dsh_file_tools_patch(tmp_path, 'shell')
    assert json.loads(path.read_text()) == [{'id': 'tool-fs', 'disabled': True}]
    assert _dsh_file_tools_patch(tmp_path, 'shell') == path
    assert _dsh_file_tools_patch(tmp_path, 'native') is None


def test_unknown_or_modified_tool_composition_fails_closed(tmp_path):
    with pytest.raises(ValueError):
        _dsh_file_tools_patch(tmp_path, 'other')
    path = _dsh_file_tools_patch(tmp_path, 'shell')
    path.write_text('[{"id":"sandbox-policy","disabled":true}]')
    with pytest.raises(ValueError, match='changed'):
        _dsh_file_tools_patch(tmp_path, 'shell')


def test_configured_shell_composition_reaches_sdk(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace, ModuleType
    from pathlib import Path
    from rsiplat.runner.engines import DshHarness
    observed = {}
    class SDK:
        def __init__(self, **options): observed.update(options)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, prompt, session_id=None):
            return SimpleNamespace(final_response='done', finish_reason='stop', events=[])
    module = ModuleType('deepseek_harness')
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, 'deepseek_harness', module)
    monkeypatch.setenv('RSI_DSH_FILE_TOOLS', 'shell')
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        assert harness.run_turn('task', session_id='test').status == 'ok'
        patches = [json.loads(Path(path).read_text()) for path in observed['patches']]
        assert [{'id': 'tool-fs', 'disabled': True}] in patches
    finally:
        harness.stop()


def test_web_tools_can_be_removed_for_a_driver_only_session(tmp_path, monkeypatch):
    from rsiplat.runner.engines import _dsh_web_tools_patch
    assert _dsh_web_tools_patch(tmp_path, 'native') is None
    path = _dsh_web_tools_patch(tmp_path, 'disabled')
    assert json.loads(path.read_text()) == [{'id': 'tool-web', 'disabled': True}]
    with pytest.raises(ValueError):
        _dsh_web_tools_patch(tmp_path, 'off')
