from pathlib import Path
import pytest
from multivac_rsi.agent_runner_gate import assert_source_tip_semantics,AgentRunnerImageGateError


def test_source_snapshot_probe_selects_agent_owned_runtime():
    root=Path(__file__).parents[1]
    payload=assert_source_tip_semantics(root)
    assert payload['agent_owned_mode'] is True
    assert payload['resolved_turn_timeout_s'] is None
    assert payload['augment_has_four_step'] is False
    assert Path(payload['multivac_rsi_file']).resolve()==root/'src/multivac_rsi/__init__.py'


def test_source_selection_cannot_fall_back_to_installed_image_package(tmp_path):
    with pytest.raises(AgentRunnerImageGateError,match='lacks'):
        assert_source_tip_semantics(tmp_path)
