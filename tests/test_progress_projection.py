import json
import os
import pytest
from multivac_rsi.progress_projection import publish_progress, PROGRESS_NAME




@pytest.mark.skipif(os.name!='posix',reason='POSIX no-follow directory semantics')
def test_projection_replaces_leaf_symlink_and_never_follows_legacy_directory(tmp_path):
    root=tmp_path/'work';root.mkdir()
    private=tmp_path/'private';private.mkdir();target=private/'protected.json';target.write_text('private')
    (root/PROGRESS_NAME).symlink_to(target)
    (root/'.rsi').symlink_to(private,target_is_directory=True)
    result=publish_progress(root,{'completed_attempts':1})
    assert result['canonical'] and 'legacy' not in result
    assert target.read_text()=='private'
    assert not (private/'iteration_status.json').exists()
    assert not (root/PROGRESS_NAME).is_symlink()
    assert json.loads((root/PROGRESS_NAME).read_text())['completed_attempts']==1
