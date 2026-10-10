import json
import os
import pytest
from rsiplat.progress_projection import publish_progress, PROGRESS_NAME
from rsiplat.runner.iteration_session import _progress


def test_canonical_projection_survives_inaccessible_legacy_directory(tmp_path, monkeypatch):
    import rsiplat.progress_projection as projection
    original=projection._atomic_json
    def write(directory,name,payload):
        if directory == tmp_path/'.rsi': raise PermissionError('foreign UID directory')
        return original(directory,name,payload)
    monkeypatch.setattr(projection,'_atomic_json',write)
    result=publish_progress(tmp_path,{'completed_attempts':2,'feedback_read':True})
    assert result == {'canonical':True,'legacy':False,'error_types':['PermissionError']}
    assert _progress(tmp_path) == {'completed_attempts':2,'feedback_read':True}


@pytest.mark.skipif(os.name!='posix',reason='POSIX no-follow directory semantics')
def test_projection_replaces_leaf_symlink_and_never_follows_legacy_directory(tmp_path):
    root=tmp_path/'work';root.mkdir()
    private=tmp_path/'private';private.mkdir();target=private/'protected.json';target.write_text('private')
    (root/PROGRESS_NAME).symlink_to(target)
    (root/'.rsi').symlink_to(private,target_is_directory=True)
    result=publish_progress(root,{'completed_attempts':1})
    assert result['canonical'] and not result['legacy']
    assert target.read_text()=='private'
    assert not (private/'iteration_status.json').exists()
    assert not (root/PROGRESS_NAME).is_symlink()
    assert json.loads((root/PROGRESS_NAME).read_text())['completed_attempts']==1
