"""Backend layout publication without touching frozen upstream instructions."""
import json
from types import SimpleNamespace

import pytest
from multivac_rsi.task_setups.submission_workspace import resolve_submission_workspace,publish_submission_workspace


def test_public_mapping_changes_only_adapter_path_hints(tmp_path):
    run=tmp_path/'run';run.mkdir()
    mount=run/'worker';mount.mkdir()
    compute=SimpleNamespace(host_mount_path=lambda lease:mount,
        agent_mount_path=lambda lease:'/site/research')
    root,public=resolve_submission_workspace(SimpleNamespace(run_dir=run),compute,'opaque-lease')
    assert root==mount and public=='/site/research'
    stage=run/'stage';rsi=stage/'.rsi';rsi.mkdir(parents=True)
    (rsi/'opening_brief.md').write_text('Write /workspace/mount_space/self/model.')
    (rsi/'inventory.json').write_text(json.dumps({'base':'/workspace/mount_space/self/base',
        'relative':'self/base','outside':'/workspace/mount_space-other'}))
    rules=b'Published rule referencing /workspace/mount_space must stay exact.'
    (rsi/'upstream_instruction.md').write_bytes(rules)
    publish_submission_workspace(stage,public,staging_prefix='/workspace/mount_space')
    inventory=json.loads((rsi/'inventory.json').read_text())
    assert inventory=={'base':'/site/research/self/base','relative':'self/base',
        'outside':'/workspace/mount_space-other'}
    assert '/site/research/self/model' in (rsi/'opening_brief.md').read_text()
    assert (rsi/'upstream_instruction.md').read_bytes()==rules
    assert str(mount) not in (rsi/'submission_workspace.json').read_text()


@pytest.mark.parametrize('public',['relative','/','/site/../other','//site','/site\nother'])
def test_invalid_public_mapping_is_rejected(tmp_path,public):
    run=tmp_path/'run';run.mkdir();mount=run/'worker';mount.mkdir()
    compute=SimpleNamespace(host_mount_path=lambda lease:mount,agent_mount_path=lambda lease:public)
    with pytest.raises(ValueError,match='mapping'):
        resolve_submission_workspace(SimpleNamespace(run_dir=run),compute,'lease')
