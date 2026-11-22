import os
from pathlib import Path
import pytest
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.candidate import ArtifactRef


def _link(source, target):
    try:source.symlink_to(target)
    except OSError:pytest.skip('symlink privilege is unavailable')


def test_candidate_symlink_is_rejected_before_private_file_is_opened(tmp_path,monkeypatch):
    work = tmp_path/'work'
    work.mkdir()
    private = tmp_path/'private.txt'
    private.write_text('placeholder, not a real secret')
    _link(work/'candidate.txt',private)
    opened=[]
    original=Path.open
    def record(path,*a,**k):
        opened.append(path)
        return original(path,*a,**k)
    monkeypatch.setattr(Path,'open',record)
    with pytest.raises(ValueError,match='links'):
        ArtifactStore(tmp_path/'store').add_path(work/'candidate.txt',source_root=work)
    assert private not in opened and work/'candidate.txt' not in opened


@pytest.mark.skipif(os.name!='posix',reason='descriptor anchoring requires POSIX')
def test_scoped_snapshot_rejects_parent_link_even_if_leaf_is_regular(tmp_path):
    work=tmp_path/'work'
    work.mkdir()
    private=tmp_path/'private'
    private.mkdir()
    (private/'regular.txt').write_text('placeholder')
    (work/'parent').symlink_to(private,target_is_directory=True)
    with pytest.raises(ValueError,match='unsafe path'):
        ArtifactStore(tmp_path/'store').add_path(work/'parent/regular.txt',source_root=work)


def test_snapshot_hashes_detached_bytes_and_rejects_unsafe_ids(tmp_path):
    work=tmp_path/'work'
    work.mkdir()
    source=work/'model'
    source.mkdir()
    (source/'weights').write_bytes(b'first weights')
    store=ArtifactStore(tmp_path/'store')
    ref=store.add_path(source,source_root=work)
    (source/'weights').write_bytes(b'changed weights')
    assert (store.resolve(ref)/'weights').read_bytes()==b'first weights'
    with pytest.raises(ValueError,match='single identifier'):
        store.resolve(ArtifactRef(id='../private',sha256='fake',size_bytes=0,name='x'))
    with pytest.raises(ValueError,match='inside'):
        store.add_bytes(b'x','../../escape')
