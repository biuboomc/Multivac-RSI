"""Content-byte admission applies while copying, not after storing the whole input."""
from pathlib import Path
import pytest

from multivac_rsi.artifacts import ArtifactStore,ArtifactSizeLimit,_CopyBudget


@pytest.mark.parametrize('scoped',[False,True])
def test_exact_limit_preserves_content_identity(tmp_path,scoped):
    source=tmp_path/'data';source.mkdir();(source/'a').write_bytes(b'abc');(source/'b').write_bytes(b'de')
    store=ArtifactStore(tmp_path/'store')
    unlimited=store.add_path(source)
    bounded=store.add_path(source,max_bytes=5,source_root=tmp_path if scoped else None)
    assert bounded.sha256==unlimited.sha256 and bounded.size_bytes==5


@pytest.mark.parametrize('scoped',[False,True])
def test_directory_uses_one_copy_budget_and_reclaims_partial_storage(tmp_path,monkeypatch,scoped):
    source=tmp_path/'data';source.mkdir();(source/'a').write_bytes(b'abc');(source/'b').write_bytes(b'def')
    store=ArtifactStore(tmp_path/'store');written=[]
    original=_CopyBudget.copy
    class ObservedOutput:
        def __init__(self,output):self.output=output
        def write(self,data):written.append(len(data));return self.output.write(data)
    def record(budget,input,output):return original(budget,input,ObservedOutput(output))
    monkeypatch.setattr(_CopyBudget,'copy',record)
    with pytest.raises(ArtifactSizeLimit):store.add_path(source,max_bytes=5,source_root=tmp_path if scoped else None)
    assert sum(written)<=5 and not list(store.root.iterdir()) and not store._index


def test_growth_after_initial_inspection_does_not_bypass_limit(tmp_path,monkeypatch):
    source=tmp_path/'input';source.write_bytes(b'a')
    store=ArtifactStore(tmp_path/'store');original=_CopyBudget.copy
    def growing(budget,input,output):
        with source.open('ab') as stream:stream.write(b'x'*10000)
        return original(budget,input,output)
    monkeypatch.setattr(_CopyBudget,'copy',growing)
    with pytest.raises(ArtifactSizeLimit):store.add_path(source,max_bytes=4,source_root=tmp_path)
    assert not list(store.root.iterdir())


def test_readonly_completed_file_does_not_prevent_failure_cleanup(tmp_path):
    source=tmp_path/'data';source.mkdir();readonly=source/'a';readonly.write_bytes(b'abc');readonly.chmod(0o444)
    (source/'b').write_bytes(b'oversized')
    store=ArtifactStore(tmp_path/'store')
    try:
        with pytest.raises(ArtifactSizeLimit):store.add_path(source,max_bytes=4)
        assert not list(store.root.iterdir())
    finally:readonly.chmod(0o600)


@pytest.mark.parametrize('limit',[True,-1,1.5,'5'])
def test_invalid_limits_are_refused_before_snapshot_creation(tmp_path,limit):
    source=tmp_path/'input';source.write_bytes(b'a');store=ArtifactStore(tmp_path/'store')
    with pytest.raises(ValueError):store.add_path(source,max_bytes=limit)
    assert not list(store.root.iterdir())


def test_zero_limit_accepts_empty_files_only(tmp_path):
    source=tmp_path/'empty';source.write_bytes(b'');store=ArtifactStore(tmp_path/'store')
    assert store.add_path(source,max_bytes=0).size_bytes==0
    source.write_bytes(b'not empty')
    with pytest.raises(ArtifactSizeLimit):store.add_path(source,max_bytes=0)
