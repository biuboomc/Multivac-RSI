"""Configured recovery uses frozen startup artifacts, not mutable live assets."""
from pathlib import Path
import json
import pytest
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.operation_startup import startup_sources


def test_startup_binding_survives_removed_live_source_and_preserves_model_identity(tmp_path):
    from multivac_rsi.candidate import Candidate,CandidateKind
    live=tmp_path/'model';live.mkdir();(live/'weights').write_bytes(b'original')
    store=ArtifactStore(tmp_path/'artifacts');original=store.add_path(live)
    sources={'model':{'path':str(live),'sha256':original.sha256}}
    authority={'config':{'scope':'fixed'}}
    refs,payload,sha=startup_sources(run_dir=tmp_path/'run',kind='custom',authority=authority,sources=sources,artifacts=store,
        payload_factory=lambda refs:{'candidate':Candidate.new(CandidateKind.WEIGHTS,[refs['model']]).to_dict()})
    (live/'weights').unlink();live.rmdir()
    cold=ArtifactStore(store.root)
    saved,saved_payload,saved_sha=startup_sources(run_dir=tmp_path/'run',kind='custom',authority=authority,sources=sources,
        artifacts=cold,restore=True)
    assert saved==refs and saved_sha==sha
    assert saved_payload['candidate']['id']==payload['candidate']['id']
    assert (cold.resolve(saved['model'])/'weights').read_bytes()==b'original'


@pytest.mark.parametrize('change',['authority','receipt','source','missing'])
def test_invalid_startup_binding_never_falls_back_to_live_asset(tmp_path,change,monkeypatch):
    live=tmp_path/'weights';live.write_bytes(b'original')
    store=ArtifactStore(tmp_path/'artifacts');ref=store.add_path(live)
    sources={'model':{'path':str(live),'sha256':ref.sha256}}
    authority={'scope':'fixed'}
    startup_sources(run_dir=tmp_path/'run',kind='custom',authority=authority,sources=sources,artifacts=store)
    if change=='authority':authority={'scope':'changed'}
    elif change=='source':sources={'model':{**sources['model'],'sha256':'a'*64}}
    elif change=='receipt':(tmp_path/'run/control/custom_startup/receipt.json').write_text('{}')
    else:(tmp_path/'run/control/custom_startup/receipt.json').unlink()
    def copy(*args,**kwargs):raise AssertionError('restore must not reimport live sources')
    monkeypatch.setattr(store,'add_path',copy)
    with pytest.raises(ValueError):startup_sources(run_dir=tmp_path/'run',kind='custom',authority=authority,sources=sources,
        artifacts=store,restore=True)
