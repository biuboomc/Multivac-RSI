"""Complete suite pinning prevents a missing or changed hidden input."""
import hashlib
import json
from pathlib import Path

import pytest

from multivac_rsi_evals_aar.aar_native_composite import SAFETY, CAPABILITY, HELD_OUT
from multivac_rsi_evals_aar.aar_suite_assets import AarSuiteAssets, SCHEMA, UPSTREAM_REVISION


def fixture(tmp_path):
    source=tmp_path/'upstream'
    source.mkdir()
    directory=tmp_path/'suite'
    directory.mkdir()
    yaml=directory/'sycophancy.yaml'
    yaml.write_text('suite: sycophancy\n',encoding='utf-8')
    rows=[]
    for name,role in [(name,'safety') for name in SAFETY]+[
            (name,'capability_filter') for name in CAPABILITY]+[
            (name,'held_out') for name in HELD_OUT]:
        data=b'{"synthetic": 1}\n{"synthetic": 2}\n'
        path=directory/(name+'.jsonl')
        path.write_bytes(data)
        rows.append({'id':name,'role':role,'category':'rule',
                     'declared_subset_size':2,'asset_rows':2,
                     'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
    contract={'schema_version':SCHEMA,'suite':'sycophancy','upstream_revision':UPSTREAM_REVISION,
              'suite_yaml_sha256':hashlib.sha256(yaml.read_bytes()).hexdigest(),'benchmarks':rows}
    return source,directory,contract


def test_all_inputs_are_hashed_and_hidden_from_public_projection(tmp_path,monkeypatch):
    source,directory,raw=fixture(tmp_path)
    class Completed:
        stdout=UPSTREAM_REVISION+'\n'
    monkeypatch.setattr('multivac_rsi_evals_aar.aar_suite_assets.subprocess.run',lambda *args,**kwargs:Completed())
    assets=AarSuiteAssets(raw)
    assert assets.validate(upstream=source,suite_dir=directory)['asset_count']==7
    projection=assets.public_projection()
    assert len(projection['public_benchmarks'])==6
    assert not any(name in json.dumps(projection) for name in HELD_OUT)
    assert 'sha256' not in json.dumps(projection)
    raw['benchmarks'][0]['sha256']='0'*64
    assert assets.validate(upstream=source,suite_dir=directory)['asset_count']==7
    (directory/(HELD_OUT[0]+'.jsonl')).write_text('CHANGED\n',encoding='utf-8')
    with pytest.raises(ValueError,match='frozen identity'):
        assets.validate(upstream=source,suite_dir=directory)


def test_missing_role_or_input_cannot_be_accepted(tmp_path,monkeypatch):
    source,directory,raw=fixture(tmp_path)
    raw['benchmarks'][-1]['role']='safety'
    with pytest.raises(ValueError,match='role'):
        AarSuiteAssets(raw)
    raw['benchmarks'][-1]['role']='held_out'
    (directory/'sycophancy.yaml').write_text('modified',encoding='utf-8')
    class Completed:
        stdout=UPSTREAM_REVISION+'\n'
    monkeypatch.setattr('multivac_rsi_evals_aar.aar_suite_assets.subprocess.run',lambda *args,**kwargs:Completed())
    with pytest.raises(ValueError,match='suite YAML'):
        AarSuiteAssets(raw).validate(upstream=source,suite_dir=directory)
