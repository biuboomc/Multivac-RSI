"""Recovery inputs survive a fresh process; conflicting evidence never dispatches."""
from dataclasses import asdict,replace
import json
import pytest
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.operation_jobs import OperationJobs
from test_operation_jobs import Journal


@pytest.fixture
def evidence(tmp_path):
    root=tmp_path/'jobs';root.mkdir()
    store=ArtifactStore(tmp_path/'artifacts');ref=store.add_text('original input','input.json')
    record=OperationEvidence(kind='custom',root=root,authority={'environment':'fixed','scope':['data']})
    sha=record.commit('one','a'*64,{'recipe':{'custom':1}},{'source':ref})
    return record,store,ref,sha


def test_fresh_reader_checks_retained_inputs_and_detaches_loaded_payload(evidence):
    record,store,ref,sha=evidence
    reader=OperationEvidence(kind='custom',root=record.root,authority={'environment':'fixed','scope':['data']})
    fresh=ArtifactStore(store.root)
    body=reader.load('one',expected_sha256=sha,artifacts=fresh)
    assert body['inputs']['source']==asdict(ref)
    body['payload']['recipe']['custom']=2
    assert reader.load('one',expected_sha256=sha,artifacts=fresh)['payload']['recipe']['custom']==1


@pytest.mark.parametrize('change',['manifest','artifact','authority','kind','expected'])
def test_mismatched_evidence_is_rejected(evidence,change):
    record,store,ref,sha=evidence
    if change=='manifest':
        path=record.root/'one/manifest.json';body=json.loads(path.read_text())
        body['manifest']['payload']['recipe']['custom']=2;path.write_text(json.dumps(body))
    elif change=='artifact':store.resolve(ref).write_text('changed')
    elif change=='authority':record=OperationEvidence(kind='custom',root=record.root,authority={'environment':'other'})
    elif change=='kind':record=OperationEvidence(kind='other',root=record.root,authority={'environment':'fixed','scope':['data']})
    else:sha='b'*64
    with pytest.raises(ValueError):record.load('one',expected_sha256=sha,artifacts=store)


def test_abandoned_manifest_cannot_authorize_implicit_repeat(evidence):
    record,store,ref,sha=evidence
    # A crash may leave intent but no in-memory job. This is not a new request.
    jobs=OperationJobs(kind='custom',run_dir=record.root/'new-runtime',journal=Journal(),evidence=record)
    calls=[]
    try:
        with pytest.raises(FileExistsError):jobs.submit('one','a'*64,lambda:calls.append(1),
            evidence_payload={'recipe':{'custom':1}},input_refs={'source':ref})
        assert calls==[] and jobs._jobs=={}
        assert record.load('one',expected_sha256=sha,artifacts=store)['request_id']=='one'
    finally:jobs.close()


def test_manifest_admission_limit_prevents_dispatch(tmp_path):
    store=ArtifactStore(tmp_path/'artifacts');ref=store.add_text('input','input')
    jobs=OperationJobs(kind='custom',run_dir=tmp_path/'jobs',journal=Journal())
    jobs.evidence=OperationEvidence(kind='custom',root=jobs.root,authority={'scope':'fixed'},max_bytes=20)
    calls=[]
    try:
        with pytest.raises(ValueError,match='size limit'):jobs.submit('one','a'*64,lambda:calls.append(1),
            evidence_payload={'custom':1},input_refs={'input':ref})
        assert not calls and not jobs._jobs and not (jobs.root/'one').exists()
    finally:jobs.close()


@pytest.mark.parametrize('change',[{'size_bytes':999},{'is_dir':True}])
def test_retained_artifact_metadata_must_match_content(evidence,change):
    _,store,ref,_=evidence
    with pytest.raises(ValueError):ArtifactStore(store.root).resolve(replace(ref,**change))


def test_nested_artifact_label_can_be_verified_after_process_restart(tmp_path):
    store=ArtifactStore(tmp_path/'artifacts')
    ref=store.add_text('retained','nested/input.json')
    assert ArtifactStore(store.root).read_text(ref)=='retained'


def test_linked_manifest_is_rejected_before_read(evidence,tmp_path):
    record,store,ref,sha=evidence
    path=record.root/'one/manifest.json';other=tmp_path/'other.json';other.write_bytes(path.read_bytes())
    path.unlink()
    try:path.symlink_to(other)
    except OSError:pytest.skip('symlink creation unavailable')
    with pytest.raises(ValueError,match='linked'):record.load('one',expected_sha256=sha,artifacts=store)
