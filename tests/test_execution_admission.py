"""Backend admission semantics; no scheduler or live-resource capability claim."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import pytest
from multivac_rsi.compute.execution_admission import DurableExecutionAdmission
from multivac_rsi.compute.execution import ExecutionRequest
from multivac_rsi.compute.backend import BackendObservationError


@pytest.fixture
def admission(tmp_path):
    return DurableExecutionAdmission(tmp_path,authority_sha256='a'*64)


def test_original_admission_precedes_dispatch_and_lost_ack_never_redispatches(admission):
    request=ExecutionRequest('command',('python3','-c','pass'),{'API_KEY':'private-fixture-credential'},30)
    calls=[]
    def dispatch(resource,actual,handle):
        assert admission.lookup(resource,actual.request_id)==handle
        assert actual.env['API_KEY']=='private-fixture-credential'
        calls.append(handle);raise BackendObservationError('lost confirmation')
    with pytest.raises(BackendObservationError):admission.begin('original-resource',request,dispatch)
    resumed=DurableExecutionAdmission(admission.root,authority_sha256='a'*64)
    handle=resumed.begin('original-resource',request,lambda *a:pytest.fail('cannot dispatch again'))
    assert handle==calls[0]
    assert all(b'private-fixture-credential' not in path.read_bytes() for path in admission.root.rglob('*.json'))
    with pytest.raises(ValueError,match='different request'):
        resumed.begin('original-resource',replace(request,argv=('different',)),lambda *a:None)


def test_concurrent_admission_elects_exactly_one_dispatcher(admission):
    request=ExecutionRequest('command',('python3','-c','pass'),{},30)
    calls=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda _:admission.begin('original-resource',request,lambda *a:calls.append(a)),range(8)))
    assert len(calls)==1 and len(set(results))==1


def test_changed_authority_or_damaged_admission_cannot_dispatch(admission):
    request=ExecutionRequest('command',('true',),{},30)
    admission.begin('resource',request,lambda *a:None)
    changed=DurableExecutionAdmission(admission.root,authority_sha256='b'*64)
    with pytest.raises(BackendObservationError):changed.begin('resource',request,lambda *a:pytest.fail('cannot dispatch'))
    path=next(admission.root.rglob('*.json'));path.write_text('{partial')
    with pytest.raises(BackendObservationError):admission.begin('resource',request,lambda *a:pytest.fail('cannot dispatch'))
