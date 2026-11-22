"""Plugin output cannot forge operation identity; observing does not redispatch."""
import threading
import pytest
from multivac_rsi.operation_jobs import OperationJobs


class Journal:
    def append(self,*args,**kwargs):pass


@pytest.mark.parametrize('output',[[],{'state':'completed'},{'job_id':'forged'},
    {'binding_sha256':'forged'},{'manifest_sha256':'forged'},{'terminal_sha256':'forged'},{'failure':None},{'observation_timed_out':True}])
def test_plugin_cannot_replace_public_operation_state(tmp_path,output):
    jobs=OperationJobs(kind='test',run_dir=tmp_path/'jobs',journal=Journal())
    try:
        jobs.submit('original','fixed',lambda:output)
        result=jobs.observe('original',1)
        assert result['state']=='failed'
        assert result['job_id']=='original' and result['binding_sha256']=='fixed'
    finally:jobs.close()


def test_observation_timeout_and_duplicate_do_not_repeat_execution(tmp_path):
    jobs=OperationJobs(kind='test',run_dir=tmp_path/'jobs',journal=Journal())
    ready=threading.Event();release=threading.Event();calls=[]
    def execute():
        calls.append(1);ready.set();release.wait(5)
        return {'value':'done'}
    try:
        jobs.submit('one','fixed',execute)
        assert ready.wait(2)
        assert jobs.observe('one',0.01)['observation_timed_out']
        assert jobs.submit('one','fixed',execute)['state']=='running'
        release.set()
        assert jobs.observe('one',2)['value']=='done' and calls==[1]
    finally:
        release.set();jobs.close()


def test_failed_projection_cannot_forge_a_successful_state(tmp_path):
    jobs=OperationJobs(kind='test',run_dir=tmp_path/'jobs',journal=Journal())
    def fail():raise RuntimeError('private diagnostic')
    try:
        jobs.submit('one','fixed',fail,failure_projection=lambda:{'state':'completed'})
        result=jobs.observe('one',1)
        assert result['state']=='failed' and result['binding_sha256']=='fixed'
        assert result['failure']['code']=='operation_failed'
    finally:jobs.close()
