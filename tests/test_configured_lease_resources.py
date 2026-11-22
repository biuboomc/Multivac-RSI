"""Configured quantities cannot carry lifecycle identity or policy privileges."""
import pytest
from multivac_rsi.compute.lease import LeaseSpec,Role


def test_resource_configuration_compiles_independent_lifecycle_identity():
    configuration={'role':'train','image':'cpu-image','gpu':0,'cpu':1.5,'mem_gb':12,'disk_gb':42}
    spec=LeaseSpec.from_config(configuration,timeout_s=7200,label='operation-one',rsi_id='layer-one')
    configuration['cpu']=99
    assert spec.role is Role.TRAIN and spec.cpu==1.5 and spec.mem_gb==12 and spec.disk_gb==42
    assert (spec.timeout_s,spec.label,spec.rsi_id)==(7200,'operation-one','layer-one')


@pytest.mark.parametrize('change',[{'cpu':True},{'cpu':float('nan')},{'cpu':float('inf')},
    {'cpu':0},{'gpu':True},{'gpu':1.5},{'mem_gb':0},{'disk_gb':'40'},
    {'gpu_mem_gb':-1},{'exclusive':1},{'image':'bad image'},
    {'timeout_s':1},{'label':'forged'},{'rsi_id':'forged'},
    {'network':'open'},{'privileged':True},{'host_path':'/private'}])
def test_invalid_resources_or_policy_fields_reject(change):
    with pytest.raises(ValueError):
        LeaseSpec.from_config({'role':'train','image':'image',**change},timeout_s=7200)


@pytest.mark.parametrize('timeout',[0,True,1.5])
def test_lifecycle_deadline_requires_positive_integer(timeout):
    with pytest.raises(ValueError):LeaseSpec.from_config({'role':'train','image':'image'},timeout_s=timeout)
