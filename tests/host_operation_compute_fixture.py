"""Observer support for controlled Compute fixtures, not a production backend."""
from dataclasses import asdict
from multivac_rsi.compute.execution import ExecutionRequest


class ObservedHostComputeFixture:
    def __init__(self,compute,identity):self.compute,self.identity=compute,identity
    def __getattr__(self,name):return getattr(self.compute,name)
    def for_operation(self,*args):return self
    def request_observed(self,spec,observer):
        lease=self.identity(spec)
        # Controlled fixtures have no real provisioning side effect. Let their
        # admission refusal happen first; the real Gateway conformance tests
        # separately verify pre-provision observer ordering.
        actual=self.compute.request(spec)
        assert actual==lease
        observer({'lease_id':lease,'role':spec.role.value,'spec':asdict(spec),
            'requester':'host','resolved_sha256':'a'*64})
        return actual
    def begin_observed_execution(self,lease,request_id,argv,timeout_s,env,observer):
        request=ExecutionRequest(request_id,tuple(argv),env or {},timeout_s)
        observer({'lease_id':lease,'request_id':request_id,
            'semantic_sha256':request.sha256,'request_sha256':request.sha256})
        return self.compute.begin_execution(lease,request_id,argv,timeout_s,env=env)
