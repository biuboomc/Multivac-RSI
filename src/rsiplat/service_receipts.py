"""Per-operation compute receipts, independent of library output validation."""
from dataclasses import asdict, fields
import threading
from rsiplat.compute.lease import Usage


class ReceiptCapture:
    def __init__(self,compute):
        self._receipts={};self._lock=threading.RLock()
        self.bindings=None
        self.compute=_CapturingCompute(compute,self)

    def bind_operation(self,evidence,identifier,manifest_sha256,journal):
        from rsiplat.operation_compute import OperationComputeBindings
        with self._lock:
            if self.bindings is not None or self._receipts:raise ValueError('operation compute ownership is already bound')
            evidence.validate_binding(identifier,expected_sha256=manifest_sha256)
            scoped=self.compute._compute.for_operation(evidence.kind,identifier,manifest_sha256,evidence.authority_sha256)
            self.bindings=OperationComputeBindings(evidence,identifier,manifest_sha256,journal)
            self.compute._compute=scoped

    def record(self,receipt):
        with self._lock:
            prior=self._receipts.get(receipt.lease)
            if prior is not None and prior!=receipt:raise ValueError('released receipt identity changed')
            self._receipts[receipt.lease]=receipt

    def restore_operation(self,evidence,identifier,manifest_sha256,ledger):
        from rsiplat.operation_compute import OperationComputeBindings
        with self._lock:
            if self.bindings is not None or self._receipts:raise ValueError('operation compute ownership is already bound')
            evidence.validate_binding(identifier,expected_sha256=manifest_sha256)
            bindings=OperationComputeBindings(evidence,identifier,manifest_sha256)
            bindings.restore_links(ledger)
            self.bindings=bindings

    def project(self):
        with self._lock:receipts=tuple(self._receipts.values())
        usage=None
        if receipts:
            usage={}
            for field in fields(Usage):
                values=[getattr(receipt.usage,field.name) for receipt in receipts]
                usage[field.name]=(None if any(value is None for value in values) else
                    max(values) if field.name.startswith('peak_') else sum(values))
        result={'usage':usage,'resource_receipts':[asdict(receipt) for receipt in receipts]}
        if self.bindings is not None:result['compute_bindings']=self.bindings.project()
        return result

    def note(self,journal,kind,identifier):
        with self._lock:receipts=tuple(self._receipts.values())
        for receipt in receipts:
            journal.append(kind+'_resource_released',job_id=identifier,lease_id=receipt.lease,
                role=receipt.role.value,final_state=receipt.final_state.value,usage=asdict(receipt.usage),
                held_s=receipt.held_s,queued_s=receipt.queued_s,provisioning_s=receipt.provisioning_s,
                gpu_count=receipt.gpu_count,infra_failure=receipt.infra_failure,
                scheduler_queue_s=receipt.scheduler_queue_s,boot_s=receipt.boot_s)


class _CapturingCompute:
    def __init__(self,compute,capture):self._compute,self._capture=compute,capture
    def __getattr__(self,name):return getattr(self._compute,name)
    def request(self,spec):
        if self._capture.bindings is None:return self._compute.request(spec)
        return self._compute.request_observed(spec,self._capture.bindings.lease_requested)
    def begin_execution(self,lease,request_id,argv,timeout_s,env=None):
        if self._capture.bindings is None:return self._compute.begin_execution(lease,request_id,argv,timeout_s,env=env)
        return self._compute.begin_observed_execution(lease,request_id,argv,timeout_s,env,self._capture.bindings.execution_requested)
    def release(self,lease):
        receipt=self._compute.release(lease)
        self._capture.record(receipt)
        return receipt
